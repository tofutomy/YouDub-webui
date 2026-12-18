"""Fish Audio Drama-3（GGUF / audio.cpp 原生 CUDA）原视频音色 + 自动情绪适配器。"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from ..config import DATA_DIR
from ._emotion_recognition import (
    DEFAULT_EMOTION_ENGINE,
    EMOTION_ENGINE_LABELS,
    detect_utterance_emotions,
    format_emotion_for_drama3,
    normalize_emotion_engine,
    read_cached_emotion_engine,
)
from ._source_tts_voice import source_voice_references
from ._tts_text_normalize import prepare_tts_text
from .indextts import _file_stamp, _ready_audio
from .youtube_assets import _save

DRAMA3_EMOTION_MODE = "drama3_emotion"
_RUN_NAME = re.compile(r"drama3-[0-9a-f]{20}")
_LOGGER = logging.getLogger(__name__)
_WORKER_IDLE_SECONDS = 600
_SAMPLE_RATE = 44100


def is_drama3_mode(mode: str | None) -> bool:
    """判断任务配置的 ``tts_mode`` 是否应路由到 Fish Drama-3 引擎。"""
    return (mode or "").strip().lower() == DRAMA3_EMOTION_MODE


def _resolve_drama3_runtime() -> tuple[Path, Path]:
    """解析本地 audiocpp_cli.exe 与 Drama-3 GGUF 权重路径。"""
    cli = Path(
        os.getenv("DRAMA3_CLI_PATH") or (DATA_DIR / "tts-lab" / "drama3" / "bin" / "audiocpp_cli.exe")
    ).expanduser().resolve()

    configured_model = (os.getenv("DRAMA3_MODEL_PATH") or "").strip()
    if configured_model:
        model = Path(configured_model).expanduser().resolve()
    else:
        model_dir = (DATA_DIR / "tts-lab" / "models" / "Drama-3-GGUF").expanduser().resolve()
        preferred = model_dir / "drama-3-backbone-8bit-F32-routers-experts-Q4_K_S.gguf"
        if preferred.is_file():
            model = preferred
        else:
            candidates = sorted(model_dir.glob("*.gguf")) if model_dir.is_dir() else []
            model = candidates[0] if candidates else preferred

    if not cli.is_file():
        raise FileNotFoundError(f"缺少 Drama-3 推理程序：{cli}（可通过 DRAMA3_CLI_PATH 配置）")
    if not model.is_file():
        raise FileNotFoundError(f"缺少 Drama-3 GGUF 模型权重：{model}（可通过 DRAMA3_MODEL_PATH 配置）")
    return cli, model


def get_drama3_output_dir(
    session: Path,
    *,
    mode: str = DRAMA3_EMOTION_MODE,
    emotion_engine: str | None = None,
    long_reference: bool | None = None,
) -> Path:
    """校验并返回已缓存的 Drama-3 合成目录。"""
    result = session / "metadata" / "tts.drama3.json"
    try:
        metadata = json.loads(result.read_text(encoding="utf-8"))
        name = metadata["directory"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FileNotFoundError("缺少 Drama-3 配音结果，请重跑语音合成阶段。") from exc
    if not isinstance(name, str) or not _RUN_NAME.fullmatch(name):
        raise ValueError("Drama-3 配音目录无效，请重跑语音合成阶段。")
    if metadata.get("mode", DRAMA3_EMOTION_MODE) != mode:
        raise ValueError("Drama-3 配音模式已更改，请重跑语音合成阶段。")
    if emotion_engine is not None:
        saved_engine = read_cached_emotion_engine(metadata)
        if saved_engine != normalize_emotion_engine(emotion_engine):
            raise ValueError("原声情绪识别引擎已更改，请重跑语音合成阶段。")
    if long_reference is not None and metadata.get("long_reference", False) != long_reference:
        raise ValueError("Drama-3 参考句设置已更改，请重跑语音合成阶段。")
    return session / "segments" / "tts" / name


def _prune_old_runs(session: Path, current_dir: Path) -> None:
    """新结果写入元数据后，清理本任务已被替换的 Drama-3 中间音频。"""
    try:
        root = session.resolve() / "segments" / "tts"
        if current_dir.resolve() != root / current_dir.name:
            return
        old_dirs = list(root.iterdir())
    except (OSError, RuntimeError) as exc:
        _LOGGER.warning("无法检查旧 Drama-3 配音缓存：%s", exc)
        return

    for directory in old_dirs:
        if directory.name == current_dir.name or not _RUN_NAME.fullmatch(directory.name):
            continue
        try:
            # 跳过符号链接和目录联接，递归删除只在任务自己的 TTS 目录内执行。
            if directory.is_dir() and not directory.is_symlink() and directory.resolve() == directory:
                shutil.rmtree(directory)
        except FileNotFoundError:
            continue
        except (OSError, RuntimeError) as exc:
            _LOGGER.warning("无法清理旧 Drama-3 配音缓存 %s：%s", directory, exc)


def _run_audiocpp_batch(
    cli: Path,
    model: Path,
    requests: list[dict],
    raw_dir: Path,
    log_file: Path,
    *,
    completed_before: int,
    total_sentences: int,
    progress_callback: Callable[[int, str], None] | None,
    check_cancelled: Callable[[], None] | None,
) -> None:
    """在单次 audiocpp_cli 会话中批量合成缺失句，复用模型权重加载与参考音频 prefill。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    seq_file = raw_dir / "sequence.json"
    seq_file.write_text(json.dumps({"requests": requests}, ensure_ascii=False, indent=2), encoding="utf-8")

    cpu_layers = os.getenv("DRAMA3_MOE_CPU_EXPERT_LAYERS", "4").strip() or "4"
    context_length = os.getenv("DRAMA3_CONTEXT_LENGTH", "4096").strip() or "4096"
    threads = os.getenv("DRAMA3_THREADS", "8").strip() or "8"
    backend = os.getenv("DRAMA3_BACKEND", "cuda").strip() or "cuda"

    cmd = [
        str(cli),
        "--task", "clon",
        "--family", "fish_drama3",
        "--backend", backend,
        "--mode", "offline",
        "--model", str(model),
        "--threads", threads,
        "--metrics",
        "--session-option", f"moe_cpu_expert_layers={cpu_layers}",
        "--session-option", f"fish_drama3.context_length={context_length}",
        "--session-option", "fish_drama3.perf_mode=cuda_perf",
        "--session-option", "fish_drama3.reuse_reference_prefill=true",
        "--request-sequence", str(seq_file),
        "--out-dir", str(raw_dir),
    ]

    if check_cancelled:
        check_cancelled()
    if progress_callback:
        progress_callback(15, f"正在加载 Drama-3 并合成 {len(requests)} 句")

    expected_raw = [raw_dir / f"{req['id']}.wav" for req in requests]
    with log_file.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            cmd,
            cwd=cli.parent,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            last_progress_at = time.monotonic()
            last_done = 0
            while process.poll() is None:
                if check_cancelled:
                    check_cancelled()
                done = sum(1 for p in expected_raw if p.is_file() and p.stat().st_size > 44)
                if done != last_done:
                    last_done = done
                    last_progress_at = time.monotonic()
                    if progress_callback:
                        overall = completed_before + done
                        pct = min(99, 15 + round(overall / max(1, total_sentences) * 84))
                        progress_callback(pct, f"Drama-3 已合成 {overall}/{total_sentences} 句")
                elif time.monotonic() - last_progress_at >= _WORKER_IDLE_SECONDS:
                    raise TimeoutError(f"Drama-3 合成超时，连续 {_WORKER_IDLE_SECONDS} 秒未产出新音频。日志：{log_file}")
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

    if process.returncode:
        lines = log_file.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        detail = lines[-1][:500] if lines else "无错误详情"
        raise RuntimeError(f"Drama-3 合成失败（{process.returncode}）：{detail}。日志：{log_file}")


def generate_tts(
    translation_file: Path,
    vocals_dir: Path,
    session: Path,
    *,
    target_language: str,
    text_normalize: bool = False,
    speaker_diarization: bool = False,
    emotion_engine: str = DEFAULT_EMOTION_ENGINE,
    long_reference: bool = False,
    progress_callback: Callable[[int, str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> Path:
    """使用 Fish Drama-3（固定原声音色 + 公共情绪识别自然语言导演指令）合成全片配音。"""
    engine = normalize_emotion_engine(emotion_engine, strict=True)
    cli, model = _resolve_drama3_runtime()

    items = json.loads(translation_file.read_text(encoding="utf-8"))["translation"]
    profiles = source_voice_references(
        items, vocals_dir, per_speaker=speaker_diarization, require_transcript=True, prefer_long_reference=long_reference,
    )

    jobs: list[dict] = []
    audio_paths: set[Path] = set()
    for index, row in enumerate(items, 1):
        text = prepare_tts_text(
            row.get("dst") or row.get("zh") or "",
            target_language=row.get("dst_lang") or target_language,
            text_normalize=text_normalize,
        )
        job = {
            "index": index,
            "text": text,
            "src": str(row.get("src") or "").strip(),
            "speaker_key": str(row.get("speaker") or "all"),
        }
        if text:
            original = vocals_dir / f"{index:04d}.wav"
            if not _ready_audio(original):
                raise ValueError(f"第 {index} 句缺少可用的原声切片。")
            if index not in profiles:
                raise ValueError(f"第 {index} 句的说话人缺少带原文转写的可用音色参考。")
            reference, transcript = profiles[index]
            job["emotion_audio"] = str(original)
            job["speaker"] = str(reference)
            job["reference_text"] = transcript
            audio_paths.add(original)
            audio_paths.add(reference)
        jobs.append(job)

    # 先通过公共情绪识别子进程识别全片情绪（子进程退出自动释放显存，再交给 23GB 的 Drama-3）
    emotions = detect_utterance_emotions(
        session,
        jobs,
        engine=engine,
        progress_callback=progress_callback,
        check_cancelled=check_cancelled,
    )

    # 为每句组装 Drama-3 文本（附方括号自然语言情绪导演指令）
    adapted_specs: list[dict] = []
    for job in jobs:
        idx = job["index"]
        text = job["text"]
        if not text:
            adapted_specs.append({"index": idx, "text": "", "drama_text": "", "tag": ""})
            continue
        tag = format_emotion_for_drama3(emotions.get(str(idx)))
        drama_text = f"<|speaker:0|>{tag}{text}"
        adapted_specs.append({
            "index": idx,
            "text": text,
            "drama_text": drama_text,
            "tag": tag,
            "speaker": job["speaker"],
            "reference_text": job["reference_text"],
        })

    # 采样参数默认略收稳（0.75 / 0.85），减少逐句起调漂移并纳入缓存指纹
    max_tokens = int(os.getenv("DRAMA3_MAX_TOKENS", "512"))
    temperature = float(os.getenv("DRAMA3_TEMPERATURE", "0.75"))
    top_p = float(os.getenv("DRAMA3_TOP_P", "0.85"))
    top_k = int(os.getenv("DRAMA3_TOP_K", "4097"))
    sampling_cfg = {"max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "top_k": top_k}

    stamps = [_file_stamp(file) for file in (cli, model, *sorted(audio_paths))]
    signature = (DRAMA3_EMOTION_MODE, engine, adapted_specs, sampling_cfg, stamps, _file_stamp(translation_file))
    digest = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
    output_dir = session / "segments" / "tts" / f"drama3-{digest}"
    output_dir.mkdir(parents=True, exist_ok=True)

    pending_requests: list[dict] = []
    completed_before = 0
    for spec in adapted_specs:
        idx = spec["index"]
        out_wav = output_dir / f"{idx:04d}.wav"
        if _ready_audio(out_wav):
            completed_before += 1
            continue
        if not spec["text"]:
            # 空句或仅含括号备注写出 0.1s 44.1kHz 静音
            sf.write(out_wav, np.zeros(int(_SAMPLE_RATE * 0.1), dtype=np.float32), _SAMPLE_RATE, subtype="PCM_16")
            completed_before += 1
            continue
        pending_requests.append({
            "id": f"{idx:04d}",
            "task": "clon",
            "text": spec["drama_text"],
            "voice_ref": spec["speaker"],
            "reference_text": spec["reference_text"],
            "seed": idx,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        })

    if pending_requests:
        raw_dir = output_dir / "_raw"
        log_file = output_dir / "drama3.log"
        try:
            _run_audiocpp_batch(
                cli,
                model,
                pending_requests,
                raw_dir,
                log_file,
                completed_before=completed_before,
                total_sentences=len(adapted_specs),
                progress_callback=progress_callback,
                check_cancelled=check_cancelled,
            )
            for req in pending_requests:
                src_wav = raw_dir / f"{req['id']}.wav"
                dst_wav = output_dir / f"{req['id']}.wav"
                if not _ready_audio(src_wav):
                    raise RuntimeError(f"Drama-3 第 {req['id']} 句输出音频缺失或无效：{src_wav}")
                shutil.move(str(src_wav), str(dst_wav))
        finally:
            shutil.rmtree(raw_dir, ignore_errors=True)

    expected = [output_dir / f"{spec['index']:04d}.wav" for spec in adapted_specs]
    if not all(_ready_audio(path) for path in expected):
        raise RuntimeError(f"Drama-3 合成结果不完整：{output_dir}")

    meta = {
        "directory": output_dir.name,
        "mode": DRAMA3_EMOTION_MODE,
        "emotion_engine": engine,
        "long_reference": long_reference,
        "references": {str(spec["index"]): Path(spec["speaker"]).name for spec in adapted_specs if spec["text"]},
        "tags": {str(spec["index"]): spec["tag"] for spec in adapted_specs if spec["text"]},
    }
    _save(session / "metadata" / "tts.drama3.json", json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))
    _prune_old_runs(session, output_dir)
    if progress_callback:
        engine_label = EMOTION_ENGINE_LABELS.get(engine, engine)
        progress_callback(100, f"Drama-3 配音完成（{len(expected)} 句，情绪引擎={engine_label}）")
    return output_dir
