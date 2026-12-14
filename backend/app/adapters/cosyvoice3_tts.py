"""Fun-CosyVoice3-0.5B 原视频音色 + 自动情绪适配器（通过独立 venv 子进程运行）。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Callable

from ..config import DATA_DIR, REPO_ROOT
from ._emotion_recognition import (
    DEFAULT_EMOTION_ENGINE,
    EMOTION_ENGINE_LABELS,
    detect_utterance_emotions,
    format_emotion_for_cosyvoice3,
    normalize_emotion_engine,
    read_cached_emotion_engine,
)
from ._source_tts_voice import source_voice_references
from ._tts_text_normalize import prepare_tts_text
from .indextts import _file_stamp, _ready_audio
from .youtube_assets import _save

COSYVOICE3_EMOTION_MODE = "cosyvoice3_emotion"
_RUN_NAME = re.compile(r"cosyvoice3-[0-9a-f]{20}")
_WORKER_IDLE_SECONDS = 600


def is_cosyvoice3_mode(mode: str | None) -> bool:
    """判断任务配置的 ``tts_mode`` 是否应路由到 Fun-CosyVoice3 引擎。"""
    return (mode or "").strip().lower() == COSYVOICE3_EMOTION_MODE


def _resolve_cosyvoice3_runtime() -> tuple[Path, Path, Path]:
    """解析 Fun-CosyVoice3 的独立 Python、源码目录与模型目录。"""
    repo_dir = Path(
        os.getenv("COSYVOICE3_REPO_DIR") or (DATA_DIR / "tts-lab" / "CosyVoice")
    ).expanduser().resolve()
    python_exe = Path(
        os.getenv("COSYVOICE3_PYTHON") or (repo_dir / ".venv" / "Scripts" / "python.exe")
    ).expanduser().resolve()
    model_dir = Path(
        os.getenv("COSYVOICE3_MODEL_DIR") or (DATA_DIR / "tts-lab" / "models" / "Fun-CosyVoice3-0.5B-2512")
    ).expanduser().resolve()

    if not python_exe.is_file():
        raise FileNotFoundError(f"缺少 Fun-CosyVoice3 独立 Python 环境：{python_exe}（可通过 COSYVOICE3_PYTHON 配置）")
    if not (repo_dir / "cosyvoice").is_dir():
        raise FileNotFoundError(f"缺少 Fun-CosyVoice3 源码目录：{repo_dir}（可通过 COSYVOICE3_REPO_DIR 配置）")
    if not (model_dir / "cosyvoice3.yaml").is_file():
        raise FileNotFoundError(f"缺少 Fun-CosyVoice3 模型权重：{model_dir}（可通过 COSYVOICE3_MODEL_DIR 配置）")
    return python_exe, repo_dir, model_dir


def get_cosyvoice3_output_dir(
    session: Path,
    *,
    mode: str = COSYVOICE3_EMOTION_MODE,
    emotion_engine: str | None = None,
) -> Path:
    """校验并返回已缓存的 Fun-CosyVoice3 合成目录。"""
    result = session / "metadata" / "tts.cosyvoice3.json"
    try:
        metadata = json.loads(result.read_text(encoding="utf-8"))
        name = metadata["directory"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FileNotFoundError("缺少 Fun-CosyVoice3 配音结果，请重跑语音合成阶段。") from exc
    if not isinstance(name, str) or not _RUN_NAME.fullmatch(name):
        raise ValueError("Fun-CosyVoice3 配音目录无效，请重跑语音合成阶段。")
    if metadata.get("mode", COSYVOICE3_EMOTION_MODE) != mode:
        raise ValueError("Fun-CosyVoice3 配音模式已更改，请重跑语音合成阶段。")
    if emotion_engine is not None:
        saved_engine = read_cached_emotion_engine(metadata)
        if saved_engine != normalize_emotion_engine(emotion_engine):
            raise ValueError("原声情绪识别引擎已更改，请重跑语音合成阶段。")
    return session / "segments" / "tts" / name


def _run_cosyvoice3_worker(
    python_exe: Path,
    runner: Path,
    manifest: Path,
    repo_dir: Path,
    expected: list[Path],
    progress_callback: Callable[[int, str], None] | None,
    check_cancelled: Callable[[], None] | None,
) -> None:
    """启动 Fun-CosyVoice3 子进程并监控逐句进度与取消信号。"""
    log_file = manifest.parent / "cosyvoice3.log"
    progress = manifest.with_suffix(".progress")
    progress.touch()
    last_stamp = progress.stat().st_mtime_ns
    if check_cancelled:
        check_cancelled()
    if progress_callback:
        progress_callback(15, "正在加载 Fun-CosyVoice3 模型")

    with log_file.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            [str(python_exe), "-B", "-u", str(runner), str(manifest)],
            cwd=repo_dir,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            last_progress_at = time.monotonic()
            last_count = 0
            while process.poll() is None:
                if check_cancelled:
                    check_cancelled()
                stamp = progress.stat().st_mtime_ns
                if stamp != last_stamp:
                    last_stamp = stamp
                    last_progress_at = time.monotonic()
                elif time.monotonic() - last_progress_at >= _WORKER_IDLE_SECONDS:
                    raise TimeoutError(f"Fun-CosyVoice3 合成超时，连续 {_WORKER_IDLE_SECONDS} 秒无进展。日志：{log_file}")
                count = sum(1 for p in expected if p.is_file())
                if progress_callback and count != last_count:
                    pct = min(99, 15 + round(count / max(1, len(expected)) * 84))
                    progress_callback(pct, f"Fun-CosyVoice3 已合成 {count}/{len(expected)} 句")
                    last_count = count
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
        raise RuntimeError(f"Fun-CosyVoice3 合成失败（{process.returncode}）：{detail}。日志：{log_file}")


def generate_tts(
    translation_file: Path,
    vocals_dir: Path,
    session: Path,
    *,
    target_language: str,
    text_normalize: bool = False,
    speaker_diarization: bool = False,
    emotion_engine: str = DEFAULT_EMOTION_ENGINE,
    progress_callback: Callable[[int, str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> Path:
    """使用 Fun-CosyVoice3-0.5B（固定原声音色 + 公共情绪识别自然语言指令）合成全片配音。"""
    engine = normalize_emotion_engine(emotion_engine, strict=True)
    python_exe, repo_dir, model_dir = _resolve_cosyvoice3_runtime()

    items = json.loads(translation_file.read_text(encoding="utf-8"))["translation"]
    profiles = source_voice_references(items, vocals_dir, per_speaker=speaker_diarization, require_transcript=False)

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
                raise ValueError(f"第 {index} 句的说话人缺少可用的音色参考。")
            reference, _ = profiles[index]
            job["emotion_audio"] = str(original)
            job["speaker"] = str(reference)
            audio_paths.add(original)
            audio_paths.add(reference)
        jobs.append(job)

    # 先通过公共情绪识别子进程识别全片情绪，完成后自动释放显存再启动 CosyVoice3
    emotions = detect_utterance_emotions(
        session,
        jobs,
        engine=engine,
        progress_callback=progress_callback,
        check_cancelled=check_cancelled,
    )

    for job in jobs:
        if job["text"]:
            job["instruct"] = format_emotion_for_cosyvoice3(emotions.get(str(job["index"])))
        else:
            job["instruct"] = ""

    runner = REPO_ROOT / "scripts" / "cosyvoice3_tts_worker.py"
    model_yaml = model_dir / "cosyvoice3.yaml"
    stamps = [_file_stamp(file) for file in (runner, model_yaml, *sorted(audio_paths))]
    signature = (COSYVOICE3_EMOTION_MODE, engine, jobs, stamps, _file_stamp(translation_file))
    digest = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
    output_dir = session / "segments" / "tts" / f"cosyvoice3-{digest}"
    output_dir.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        job["output"] = str(output_dir / f"{job['index']:04d}.wav")
    expected = [Path(job["output"]) for job in jobs]

    if not all(_ready_audio(path) for path in expected):
        manifest = output_dir / "request.json"
        request = {
            "repo_dir": str(repo_dir),
            "model_dir": str(model_dir),
            "jobs": jobs,
        }
        _save(manifest, json.dumps(request, ensure_ascii=False).encode("utf-8"))
        try:
            _run_cosyvoice3_worker(
                python_exe,
                runner,
                manifest,
                repo_dir,
                expected,
                progress_callback=progress_callback,
                check_cancelled=check_cancelled,
            )
        finally:
            manifest.with_suffix(".progress").unlink(missing_ok=True)
            manifest.unlink(missing_ok=True)

    if not all(_ready_audio(path) for path in expected):
        raise RuntimeError(f"Fun-CosyVoice3 合成结果不完整：{output_dir}")

    if progress_callback:
        engine_label = EMOTION_ENGINE_LABELS.get(engine, engine)
        progress_callback(100, f"Fun-CosyVoice3 配音完成（{len(expected)} 句，情绪引擎={engine_label}）")

    meta = {
        "directory": output_dir.name,
        "mode": COSYVOICE3_EMOTION_MODE,
        "emotion_engine": engine,
        "references": {str(job["index"]): Path(job["speaker"]).name for job in jobs if job["text"]},
        "instructs": {str(job["index"]): job["instruct"] for job in jobs if job["text"]},
    }
    _save(session / "metadata" / "tts.cosyvoice3.json", json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))
    return output_dir
