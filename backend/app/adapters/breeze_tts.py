"""Breeze Voice Direction 配音及可选的原声情绪分析。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Literal

from ..config import DATA_DIR, REPO_ROOT
from ._source_tts_voice import source_voice_references
from ._tts_text_normalize import prepare_tts_text
from .indextts import _file_stamp, _offline_env, _ready_audio
from .youtube_assets import _save

BREEZE_TTS_MODE = "breeze_voice_direction"
BREEZE_SENTENCE_MODE = "breeze_sentence_reference"
DEFAULT_BREEZE_EMOTION_ENGINE = "emotion2vec"
BREEZE_EMOTION_ENGINES = ("emotion2vec", "bude_whisper", "bude_whisper_v12", "midashenglm", "qwen25_omni")
BreezeEmotionEngine = Literal["emotion2vec", "bude_whisper", "bude_whisper_v12", "midashenglm", "qwen25_omni"]
_WORKER_IDLE_SECONDS = 600
_RUN_NAME = re.compile(r"breeze-[0-9a-f]{20}")
_PERCENT = re.compile(r"(?<![A-Za-z0-9_.])([0-9]+)(?:\.([0-9]+))?[ \t]*[%％]")
_DIGITS = "零一二三四五六七八九"

# 情绪识别引擎展示名与默认本地目录配置
BREEZE_EMOTION_ENGINE_LABELS: dict[str, str] = {
    "emotion2vec": "Emotion2Vec+ Base",
    "bude_whisper": "BUD-E Whisper V1.0 + Empathic-Insight",
    "bude_whisper_v12": "BUD-E Whisper V1.2 (情绪/风格/起伏)",
    "midashenglm": "MiDashengLM-7B (BF16)",
    "qwen25_omni": "Qwen2.5-Omni-7B Thinker (BF16)",
}


def normalize_breeze_emotion_engine(value: object, *, strict: bool = False) -> BreezeEmotionEngine:
    """将 Breeze 情绪识别引擎配置规整为合法枚举值。"""
    if value is None:
        return DEFAULT_BREEZE_EMOTION_ENGINE
    cleaned = str(value).strip().lower()
    if not cleaned:
        return DEFAULT_BREEZE_EMOTION_ENGINE
    if cleaned in BREEZE_EMOTION_ENGINES:
        return cleaned  # type: ignore[return-value]
    if strict:
        raise ValueError(
            f"不支持的 Breeze 情绪识别引擎：{value!r}，可选值：{', '.join(BREEZE_EMOTION_ENGINES)}"
        )
    return DEFAULT_BREEZE_EMOTION_ENGINE


def _percent_to_speech(match: re.Match) -> str:
    integer = match[1].lstrip("0") or "0"
    if integer == "100" and not match[2]:
        return "百分之百"
    spoken = ""
    zero = False
    if len(integer) > 4 or integer == "0":
        spoken = integer.translate(str.maketrans("0123456789", _DIGITS))
    else:
        for char, unit in zip(integer, "千百十个"[-len(integer):], strict=True):
            if char == "0":
                zero = True
                continue
            if zero:
                spoken += "零"
                zero = False
            if spoken or (char, unit) != ("1", "十"):
                spoken += _DIGITS[int(char)]
            if unit != "个":
                spoken += unit
    if match[2]:
        spoken += "点" + match[2].translate(str.maketrans("0123456789", _DIGITS))
    return "百分之" + spoken


def is_breeze_mode(mode: str | None) -> bool:
    return mode in (BREEZE_TTS_MODE, BREEZE_SENTENCE_MODE)


def get_breeze_output_dir(
    session: Path, *, mode: str = BREEZE_TTS_MODE, emotion_engine: str | None = None
) -> Path:
    result = session / "metadata" / "tts.breeze.json"
    try:
        metadata = json.loads(result.read_text(encoding="utf-8"))
        name = metadata["directory"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FileNotFoundError("缺少 Breeze 配音结果，请重跑语音合成阶段。") from exc
    if not isinstance(name, str) or not _RUN_NAME.fullmatch(name):
        raise ValueError("Breeze 配音目录无效，请重跑语音合成阶段。")
    if metadata.get("mode", BREEZE_TTS_MODE) != mode:
        raise ValueError("Breeze 配音模式已更改，请重跑语音合成阶段。")
    if mode == BREEZE_TTS_MODE and emotion_engine is not None:
        saved_engine = normalize_breeze_emotion_engine(metadata.get("emotion_engine"))
        if saved_engine != normalize_breeze_emotion_engine(emotion_engine):
            raise ValueError("Breeze 情绪识别引擎已更改，请重跑语音合成阶段。")
    return session / "segments" / "tts" / name


def _collect_hf_weight_files(model_dir: Path, *, only_prefix: str | None = None) -> tuple[Path, ...]:
    """收集 HuggingFace 模型目录下的分片索引与权重文件，用于完整性检查与缓存签名。"""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map") or {}
        shards = sorted({
            shard for key, shard in weight_map.items()
            if only_prefix is None or key.startswith(only_prefix)
        })
        if not shards:
            shards = sorted(set(weight_map.values()))
        return (index_file, *(model_dir / shard for shard in shards))
    for single in ("model.safetensors", "pytorch_model.bin"):
        candidate = model_dir / single
        if candidate.is_file():
            return (candidate,)
    return (model_dir / "model.safetensors",)


def _resolve_emotion_runtime(runtime: Path, engine: BreezeEmotionEngine) -> tuple[dict[str, str], tuple[Path, ...]]:
    """解析指定情绪识别引擎的本地权重路径及待校验文件清单。"""
    if engine == "emotion2vec":
        model_dir = Path(os.getenv("BREEZE_EMOTION2VEC_DIR") or runtime / "emotion2vec-plus-base").expanduser().resolve()
        files = tuple(model_dir / name for name in ("model.pt", "config.yaml", "configuration.json", "tokens.txt"))
        return {"model": str(model_dir)}, files

    if engine == "bude_whisper":
        encoder_dir = Path(os.getenv("BREEZE_BUDE_WHISPER_DIR") or runtime / "bude-whisper").expanduser().resolve()
        heads_dir = Path(
            os.getenv("BREEZE_EMPATHIC_INSIGHT_DIR") or runtime / "empathic-insight-voice-large"
        ).expanduser().resolve()
        head_files = tuple(sorted(heads_dir.glob("*.pth"))) if heads_dir.is_dir() else ()
        if not head_files:
            # 用占位路径触发统一的缺失文件报错提示
            head_files = (heads_dir / "model_Amusement_best.pth",)
        files = (
            encoder_dir / "config.json",
            encoder_dir / "preprocessor_config.json",
            *_collect_hf_weight_files(encoder_dir),
            *head_files,
        )
        return {"encoder": str(encoder_dir), "heads": str(heads_dir)}, files

    if engine == "bude_whisper_v12":
        model_dir = Path(
            os.getenv("BREEZE_BUDE_WHISPER_V12_DIR") or runtime / "bude-whisper-v1.2"
        ).expanduser().resolve()
        files = (
            model_dir / "config.json",
            model_dir / "preprocessor_config.json",
            *_collect_hf_weight_files(model_dir),
        )
        return {"model": str(model_dir)}, files

    if engine == "midashenglm":
        model_dir = Path(
            os.getenv("BREEZE_MIDASHENGLM_DIR") or runtime / "midashenglm-7b-0804-bf16"
        ).expanduser().resolve()
        files = (
            model_dir / "config.json",
            model_dir / "modeling_midashenglm.py",
            model_dir / "processing_midashenglm.py",
            *_collect_hf_weight_files(model_dir),
        )
        return {"model": str(model_dir)}, files

    if engine == "qwen25_omni":
        model_dir = Path(
            os.getenv("BREEZE_QWEN25_OMNI_DIR") or runtime / "qwen2.5-omni-7b"
        ).expanduser().resolve()
        files = (
            model_dir / "config.json",
            model_dir / "preprocessor_config.json",
            *_collect_hf_weight_files(model_dir, only_prefix="thinker."),
        )
        return {"model": str(model_dir)}, files

    raise ValueError(f"不支持的 Breeze 情绪识别引擎：{engine}")


def generate_tts(
    translation_file: Path, vocals_dir: Path, session: Path, *, target_language: str,
    text_normalize: bool = False, speaker_diarization: bool = False, mode: str = BREEZE_TTS_MODE,
    emotion_engine: str = DEFAULT_BREEZE_EMOTION_ENGINE,
    progress_callback: Callable[[int, str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> Path:
    if not target_language.lower().startswith("zh"):
        raise ValueError("当前 Breeze Voice Direction 模式用于中文配音。")
    use_emotion_labels = mode == BREEZE_TTS_MODE
    engine = normalize_breeze_emotion_engine(emotion_engine, strict=True)
    runtime = Path(os.getenv("BREEZE_TTS_RUNTIME_DIR") or DATA_DIR / "breeze-tts2").expanduser().resolve()
    source, model = runtime / "source", runtime / "model"
    python = os.getenv("BREEZE_TTS_PYTHON") or sys.executable
    files: tuple[Path, ...] = (
        source / "breeze_infer" / "runtime.py",
        source / "breeze_infer" / "templates.py",
        model / "config.json",
        model / "model.safetensors.index.json",
        model / "audio_tokenizer" / "model.safetensors",
    )
    emotion_models: dict[str, str] = {}
    if use_emotion_labels:
        emotion_models, emotion_files = _resolve_emotion_runtime(runtime, engine)
        files += emotion_files
    if missing := next((file for file in files if not file.is_file()), None):
        raise FileNotFoundError(f"Breeze 运行文件缺失：{missing}")
    shards = json.loads(files[3].read_text(encoding="utf-8"))["weight_map"]
    files += tuple(model / name for name in sorted(set(shards.values())))

    items = json.loads(translation_file.read_text(encoding="utf-8"))["translation"]
    profiles = {}
    if use_emotion_labels:
        profiles = source_voice_references(items, vocals_dir, per_speaker=speaker_diarization, require_transcript=True)
    jobs, audio_paths = [], set()
    for index, row in enumerate(items, 1):
        text = prepare_tts_text(row.get("dst") or row.get("zh") or "",
                                target_language=target_language, text_normalize=text_normalize)
        # 百分数仅改写合成输入，保留译文和字幕。
        text = _PERCENT.sub(_percent_to_speech, text)
        job = {"index": index, "text": text}
        if text:
            original = vocals_dir / f"{index:04d}.wav"
            if not _ready_audio(original):
                raise ValueError(f"第 {index} 句缺少可用的原声切片。")
            if use_emotion_labels:
                if index not in profiles:
                    raise ValueError(f"第 {index} 句的说话人缺少带原文转写的可用音色参考。")
                reference, transcript = profiles[index]
                job["emotion_audio"] = str(original)
                job["src"] = str(row.get("src") or "").strip()
                audio_paths.add(original)
            else:
                reference, transcript = original, str(row.get("src") or "").strip()
                if not transcript:
                    raise ValueError(f"第 {index} 句缺少与当句原声对应的原文转写。")
            audio_paths.add(reference)
            job.update(speaker=str(reference), reference_text=transcript)
        jobs.append(job)

    runner = REPO_ROOT / "scripts" / "breeze_tts_worker.py"
    emotion_engines_script = REPO_ROOT / "scripts" / "breeze_emotion_engines.py"
    stamps = [_file_stamp(file) for file in (*files, runner, emotion_engines_script, *sorted(audio_paths))]
    signature = (mode, engine if use_emotion_labels else None, jobs, stamps, _file_stamp(translation_file))
    digest = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
    output_dir = session / "segments" / "tts" / f"breeze-{digest}"
    output_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        job["output"] = str(output_dir / f"{job['index']:04d}.wav")
    expected = [Path(job["output"]) for job in jobs]
    emotion_report = output_dir / "emotions.json"
    needs_emotions = use_emotion_labels and not emotion_report.is_file()
    if needs_emotions or not all(map(_ready_audio, expected)):
        manifest = output_dir / "request.json"
        request = {
            "source": str(source),
            "model": str(model),
            "use_emotion_labels": use_emotion_labels,
            "emotion_engine": engine,
            "jobs": jobs,
        }
        if use_emotion_labels:
            request["emotion_models"] = emotion_models
            if "model" in emotion_models:
                request["emotion_model"] = emotion_models["model"]
        _save(manifest, json.dumps(request, ensure_ascii=False).encode("utf-8"))
        try:
            # 分开启动进程，避免情绪模型与 Breeze 对显存及运行时的初始化互相干扰。
            if needs_emotions:
                _run_worker(python, runner, manifest, "emotion", runtime, [], progress_callback, check_cancelled,
                            emotion_engine=engine)
            if not all(map(_ready_audio, expected)):
                _run_worker(python, runner, manifest, "tts", runtime, expected, progress_callback, check_cancelled)
        finally:
            manifest.with_suffix(".progress").unlink(missing_ok=True)
            manifest.unlink(missing_ok=True)
    if (use_emotion_labels and not emotion_report.is_file()) or not all(map(_ready_audio, expected)):
        raise RuntimeError(f"Breeze 合成结果不完整：{output_dir}")
    result = {
        "directory": output_dir.name,
        "mode": mode,
        "emotion_engine": engine if use_emotion_labels else None,
        "references": {str(job["index"]): Path(job["speaker"]).name for job in jobs if job["text"]},
    }
    _save(session / "metadata" / "tts.breeze.json", json.dumps(result).encode("utf-8"))
    return output_dir


def _run_worker(
    python, runner, manifest, phase, runtime, expected, progress_callback, check_cancelled,
    *, emotion_engine: str = DEFAULT_BREEZE_EMOTION_ENGINE,
) -> None:
    log = manifest.parent / ("emotion.log" if phase == "emotion" else "inference.log")
    # 两个阶段都只在完成一句后续期，长视频持续推进时不限制总耗时。
    progress = manifest.with_suffix(".progress")
    progress.touch()
    last_stamp = progress.stat().st_mtime_ns
    if check_cancelled:
        check_cancelled()
    if progress_callback:
        engine_label = BREEZE_EMOTION_ENGINE_LABELS.get(emotion_engine, emotion_engine)
        progress_callback(0, f"正在识别原句情绪（{engine_label}）" if phase == "emotion" else "正在加载 Breeze")
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            [python, "-B", "-u", str(runner), str(manifest), phase], cwd=runtime,
            env={**_offline_env(runtime), "TORCHINDUCTOR_CACHE_DIR": str(runtime / "inductor-cache"),
                 "USERNAME": os.environ.get("USERNAME") or "youdub"},
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            last_progress = time.monotonic()
            last_count = 0
            while process.poll() is None:
                if check_cancelled:
                    check_cancelled()
                stamp = progress.stat().st_mtime_ns
                if stamp != last_stamp:
                    last_stamp = stamp
                    last_progress = time.monotonic()
                elif time.monotonic() - last_progress >= _WORKER_IDLE_SECONDS:
                    stage = "情绪识别" if phase == "emotion" else "语音合成"
                    raise TimeoutError(f"Breeze {stage}超时，连续 {_WORKER_IDLE_SECONDS} 秒未完成新句子。日志：{log}")
                count = sum(path.is_file() for path in expected)
                if progress_callback and count != last_count:
                    progress_callback(min(99, round(count / max(1, len(expected)) * 100)),
                                      f"Breeze 已合成 {count}/{len(expected)} 句")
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
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        detail = lines[-1][:500] if lines else "无错误详情"
        raise RuntimeError(f"Breeze 合成失败（{process.returncode}）：{detail}。日志：{log}")
