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
from ._emotion_recognition import (
    DEFAULT_EMOTION_ENGINE as DEFAULT_BREEZE_EMOTION_ENGINE,
    EMOTION_ENGINES as BREEZE_EMOTION_ENGINES,
    EMOTION_ENGINE_LABELS as BREEZE_EMOTION_ENGINE_LABELS,
    EmotionEngine as BreezeEmotionEngine,
    normalize_emotion_engine as normalize_breeze_emotion_engine,
    read_cached_emotion_engine,
    resolve_emotion_runtime as _resolve_shared_emotion_runtime,
)
from ._source_tts_voice import source_voice_references
from ._tts_text_normalize import prepare_tts_text
from .indextts import _file_stamp, _offline_env, _ready_audio
from .youtube_assets import _save

BREEZE_TTS_MODE = "breeze_voice_direction"
BREEZE_SENTENCE_MODE = "breeze_sentence_reference"
_WORKER_IDLE_SECONDS = 600
_RUN_NAME = re.compile(r"breeze-[0-9a-f]{20}")
_PERCENT = re.compile(r"(?<![A-Za-z0-9_.])([0-9]+)(?:\.([0-9]+))?[ \t]*[%％]")
_DIGITS = "零一二三四五六七八九"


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
        saved_engine = read_cached_emotion_engine(metadata)
        if saved_engine != normalize_breeze_emotion_engine(emotion_engine):
            raise ValueError("Breeze 情绪识别引擎已更改，请重跑语音合成阶段。")
    return session / "segments" / "tts" / name


def _resolve_emotion_runtime(runtime: Path, engine: BreezeEmotionEngine) -> tuple[dict[str, str], tuple[Path, ...]]:
    """委托公共情绪识别组件解析本地权重路径及待校验文件清单。"""
    return _resolve_shared_emotion_runtime(engine, runtime=runtime)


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
                job["speaker_key"] = str(row.get("speaker") or "all")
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
