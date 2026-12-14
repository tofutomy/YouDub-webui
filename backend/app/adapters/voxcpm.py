from __future__ import annotations

import gc
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from ..config import MODEL_CACHE_DIR
from ._emotion_recognition import DEFAULT_EMOTION_ENGINE, read_cached_emotion_engine

VOXCPM_EMOTION_MODE = "voxcpm_emotion"
_VOXCPM_EMO_RUN_NAME = re.compile(r"voxcpm_emotion-[0-9a-f]{20}")
_MODEL = None


def is_voxcpm_emotion_mode(mode: str | None) -> bool:
    """判断任务配置的 ``tts_mode`` 是否为 VoxCPM2 固定原声音色 + 自动情绪模式。"""
    return (mode or "").strip().lower() == VOXCPM_EMOTION_MODE


def get_voxcpm_emotion_output_dir(
    session: Path,
    *,
    emotion_engine: str | None = None,
) -> Path:
    """校验并返回已缓存的 VoxCPM2 自动情绪模式输出目录。"""
    from ._emotion_recognition import normalize_emotion_engine

    result = session / "metadata" / "tts.voxcpm_emotion.json"
    try:
        metadata = json.loads(result.read_text(encoding="utf-8"))
        name = metadata["directory"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FileNotFoundError("缺少 VoxCPM2 自动情绪配音结果，请重跑语音合成阶段。") from exc
    if not isinstance(name, str) or not _VOXCPM_EMO_RUN_NAME.fullmatch(name):
        raise ValueError("VoxCPM2 自动情绪配音目录无效，请重跑语音合成阶段。")
    if emotion_engine is not None:
        saved_engine = read_cached_emotion_engine(metadata)
        if saved_engine != normalize_emotion_engine(emotion_engine):
            raise ValueError("原声情绪识别引擎已更改，请重跑语音合成阶段。")
    return session / "segments" / "tts" / name


def _model_path() -> Path:
    configured_dir = os.getenv("VOXCPM_MODEL_DIR")
    if configured_dir:
        return Path(configured_dir).expanduser()

    model_id = os.getenv("VOXCPM_MODEL", "OpenBMB/VoxCPM2")
    local_dir = MODEL_CACHE_DIR / model_id.replace("/", "__")
    from modelscope import snapshot_download

    downloaded = snapshot_download(model_id, local_dir=str(local_dir))
    return Path(downloaded)


def _load_model():
    global _MODEL
    if _MODEL is None:
        from voxcpm import VoxCPM

        _MODEL = VoxCPM.from_pretrained(
            str(_model_path()),
            load_denoiser=os.getenv("VOXCPM_LOAD_DENOISER", "false").lower() == "true",
        )
    return _MODEL


def release_model() -> None:
    """释放 VoxCPM 模型占用的 GPU 显存。

    在 ``generate_tts`` 完成后调用以释放 VRAM。
    后续调用 ``generate_tts`` 会自动重新加载模型。
    """
    global _MODEL
    if _MODEL is None:
        return
    _MODEL = None
    # PyTorch 模型内部存在模块、张量和 autograd 图之间的引用循环，
    # 需要多轮 GC 才能完全释放。
    for _ in range(3):
        gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _synthesize_item(
    model,
    item: dict,
    index: int,
    vocals_dir: Path,
    reference: Path,
    *,
    use_hifi: bool,
    short_ref_window: bool,
    min_reference_ms: int,
    text_normalize: bool,
    target_language: str | None,
    cfg: float,
    steps: int,
    emotion_prefix: str = "",
) -> tuple[np.ndarray, int] | None:
    """用给定参考音频合成单句波形，空文本或仅含括号备注时返回 None。"""
    from ._tts_text_normalize import prepare_tts_text

    text = item.get("dst") or item.get("zh", "")
    # 仅改写送入语音合成的文本（去除括号备注，按需词条口语化），不修改译文与字幕文件
    text = prepare_tts_text(
        text,
        target_language=item.get("dst_lang") or target_language,
        text_normalize=text_normalize,
    )
    if not text:
        return None
    if emotion_prefix:
        # 情绪前缀形如“(明显愤怒不满)”，仅在非 Hi-Fi 控制模式下拼在句首
        text = f"{emotion_prefix}{text}"
    if use_hifi:
        own_ref = vocals_dir / f"{index:04d}.wav"
        src_text = (item.get("src") or "").strip()
        own_valid = own_ref.is_file() and (
            not short_ref_window or sf.info(own_ref).duration * 1000 >= min_reference_ms
        )
        if own_valid and src_text:
            # Hi-Fi 模式保持 prompt 音频与本句原文严格一致，同时用参考音频稳住音色
            wav = model.generate(
                text=text,
                prompt_wav_path=str(own_ref),
                prompt_text=src_text,
                reference_wav_path=str(reference),
                cfg_value=cfg,
                inference_timesteps=steps,
            )
        else:
            wav = model.generate(
                text=text,
                reference_wav_path=str(reference),
                cfg_value=cfg,
                inference_timesteps=steps,
            )
    else:
        wav = model.generate(
            text=text,
            reference_wav_path=str(reference),
            cfg_value=cfg,
            inference_timesteps=steps,
        )
    return wav, model.tts_model.sample_rate


def _generate_voxcpm_emotion_tts(
    translation_file: Path,
    vocals_dir: Path,
    session: Path,
    *,
    speaker_diarization: bool,
    emotion_engine: str,
    text_normalize: bool,
    target_language: str | None,
    progress_callback: Callable[[int, str], None] | None,
    check_cancelled: Callable[[], None] | None,
) -> Path:
    """VoxCPM2 固定原声音色 + 公共情绪识别圆括号指令模式。"""
    from ._emotion_recognition import (
        EMOTION_ENGINE_LABELS,
        detect_utterance_emotions,
        format_emotion_for_voxcpm,
        normalize_emotion_engine,
    )
    from ._source_tts_voice import source_voice_references
    from ._tts_text_normalize import prepare_tts_text
    from .indextts import _file_stamp, _ready_audio
    from .youtube_assets import _save

    engine = normalize_emotion_engine(emotion_engine, strict=True)
    items = json.loads(translation_file.read_text(encoding="utf-8"))["translation"]
    total = len(items)
    profiles = source_voice_references(items, vocals_dir, per_speaker=speaker_diarization, require_transcript=False)

    jobs: list[dict] = []
    audio_paths: set[Path] = set()
    for index, row in enumerate(items, start=1):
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

    # 先通过公共情绪识别子进程识别全片情绪，完成后再加载 VoxCPM2 避免显存叠加
    emotions = detect_utterance_emotions(
        session,
        jobs,
        engine=engine,
        progress_callback=progress_callback,
        check_cancelled=check_cancelled,
    )

    prefixes = {
        str(job["index"]): format_emotion_for_voxcpm(emotions.get(str(job["index"]))) if job["text"] else ""
        for job in jobs
    }
    stamps = [_file_stamp(file) for file in sorted(audio_paths)]
    signature = (VOXCPM_EMOTION_MODE, engine, jobs, prefixes, stamps, _file_stamp(translation_file))
    digest = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
    output_dir = session / "segments" / "tts" / f"voxcpm_emotion-{digest}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if total == 0:
        if progress_callback:
            progress_callback(100, "No TTS clips to generate")
    else:
        cfg = float(os.getenv("VOXCPM_CFG_VALUE", "2.0"))
        steps = int(os.getenv("VOXCPM_INFERENCE_TIMESTEPS", "10"))
        model = None
        for index, (item, job) in enumerate(zip(items, jobs, strict=True), start=1):
            if check_cancelled:
                check_cancelled()
            output_file = output_dir / f"{index:04d}.wav"
            if not _ready_audio(output_file):
                if not job["text"]:
                    sf.write(output_file, np.zeros(4800, dtype=np.float32), 48000, subtype="PCM_16")
                else:
                    if model is None:
                        model = _load_model()
                    synthesized = _synthesize_item(
                        model,
                        item,
                        index,
                        vocals_dir,
                        Path(job["speaker"]),
                        use_hifi=False,
                        short_ref_window=False,
                        min_reference_ms=0,
                        text_normalize=text_normalize,
                        target_language=target_language,
                        cfg=cfg,
                        steps=steps,
                        emotion_prefix=prefixes[str(index)],
                    )
                    if synthesized is None:
                        sf.write(output_file, np.zeros(4800, dtype=np.float32), 48000, subtype="PCM_16")
                    else:
                        sf.write(output_file, synthesized[0], synthesized[1])
            if progress_callback:
                pct = min(99, 15 + round(index / total * 84))
                progress_callback(pct, f"VoxCPM2(自动情绪) 已合成 {index}/{total} 句")

        if progress_callback:
            engine_label = EMOTION_ENGINE_LABELS.get(engine, engine)
            progress_callback(100, f"VoxCPM2 配音完成（{total} 句，情绪引擎={engine_label}）")

    meta = {
        "directory": output_dir.name,
        "mode": VOXCPM_EMOTION_MODE,
        "emotion_engine": engine,
        "references": {str(job["index"]): Path(job["speaker"]).name for job in jobs if job["text"]},
        "prefixes": {k: v for k, v in prefixes.items() if v},
    }
    _save(session / "metadata" / "tts.voxcpm_emotion.json", json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))
    return output_dir


def generate_tts(
    translation_file: Path,
    vocals_dir: Path,
    session: Path,
    tts_mode: str | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    *,
    short_ref_window: bool = True,
    text_normalize: bool = False,
    target_language: str | None = None,
    timbre_guard: bool | None = None,
    speaker_diarization: bool = False,
    emotion_engine: str = DEFAULT_EMOTION_ENGINE,
    check_cancelled: Callable[[], None] | None = None,
) -> Path:
    if is_voxcpm_emotion_mode(tts_mode):
        return _generate_voxcpm_emotion_tts(
            translation_file,
            vocals_dir,
            session,
            speaker_diarization=speaker_diarization,
            emotion_engine=emotion_engine,
            text_normalize=text_normalize,
            target_language=target_language,
            progress_callback=progress_callback,
            check_cancelled=check_cancelled,
        )

    from ._tts_quality_guard import guard_and_retry_tts, is_timbre_guard_enabled
    from ._tts_reference import ReferenceWindowResolver
    from .dubbing_translation import dubbing_segment_dir

    output_dir = dubbing_segment_dir(session, translation_file, "tts")
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(translation_file.read_text(encoding="utf-8"))
    items = data["translation"]
    total = len(items)
    if total == 0:
        if progress_callback:
            progress_callback(100, "No TTS clips to generate")
        return output_dir

    model = _load_model()
    min_reference_ms = int(os.getenv("VOXCPM_MIN_REFERENCE_MS", "1200"))
    cfg = float(os.getenv("VOXCPM_CFG_VALUE", "2.0"))
    steps = int(os.getenv("VOXCPM_INFERENCE_TIMESTEPS", "10"))
    use_hifi = tts_mode == "hifi_clone"
    guard_enabled = is_timbre_guard_enabled() if timbre_guard is None else bool(timbre_guard)
    generated_any = False

    with ReferenceWindowResolver(
        items,
        vocals_dir,
        session,
        enabled=short_ref_window,
        min_reference_ms=min_reference_ms,
    ) as ref_resolver:
        for index, item in enumerate(items, start=1):
            output_file = output_dir / f"{index:04d}.wav"
            if not output_file.exists():
                generated_any = True
                reference, _ = ref_resolver.resolve(index)
                synthesized = _synthesize_item(
                    model,
                    item,
                    index,
                    vocals_dir,
                    reference,
                    use_hifi=use_hifi,
                    short_ref_window=short_ref_window,
                    min_reference_ms=min_reference_ms,
                    text_normalize=text_normalize,
                    target_language=target_language,
                    cfg=cfg,
                    steps=steps,
                )
                if synthesized is None:
                    # 整句为空或仅含括号备注时写出极短静音，避免空文本送入模型
                    sf.write(
                        output_file,
                        np.zeros(int(model.tts_model.sample_rate * 0.1), dtype=np.float32),
                        model.tts_model.sample_rate,
                    )
                else:
                    sf.write(output_file, synthesized[0], synthesized[1])
            if progress_callback:
                max_loop_pct = 95 if (guard_enabled and total >= 4) else 100
                progress = round(index / total * max_loop_pct)
                progress_callback(progress, f"Prepared {index}/{total} TTS clips")

        # 趁 VoxCPM2 仍在显存内执行全片音色一致性体检，仅对漂移句自动重抽择优
        if guard_enabled and generated_any and total >= 4:
            def _retry_candidate(idx: int, ref_path: Path, attempt: int, cfg_delta: float):
                return _synthesize_item(
                    model,
                    items[idx - 1],
                    idx,
                    vocals_dir,
                    ref_path,
                    use_hifi=use_hifi,
                    short_ref_window=short_ref_window,
                    min_reference_ms=min_reference_ms,
                    text_normalize=text_normalize,
                    target_language=target_language,
                    cfg=min(3.5, cfg + cfg_delta),
                    steps=steps,
                )

            summary = guard_and_retry_tts(
                items,
                vocals_dir,
                output_dir,
                session,
                resolve_reference=ref_resolver.resolve,
                synthesize_candidate=_retry_candidate,
                progress_callback=progress_callback,
                report_path=session / "metadata" / "tts_quality_guard.json",
            )
            if progress_callback:
                if summary.detected_count:
                    progress_callback(
                        100,
                        f"TTS 完成（音色质检发现 {summary.detected_count} 句漂移，自动修复 {summary.repaired_count} 句）",
                    )
                else:
                    progress_callback(100, f"Prepared {total}/{total} TTS clips")

    return output_dir
