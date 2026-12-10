from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from ..config import MODEL_CACHE_DIR

_MODEL = None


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
) -> Path:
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
