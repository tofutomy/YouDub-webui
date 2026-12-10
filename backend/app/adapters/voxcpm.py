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
) -> Path:
    from ._tts_reference import ReferenceWindowResolver
    from ._tts_text_normalize import prepare_tts_text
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
    use_hifi = tts_mode == "hifi_clone"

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
                reference, _ = ref_resolver.resolve(index)
                cfg = float(os.getenv("VOXCPM_CFG_VALUE", "2.0"))
                steps = int(os.getenv("VOXCPM_INFERENCE_TIMESTEPS", "10"))
                text = item.get("dst") or item.get("zh", "")
                # 仅改写送入语音合成的文本（去除括号备注，按需词条口语化），不修改译文与字幕文件
                text = prepare_tts_text(
                    text,
                    target_language=item.get("dst_lang") or target_language,
                    text_normalize=text_normalize,
                )
                if not text:
                    # 整句为空或仅含括号备注时写出极短静音，避免空文本送入模型
                    sf.write(
                        output_file,
                        np.zeros(int(model.tts_model.sample_rate * 0.1), dtype=np.float32),
                        model.tts_model.sample_rate,
                    )
                elif use_hifi:
                    own_ref = vocals_dir / f"{index:04d}.wav"
                    src_text = (item.get("src") or "").strip()
                    own_valid = own_ref.is_file() and (not short_ref_window or sf.info(own_ref).duration * 1000 >= min_reference_ms)
                    if own_valid and src_text:
                        # Hi-Fi 模式保持 prompt 音频与本句原文严格一致，同时用扩窗参考稳住音色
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
                if text:
                    sf.write(output_file, wav, model.tts_model.sample_rate)
            if progress_callback:
                progress = round(index / total * 100)
                progress_callback(progress, f"Prepared {index}/{total} TTS clips")

    return output_dir
