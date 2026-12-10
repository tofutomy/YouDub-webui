"""Qwen3-TTS 语音合成适配器（基于 qwen-tts 本地推理）。

使用 ``Qwen/Qwen3-TTS-12Hz-1.7B-Base`` 执行逐句零样本声音克隆，支持两种模式：
- ``qwen3_xvec``：纯声纹向量克隆（``x_vector_only_mode=True``），无需参考文本，抗炸麦与原声底噪能力更强；
- ``qwen3_icl``：高保真上下文克隆（``x_vector_only_mode=False``），结合原句文本保留更丰富语气，缺省或回退参考时自动降级到纯声纹模式。
"""

from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from ..config import MODEL_CACHE_DIR
from ._lang_map import LANG_TO_QWEN3

logger = logging.getLogger(__name__)

# Qwen3-TTS 12Hz-1.7B-Base 支持的目标语言名称集合
_QWEN3_TTS_SUPPORTED_LANGUAGES = frozenset({
    "Chinese",
    "English",
    "Japanese",
    "Korean",
    "German",
    "French",
    "Russian",
    "Portuguese",
    "Spanish",
    "Italian",
})

DEFAULT_QWEN3_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
_DEFAULT_SILENCE_SR = 24000

_MODEL = None
_MODEL_KEY: str | None = None


def is_qwen3_tts_mode(tts_mode: str | None) -> bool:
    """判断任务配置的 ``tts_mode`` 是否应路由到 Qwen3-TTS 引擎。"""
    return (tts_mode or "").strip().lower().startswith("qwen3_")


def _resolve_language(code: str | None) -> str:
    """将任务语言代码映射为 Qwen3-TTS 支持的语言名称，未覆盖时回退为 ``Auto``。"""
    if not code:
        return "Auto"
    mapped = LANG_TO_QWEN3.get(code.strip().lower(), "")
    return mapped if mapped in _QWEN3_TTS_SUPPORTED_LANGUAGES else "Auto"


def _resolve_device() -> str:
    """解析 Qwen3-TTS 运行设备（优先 QWEN3_TTS_DEVICE，其次全局 DEVICE）。"""
    configured = (os.getenv("QWEN3_TTS_DEVICE") or os.getenv("DEVICE", "cuda")).strip().lower()
    if configured == "auto":
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if configured == "cuda":
        return "cuda:0"
    return configured


def _model_path() -> Path:
    """定位本地 Qwen3-TTS 权重目录；若不存在则自动通过 ModelScope 下载到缓存目录。"""
    configured_dir = os.getenv("QWEN3_TTS_MODEL_DIR", "").strip()
    if configured_dir:
        return Path(configured_dir).expanduser()

    model_id = os.getenv("QWEN3_TTS_MODEL", DEFAULT_QWEN3_TTS_MODEL).strip() or DEFAULT_QWEN3_TTS_MODEL
    parts = model_id.split("/", 1)
    org, repo = (parts[0], parts[1]) if len(parts) == 2 else ("Qwen", model_id)

    # 兼容 ModelScope 默认的 models/<org>/<repo>、带三下划线转义目录及平铺 <org>__<repo> 目录
    candidates = [
        MODEL_CACHE_DIR / "models" / org / repo,
        MODEL_CACHE_DIR / "models" / org / repo.replace(".", "___"),
        MODEL_CACHE_DIR / model_id.replace("/", "__"),
    ]
    for candidate in candidates:
        if candidate.is_dir() and (candidate / "config.json").is_file():
            return candidate

    target_dir = MODEL_CACHE_DIR / "models" / org / repo
    from modelscope import snapshot_download

    downloaded = snapshot_download(model_id, local_dir=str(target_dir))
    return Path(downloaded)


def _load_model():
    """延迟加载并缓存 Qwen3-TTS 模型实例。"""
    global _MODEL, _MODEL_KEY
    model_path = str(_model_path())
    device = _resolve_device()
    cache_key = f"{model_path}@{device}"
    if _MODEL is not None and _MODEL_KEY == cache_key:
        return _MODEL

    if _MODEL is not None:
        release_model()

    import torch
    from qwen_tts import Qwen3TTSModel

    # CUDA 使用 bf16 节省显存并提速，CPU 回退 fp32 避免算子不支持
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    logger.info("Loading Qwen3-TTS from %s on %s (%s)", model_path, device, dtype)
    _MODEL = Qwen3TTSModel.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device,
        attn_implementation="sdpa",
    )
    _MODEL_KEY = cache_key
    return _MODEL


def _cleanup_spawn_children() -> None:
    """清理 HuggingFace accelerate 在 Windows 上可能残留的 multiprocessing.spawn 子进程。"""
    try:
        import psutil
    except ImportError:
        return

    try:
        current = psutil.Process()
        for child in current.children(recursive=True):
            try:
                cmdline = child.cmdline()
                if any("multiprocessing.spawn" in part for part in cmdline):
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except psutil.TimeoutExpired:
                        child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except Exception:
        pass


def release_model() -> None:
    """释放 Qwen3-TTS 模型占用的 GPU 显存，防止影响后续阶段或下个任务。"""
    global _MODEL, _MODEL_KEY
    if _MODEL is None:
        return
    _MODEL = None
    _MODEL_KEY = None
    # 多轮 GC 清理 PyTorch 模块与张量之间的循环引用
    for _ in range(3):
        gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    _cleanup_spawn_children()


def generate_tts(
    translation_file: Path,
    vocals_dir: Path,
    session: Path,
    *,
    tts_mode: str | None = None,
    target_language: str | None = None,
    text_normalize: bool = False,
    short_ref_window: bool = True,
    progress_callback: Callable[[int, str], None] | None = None,
) -> Path:
    """按翻译结果逐句调用 Qwen3-TTS 生成克隆配音切片。"""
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
    min_reference_ms = int(os.getenv("QWEN3_TTS_MIN_REFERENCE_MS", "1200"))
    use_icl = (tts_mode or "").strip().lower() == "qwen3_icl"
    borrowed_prompts = {}
    resolver = ReferenceWindowResolver(items, vocals_dir, session, enabled=short_ref_window,
                                       min_reference_ms=min_reference_ms)

    with resolver:
        for index, item in enumerate(items, start=1):
            output_file = output_dir / f"{index:04d}.wav"
            if not output_file.exists():
                text = (item.get("dst") or item.get("zh") or "").strip()
                # 仅在配音输入侧去除括号备注并按需做词条口语化，保留原字幕不变
                text = prepare_tts_text(
                    text,
                    target_language=item.get("dst_lang") or target_language,
                    text_normalize=text_normalize,
                )
                if not text:
                    # 极少数空译文句写出极短静音，避免下游合并阶段缺文件
                    sf.write(output_file, np.zeros(int(_DEFAULT_SILENCE_SR * 0.1), dtype=np.float32), _DEFAULT_SILENCE_SR)
                else:
                    lang = _resolve_language(item.get("dst_lang") or target_language)
                    own_ref = vocals_dir / f"{index:04d}.wav"
                    if own_ref.is_file() and sf.info(own_ref).duration * 1000 >= min_reference_ms:
                        reference, used_own_ref = own_ref, True
                    else:
                        reference, used_own_ref = resolver.resolve(index)
                    src_text = (item.get("src") or "").strip()

                    # 仅在 ICL 模式且使用本句参考音频并有原文时启用 ICL，防止参考音频与原文错配
                    if use_icl and used_own_ref and src_text:
                        wavs, sample_rate = model.generate_voice_clone(
                            text=text,
                            language=lang,
                            ref_audio=str(reference),
                            ref_text=src_text,
                            x_vector_only_mode=False,
                            non_streaming_mode=True,
                        )
                    elif not used_own_ref:
                        if reference not in borrowed_prompts:
                            borrowed_prompts[reference] = model.create_voice_clone_prompt(
                                ref_audio=str(reference),
                                x_vector_only_mode=True,
                            )
                        wavs, sample_rate = model.generate_voice_clone(
                            text=text,
                            language=lang,
                            voice_clone_prompt=borrowed_prompts[reference],
                            non_streaming_mode=True,
                        )
                    else:
                        wavs, sample_rate = model.generate_voice_clone(
                            text=text,
                            language=lang,
                            ref_audio=str(reference),
                            x_vector_only_mode=True,
                            non_streaming_mode=True,
                        )
                    wav = np.asarray(wavs[0], dtype=np.float32)
                    sf.write(output_file, wav, sample_rate)

            if progress_callback:
                progress = round(index / total * 100)
                progress_callback(progress, f"Prepared {index}/{total} TTS clips (Qwen3-TTS)")

    return output_dir
