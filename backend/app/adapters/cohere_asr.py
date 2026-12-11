"""用隔离的 audio.cpp 原生程序推理 Cohere Transcribe 2.0 系列模型。"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

from ._native_asr_audio import MODEL_ROOT, SAMPLE_RATE, as_ms, load_pcm, timed_sentences, write_result
from .ark_asr import _distribute_utterances

logger = logging.getLogger(__name__)

# 已注册的 Cohere Transcribe 2.0 模型映射：模型 ID -> (首选 Q8_0 文件名, 备选 BF16 文件名, 安装参数名)
MODELS: dict[str, tuple[str, str, str]] = {
    "cohere:transcribe-2.0": ("cohere-transcribe-2.0-q8_0.gguf", "cohere-transcribe-2.0-bf16.gguf", "Cohere2"),
    "cohere:transcribe-2.0-nano": (
        "cohere-transcribe-2.0-nano-q8_0.gguf",
        "cohere-transcribe-2.0-nano-bf16.gguf",
        "Cohere2Nano",
    ),
}

# Cohere Transcribe 2.0 原生支持的 14 种语言代码
SUPPORTED_LANGUAGES: frozenset[str] = frozenset({
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
})

# 后端名称与本地运行时目录的对应顺序（自动选择时按性能优先：CUDA > Vulkan > CPU）
_BACKEND_DIRS: tuple[tuple[str, str], ...] = (
    ("cuda", "audiocpp-cuda"),
    ("vulkan", "audiocpp-vulkan"),
    ("cpu", "audiocpp"),
)


def _runtime() -> tuple[str, str]:
    """解析 audio.cpp 可执行文件与计算后端。"""
    executable = "audiocpp_cli.exe" if os.name == "nt" else "audiocpp_cli"
    custom_binary = (os.getenv("COHERE_ASR_BINARY") or "").strip()
    preferred = (os.getenv("COHERE_ASR_BACKEND") or "").strip().lower()
    if custom_binary:
        return custom_binary, preferred or "cuda"

    if preferred:
        for backend, folder in _BACKEND_DIRS:
            if backend == preferred:
                binary = MODEL_ROOT / folder / executable
                if binary.is_file():
                    return str(binary), backend
                raise RuntimeError(
                    f"未找到 audio.cpp ({backend}) 运行时 {binary}，请运行 scripts/install-native-asr.ps1 安装。"
                )
        raise ValueError(f"不支持的 COHERE_ASR_BACKEND={preferred!r}，可选值为 cuda / vulkan / cpu。")

    # 未显式指定后端时：若全局 DEVICE=cpu 则仅选 CPU，否则按 CUDA -> Vulkan -> CPU 自动选取已安装运行时。
    device = (os.getenv("DEVICE") or "cuda").strip().lower()
    order = (("cpu", "audiocpp"),) if device == "cpu" else _BACKEND_DIRS
    for backend, folder in order:
        binary = MODEL_ROOT / folder / executable
        if binary.is_file():
            return str(binary), backend
    raise RuntimeError("请先运行 scripts/install-native-asr.ps1 -Model Cohere2 -Cuda 安装 audio.cpp 与模型权重。")


def _resolve_model_file(model_id: str) -> Path:
    """查找对应的 Cohere Transcribe 2.0 GGUF 权重文件。"""
    if model_id not in MODELS:
        raise ValueError(f"Unknown Cohere ASR model: {model_id}")
    q8_name, bf16_name, install_arg = MODELS[model_id]
    precision = (os.getenv("COHERE_ASR_PRECISION") or "q8_0").strip().lower()
    names = (bf16_name, q8_name) if precision == "bf16" else (q8_name, bf16_name)

    base = Path(os.getenv("COHERE_ASR_MODEL_DIR") or MODEL_ROOT / "cohere-transcribe-2")
    # 兼容 huggingface_hub 保留子目录和用户直接平铺两种目录结构。
    candidates = [
        path
        for name in names
        for path in (base / "Cohere-Transcribe-2-GGUF" / name, base / name)
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise RuntimeError(
        f"Cohere 模型目录 {base} 缺少权重 {names[0]}，请运行 scripts/install-native-asr.ps1 -Model {install_arg} -Cuda。"
    )


def _write_wav(path: Path, pcm) -> None:
    """将 16kHz 单声道 PCM 写入临时 WAV，确保 audio.cpp 输出的采样点与 16kHz 时基一致。"""
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        handle.writeframes(pcm.tobytes())


def _invoke(args: list[str], duration_ms: int) -> str:
    """调用隔离的 audiocpp_cli 子进程并返回标准输出。"""
    process = subprocess.run(
        args,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=max(240, 3 * duration_ms / 1000),
    )
    if process.returncode:
        details = (process.stderr or process.stdout).strip().splitlines()
        raise RuntimeError(f"audio.cpp 退出码 {process.returncode}。{' '.join(details[-8:])}")
    return process.stdout


def _transcript(output: str) -> str:
    """从 audiocpp_cli 标准输出中提取识别文本。"""
    for line in output.splitlines():
        if line.startswith("text_output="):
            text = line.removeprefix("text_output=").strip()
            return "" if text == "<|nospeech|>" else text
    return ""


def _sample_words(records: list[dict], end_ms: int) -> list[dict]:
    """将 audio.cpp 输出的采样点级词时间戳转换为毫秒级 words 列表。"""
    words: list[dict] = []
    for record in records:
        text = str(record.get("word") or "").strip()
        if not text:
            continue
        start = max(0, min(end_ms - 1 if end_ms > 0 else 0, as_ms(int(record["start_sample"]))))
        end = min(end_ms, max(start + 1, as_ms(int(record["end_sample"])))) if end_ms > 0 else start
        if start < end:
            words.append({"text": text, "start_time": start, "end_time": end})
    return words


def recognize_speech(vocals_file: Path, session: Path, language: str, *, model_id: str) -> Path:
    """运行 Cohere Transcribe 2.0 识别人声并输出标准 asr.json。"""
    if language and language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Cohere Transcribe 2.0 暂不支持语言 {language!r}。")

    output = session / "metadata" / "asr.json"
    if output.is_file():
        return output
    output.parent.mkdir(parents=True, exist_ok=True)

    binary, backend = _runtime()
    model_file = _resolve_model_file(model_id)
    pcm = load_pcm(vocals_file)
    duration_ms = as_ms(len(pcm))

    raw: dict = {
        "model": model_id,
        "weights": model_file.name,
        "backend": f"audio.cpp/{backend}",
    }

    command = [
        binary,
        "--task", "asr",
        "--family", "cohere_asr2",
        "--model", str(model_file),
        "--backend", backend,
        "--threads", os.getenv("COHERE_ASR_THREADS", "8"),
    ]
    if language:
        command.extend(["--language", language])

    # 可选推理参数：转录风格（verbatim/clean）、束搜索宽度与分块策略。
    transcript_mode = (os.getenv("COHERE_ASR_TRANSCRIPT_MODE") or "").strip().lower()
    if transcript_mode in {"verbatim", "clean"}:
        command.extend(["--request-option", f"transcript_mode={transcript_mode}"])
        raw["transcript_mode"] = transcript_mode

    num_beams = (os.getenv("COHERE_ASR_NUM_BEAMS") or "").strip()
    if num_beams.isdigit() and int(num_beams) > 1:
        command.extend(["--request-option", f"num_beams={num_beams}"])
        raw["num_beams"] = int(num_beams)

    chunk_mode = (os.getenv("COHERE_ASR_CHUNK_MODE") or "").strip().lower()
    if chunk_mode in {"auto", "quiet_energy", "vad", "fixed"}:
        command.extend(["--request-option", f"audio_chunk_mode={chunk_mode}"])
        raw["audio_chunk_mode"] = chunk_mode

    with TemporaryDirectory(dir=output.parent, prefix=".cohere-") as work:
        scratch = Path(work)
        wav = scratch / "audio.wav"
        word_file = scratch / "words.json"
        _write_wav(wav, pcm)
        stdout = _invoke([*command, "--audio", str(wav), "--words-out", str(word_file)], duration_ms)
        records = json.loads(word_file.read_text(encoding="utf-8")) if word_file.is_file() else []
        text = _transcript(stdout)
        words = _sample_words(records, duration_ms)
        utterances = timed_sentences(words, text, language=language or "en")
        raw.update(text=text, words=records, timestamps="native")
        if text and utterances:
            timed_text = " ".join(u["text"] for u in utterances)
            if "".join(timed_text.split()).casefold() != "".join(text.split()).casefold():
                # 词级对齐只覆盖部分原文时，保留完整转录供排查，阻止下游漏配。
                raw["timestamps"] = "incomplete"
                (output.parent / "asr.raw.cohere.json").write_text(
                    json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8",
                )
                raise RuntimeError("Cohere 转录与词级时间戳不一致，详情见 asr.raw.cohere.json。")
        if text and not utterances:
            # 兜底：若模型返回了文本但未产出词级时间戳，按字符占比估算句段边界。
            logger.warning("Cohere ASR 未输出词级时间戳，回退为区间估算。")
            utterances = _distribute_utterances(text, 0, duration_ms)
            raw["timestamps"] = "estimated"

    return write_result(output, duration_ms, utterances, raw, "cohere")
