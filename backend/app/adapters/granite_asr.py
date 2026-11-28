"""用隔离的 audio.cpp 原生程序推理 Granite Speech。"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

from ._native_asr_audio import MODEL_ROOT, SAMPLE_RATE, as_ms, chunk_ranges, load_pcm, timed_sentences, write_result
from .ark_asr import _distribute_utterances

MODELS = {
    "granite:5.0-470m-turboctc": ("granite5asr", "granite-470m"),
    "granite:5.0-2b": ("granite_speech5", "granite-2b"),
}
logger = logging.getLogger(__name__)


def _runtime() -> tuple[str, str]:
    executable = "audiocpp_cli.exe" if os.name == "nt" else "audiocpp_cli"
    settings = os.getenv("GRANITE_ASR_BINARY")
    preferred = (os.getenv("GRANITE_ASR_BACKEND") or "").strip().lower() or "cpu"
    if settings:
        return settings, preferred
    for folder, backend in (("audiocpp-vulkan", "vulkan"), ("audiocpp", "cpu")):
        binary = MODEL_ROOT / folder / executable
        if backend == preferred and binary.is_file():
            return str(binary), backend
    raise RuntimeError("请先运行 scripts/install-native-asr.ps1 安装 audio.cpp，或配置 GRANITE_ASR_BINARY。")


def _invoke(args: list[str], duration_ms: int) -> str:
    process = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace",
                             timeout=max(240, 3 * duration_ms / 1000))
    if process.returncode:
        details = (process.stderr or process.stdout).strip().splitlines()
        raise RuntimeError(f"audio.cpp 退出码 {process.returncode}。{' '.join(details[-8:])}")
    return process.stdout


def _sample_words(records, end_ms):
    words = []
    for record in records:
        text = str(record["word"]).strip()
        start = max(0, as_ms(record["start_sample"]))
        end = min(end_ms, as_ms(record["end_sample"]))
        if text and start < end:
            words.append({"text": text, "start_time": start, "end_time": end})
    return words


def _transcript(output: str) -> str:
    for line in output.splitlines():
        if line.startswith("text_output="):
            text = line.removeprefix("text_output=").strip()
            return "" if text == "<|nospeech|>" else text
    return ""


def _batch_transcripts(output: str) -> dict[str, str]:
    transcripts = {}
    current = None
    for line in output.splitlines():
        if line.startswith("request_id="):
            current = line.removeprefix("request_id=").strip()
        elif current is not None and line.startswith("text_output="):
            transcripts[current] = _transcript(line)
    return transcripts


def _write_wav(path: Path, pcm):
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        handle.writeframes(pcm.tobytes())


def _compact(text: str) -> str:
    return "".join(text.split())


def _load_aligner():
    import torch
    from qwen_asr import Qwen3ForcedAligner

    from ..config import MODEL_CACHE_DIR
    from ..devices import resolve_device

    configured = os.getenv("GRANITE_ASR_ALIGNER_DIR")
    local = MODEL_CACHE_DIR / "models" / "Qwen" / "Qwen3-ForcedAligner-0.6B"
    if configured or not local.is_dir():
        local = Path(configured) if configured else MODEL_ROOT / "granite-aligner"
    if not local.is_dir():
        raise RuntimeError(f"缺少 Qwen3 强制对齐模型 {local}。")
    device = resolve_device("granite_aligner").selected
    return Qwen3ForcedAligner.from_pretrained(
        str(local), dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32, device_map=device,
    )


def _align_batches(tracks, transcripts, ranges, language, pcm):
    from .qwen3_asr import _group_words_to_utterances

    aligner = None
    all_utterances = []
    chunks = []
    for path, (start, end) in zip(tracks, ranges, strict=True):
        text = transcripts[path.stem]
        left, right = as_ms(start), as_ms(end)
        chunk = {"start_time": left, "end_time": right, "text": text}
        if text:
            if aligner is None:
                aligner = _load_aligner()
            try:
                audio = (pcm[start:end].astype("float32") / 32768, SAMPLE_RATE)
                items = aligner.align(audio=audio, text=text, language={"en": "English", "ja": "Japanese"}[language])[0].items
                words = [{"text": item.text, "start_time": min(right - 1, left + round(item.start_time * 1000)),
                          "end_time": min(right, left + round(item.end_time * 1000))} for item in items]
                timed = _group_words_to_utterances(words, text)
                if _compact(" ".join(u["text"] for u in timed)) != _compact(text):
                    # 按停顿拆分有时会丢掉数字的点号，保留原文句界仍可使用真实词时间戳。
                    timed = _group_words_to_utterances(words, text, apply_protection=False)
            except (RuntimeError, ValueError, IndexError) as exc:
                logger.warning("Granite 2B 块 %s 词级对齐失败，使用区间估算：%s", path.stem, exc)
                timed = []
            if (_compact(" ".join(u["text"] for u in timed)) != _compact(text)
                    or any(u["start_time"] < left or u["end_time"] <= u["start_time"] for u in timed)):
                timed = _distribute_utterances(text, left, right)
                chunk["timestamps"] = "estimated"
            else:
                chunk["timestamps"] = "qwen3-forced-aligner"
            all_utterances.extend(timed)
        chunks.append(chunk)
    return all_utterances, chunks


def recognize_speech(vocals_file: Path, session: Path, language: str, *, model_id: str) -> Path:
    if language not in {"en", "ja"}:
        raise ValueError("YouDub 当前的 Granite 模型选项支持英文和日文音轨。")
    family, folder = MODELS[model_id]
    output = session / "metadata" / "asr.json"
    if output.is_file():
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    binary, backend = _runtime()
    model = Path(os.getenv("GRANITE_ASR_MODEL_ROOT") or MODEL_ROOT) / folder
    if not (model / "model.safetensors").is_file():
        raise RuntimeError(f"Granite 模型目录 {model} 缺少权重，请运行安装脚本。")
    command = [binary, "--task", "asr", "--family", family, "--model", str(model), "--backend", backend,
               "--threads", os.getenv("GRANITE_ASR_THREADS", "8")]
    pcm = load_pcm(vocals_file)
    duration_ms = as_ms(len(pcm))
    raw = {"model": model_id, "backend": f"audio.cpp/{backend}"}
    with TemporaryDirectory(dir=output.parent, prefix=".granite-") as work:
        scratch = Path(work)
        if family == "granite5asr":
            wav, word_file = scratch / "audio.wav", scratch / "words.json"
            _write_wav(wav, pcm)
            stdout = _invoke([*command, "--audio", str(wav), "--words-out", str(word_file)], duration_ms)
            records = json.loads(word_file.read_text(encoding="utf-8")) if word_file.is_file() else []
            text = _transcript(stdout)
            words = _sample_words(records, duration_ms)
            utterances = timed_sentences(words, text)
            raw.update(text=text, words=records, timestamps="native")
            if text and not utterances:
                utterances = _distribute_utterances(text, 0, duration_ms)
                raw["timestamps"] = "estimated"
        else:
            wav_dir = scratch / "audio"
            wav_dir.mkdir()
            ranges = list(chunk_ranges(pcm))
            tracks = []
            for i, (start, end) in enumerate(ranges):
                path = wav_dir / f"{i:04d}.wav"
                _write_wav(path, pcm[start:end])
                tracks.append(path)
            command.extend(("--batch-audio-dir", str(wav_dir), "--request-option", f"language={language}",
                            "--request-option", "audio_chunk_mode=none"))
            if terms := os.getenv("GRANITE_ASR_KEYWORDS", "").strip():
                command.extend(("--text", terms))
            stdout = _invoke(command, duration_ms)
            transcripts = _batch_transcripts(stdout)
            missing = {t.stem for t in tracks} - transcripts.keys()
            if missing:
                raise RuntimeError(f"Granite 2B 缺少 {len(missing)} 个原生运行时输出。")
            utterances, chunks = _align_batches(tracks, transcripts, ranges, language, pcm)
            raw["chunks"] = chunks
    return write_result(output, duration_ms, utterances, raw, "granite")
