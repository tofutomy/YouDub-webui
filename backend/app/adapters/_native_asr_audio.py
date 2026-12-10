"""原生 ASR 运行时共用的 PCM 与分段处理。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import numpy as np

from ..config import DATA_DIR, ffmpeg_binary
from ._asr_punctuation import merge_source_decimal_splits

SAMPLE_RATE = 16000
MODEL_ROOT = DATA_DIR / "asr-models"


def load_pcm(path: Path) -> np.ndarray:
    result = subprocess.run(
        [ffmpeg_binary(), "-nostdin", "-v", "error", "-i", str(path), "-vn",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(result.stdout, dtype="<i2")


def as_ms(samples: int) -> int:
    return round(samples * 1000 / SAMPLE_RATE)


def chunk_ranges(pcm: np.ndarray):
    """每段最多 30 秒，优先在最后两秒的低能量处切开。"""
    total = len(pcm)
    start = 0
    while start < total:
        end = min(start + 30 * SAMPLE_RATE, total)
        if end < total:
            span = pcm[end - 2 * SAMPLE_RATE:end].astype(np.float32).reshape(-1, 1600)
            quiet = int(np.argmin(np.mean(span * span, axis=1)))
            end = end - 2 * SAMPLE_RATE + 800 + quiet * 1600
        yield start, end
        start = end


def _join_utterance_text(words: list[dict], language: str) -> str:
    """按语言习惯拼接词列表文本（中/日文不插多余空格，英文按空格分隔）。"""
    if language not in {"zh", "ja"}:
        return " ".join(w["text"] for w in words)
    parts: list[str] = []
    for word in words:
        token = word["text"]
        if (
            parts
            and parts[-1][-1:].isascii()
            and parts[-1][-1:].isalnum()
            and token[:1].isascii()
            and token[:1].isalnum()
        ):
            parts.append(" ")
        parts.append(token)
    return "".join(parts)


def timed_sentences(words: list[dict], source: str, *, language: str = "en") -> list[dict]:
    if not words:
        return []
    result = []
    start = 0
    for i, (word, following) in enumerate(zip(words, words[1:]), 1):
        span = word["end_time"] - words[start]["start_time"]
        gap = following["start_time"] - word["end_time"]
        terminal = word["text"].rstrip("\"'”’)]").endswith((".", "?", "!", "。", "！", "？"))
        pause = gap >= 650 and span >= 1200
        if terminal or pause or span >= 24000:
            result.append(_utterance(words[start:i], language))
            start = i
    result.append(_utterance(words[start:], language))
    return merge_source_decimal_splits(result, source)


def _utterance(words, language: str = "en"):
    return {
        "text": _join_utterance_text(words, language),
        "start_time": words[0]["start_time"],
        "end_time": max(w["end_time"] for w in words),
        "words": words,
    }


def write_result(output: Path, duration_ms: int, utterances: list[dict], raw: dict, name: str) -> Path:
    if not utterances:
        raise RuntimeError(f"{name} 没有识别到语音。")
    (output.parent / f"asr.raw.{name}.json").write_text(
        json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    payload = {
        "audio_info": {"duration": duration_ms},
        "result": {"text": " ".join(u["text"] for u in utterances), "utterances": utterances},
    }
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    return output
