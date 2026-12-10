"""ARK-ASR-3B speech recognition adapter (HuggingFace Transformers backend).

Uses the ``AutoArk-AI/ARK-ASR-3B`` model via standard HuggingFace
``AutoModelForCausalLM`` with ``trust_remote_code=True``.  ARK-ASR-3B
is a 4B-scale autoregressive ASR model that outputs text only (no
timestamps).  To provide sentence-level timestamps required by YouDub's
pipeline, we pair it with FunASR's ``fsmn-vad`` to pre-segment the audio
into ≤30 s chunks, then transcribe each chunk independently.

Install: no extra dependencies needed — uses ``transformers`` (already
in requirements) and ``fsmn-vad`` from ``funasr`` (already in
requirements).
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from pydub import AudioSegment

from ._asr_punctuation import is_numeric_punctuation
from ._time_utils import to_ms as _to_ms
from ._lang_map import LANG_TO_ARK_ASR as _LANG_MAP

logger = logging.getLogger(__name__)

_MODEL = None
_PROCESSOR = None
_TOKENIZER = None


# ---------------------------------------------------------------------------
# 模型路径与设备
# ---------------------------------------------------------------------------

def _model_dir() -> str | None:
    """Return the local model directory if it exists, else ``None``."""
    cache = os.getenv("MODEL_CACHE_DIR", "").strip()
    if cache:
        candidate = Path(cache) / "models" / "AutoArk-AI" / "ARK-ASR-3B"
        if candidate.is_dir():
            return str(candidate)
    return None


def _ensure_local_path(repo_id: str) -> str:
    """Ensure *repo_id* is a local directory, downloading via huggingface_hub if needed.

    modelscope monkey-patches ``AutoProcessor.from_pretrained`` and breaks on
    remote repo IDs (``TypeError: 'tuple' object does not support item
    assignment``).  By downloading to ``MODEL_CACHE_DIR`` first and returning
    the local path, we bypass the patcher entirely.
    """
    # Already a local path that exists
    if os.path.isdir(repo_id):
        return repo_id

    cache = os.getenv("MODEL_CACHE_DIR", "").strip()
    if not cache:
        # No cache dir — let transformers handle download (may fail if
        # modelscope patcher is active, but we have no alternative).
        return repo_id

    local_dir = str(Path(cache) / "models" / repo_id.replace("/", os.sep))
    if os.path.isdir(local_dir):
        return local_dir

    from huggingface_hub import snapshot_download
    logger.info("Downloading %s to %s", repo_id, local_dir)
    return snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        ignore_patterns=["*.safetensors.index.json", "*.bin"],
    )


def _resolve_device() -> str:
    """Resolve the compute device, mirroring Qwen3-ASR's logic."""
    device = os.getenv("DEVICE", "cuda").strip()
    if device == "auto":
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "cuda:0"
    return device


# ---------------------------------------------------------------------------
# 模型加载 / 释放
# ---------------------------------------------------------------------------

def _load_model():
    """Load ARK-ASR-3B model, processor and tokenizer (lazy singleton)."""
    global _MODEL, _PROCESSOR, _TOKENIZER
    if _MODEL is not None:
        return _MODEL, _PROCESSOR, _TOKENIZER

    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    model_path = _model_dir() or "AutoArk-AI/ARK-ASR-3B"
    model_path = _ensure_local_path(model_path)
    device = _resolve_device()
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    logger.info("Loading ARK-ASR-3B from %s on %s", model_path, device)

    _PROCESSOR = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    _TOKENIZER = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    _MODEL = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    _MODEL.eval()

    return _MODEL, _PROCESSOR, _TOKENIZER


def release_model() -> None:
    """Release ARK-ASR-3B from GPU memory.

    Mirrors Qwen3-ASR's cleanup: multi-pass GC + CUDA cache clear +
    orphan spawn child termination.
    """
    global _MODEL, _PROCESSOR, _TOKENIZER
    if _MODEL is None:
        return
    _MODEL = None
    _PROCESSOR = None
    _TOKENIZER = None
    _clear_gpu_cache()
    _cleanup_spawn_children()
    logger.info("ARK-ASR-3B models released from GPU memory")


def _clear_gpu_cache() -> None:
    for _ in range(3):
        gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass



def _cleanup_spawn_children() -> None:
    """Terminate orphan multiprocessing.spawn children (same as Qwen3-ASR)."""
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
                    logger.info("Terminated orphan spawn child PID=%d", child.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except Exception as exc:
        logger.warning("Orphan spawn child cleanup skipped: %s", exc)


# ---------------------------------------------------------------------------
# VAD 切段
# ---------------------------------------------------------------------------

_VAD_MODEL = None


def _load_vad_model():
    """Load the FSMN-VAD model (lazy singleton)."""
    global _VAD_MODEL
    if _VAD_MODEL is not None:
        return _VAD_MODEL

    from funasr import AutoModel

    device = os.getenv("FUNASR_DEVICE") or os.getenv("DEVICE", "auto")
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    vad_model_id = os.getenv("FUNASR_VAD_MODEL", "fsmn-vad")
    _VAD_MODEL = AutoModel(model=vad_model_id, device=device)
    return _VAD_MODEL


def _vad_segments(audio_path: str, duration_ms: int = 0, *,
                  audio: AudioSegment | None = None) -> list[tuple[int, int]]:
    """Run FSMN-VAD and return ``[(start_ms, end_ms), ...]`` segments.

    Each segment is guaranteed ≤ 30 000 ms to satisfy ARK-ASR-3B's
    ``audio_max_length = 30 * 16000`` limit.  Segments shorter than
    200 ms are dropped (likely noise). If VAD returns no segments,
    fall back to fixed-size 30s slicing.
    """
    vad = _load_vad_model()
    result = vad.generate(
        input=audio_path, cache={},
        max_single_segment_time=30000,
    )

    raw_segments: list[tuple[int, int]] = []
    for item in result:
        ts = item.get("value", item.get("timestamp")) or []
        for pair in ts:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            try:
                start_ms = max(0, int(pair[0]))
                end_ms = min(int(pair[1]), duration_ms) if duration_ms else int(pair[1])
            except (TypeError, ValueError, OverflowError):
                continue
            if end_ms <= start_ms:
                continue
            if end_ms - start_ms < 200:
                continue
            raw_segments.append((start_ms, end_ms))

    if duration_ms > 0 and not raw_segments:
        logger.warning("ARK-ASR: VAD returned no segments, falling back to fixed 30s slicing")
        return _force_split(duration_ms)

    # FSMN 在上限处也会返回两个首尾相接的区间。把连续的原声合起来后，
    # 有必要在模型上限切块时，在附近找较安静的位置下刀。
    max_ms, min_ms = 30000, 200
    speech: list[tuple[int, int]] = []
    for start_ms, end_ms in sorted(raw_segments):
        if speech:
            previous_start, previous_end = speech[-1]
            gap = start_ms - previous_end
            touching_limit = gap == 0 and previous_end - previous_start >= max_ms - 500
            close_short_spans = gap <= 450 and end_ms - previous_start <= 12000
            if gap < 0 or touching_limit or close_short_spans:
                speech[-1] = previous_start, max(previous_end, end_ms)
                continue
        speech.append((start_ms, end_ms))

    segments: list[tuple[int, int]] = []
    for start_ms, end_ms in speech:
        while end_ms - start_ms > max_ms:
            limit = min(start_ms + max_ms, end_ms - min_ms)
            # 截断块至少保留 15 秒，避免在扩大的找刀口窗口里切出过短片段
            min_cut = start_ms + min(15000, max(min_ms, (limit - start_ms) // 2))
            cut = _quiet_cut(audio, limit, min_cut_ms=min_cut) if audio is not None else limit
            segments.append((start_ms, cut))
            start_ms = cut
        segments.append((start_ms, end_ms))
    return segments


def _quiet_cut(audio: AudioSegment, limit_ms: int, *, min_cut_ms: int = 0) -> int:
    """在截断上限之前最多 5 秒内寻找最宽的低能量静音谷底作为切点。"""
    # 120 ms 窗防止把单个低能量采样点误判为停顿，步长 20 ms 兼顾精度与速度。
    window_start = max(60, min_cut_ms, limit_ms - 5000)
    if window_start >= limit_ms:
        return limit_ms
    positions = list(range(window_start, limit_ms + 1, 20))
    if not positions:
        return limit_ms
    rms_values = [audio[pos - 60:pos + 60].rms for pos in positions]
    ref_rms = float(np.percentile(rms_values, 75))
    if ref_rms <= 0:
        return limit_ms

    # 优先寻找连续的低能量谷底段，取最宽谷底的中心点，降低切在词边缘的概率。
    quiet_threshold = ref_rms * 0.45
    runs: list[tuple[int, int, float]] = []
    idx = 0
    total = len(rms_values)
    while idx < total:
        if rms_values[idx] >= quiet_threshold:
            idx += 1
            continue
        run_start = idx
        while idx < total and rms_values[idx] < quiet_threshold:
            idx += 1
        run_end = idx - 1
        avg_rms = float(np.mean(rms_values[run_start:run_end + 1]))
        runs.append((run_start, run_end, avg_rms))

    if runs:
        # 优先宽度更长的静音谷底；宽度相近时偏好更安静、且更靠近上限以减少碎片。
        best_run = max(runs, key=lambda r: (r[1] - r[0], -r[2], r[1]))
        center_idx = (best_run[0] + best_run[1]) // 2
        return positions[center_idx]

    # 兜底：无明显连续静音时，退回在上限前 1.2 秒内找能量明显偏低的单点。
    tail_pairs = [(rms, pos) for pos, rms in zip(positions, rms_values) if pos >= limit_ms - 1200]
    if not tail_pairs:
        return limit_ms
    edge_rms = tail_pairs[-1][0]
    best_rms, best_pos = min(tail_pairs, key=lambda entry: entry[0])
    return best_pos if best_rms < edge_rms * 0.5 else limit_ms

def _force_split(duration_ms: int, chunk_ms: int = 30_000) -> list[tuple[int, int]]:
    """Split audio into fixed-size chunks, ignoring VAD."""
    segments: list[tuple[int, int]] = []
    pos = 0
    while pos < duration_ms:
        end = min(pos + chunk_ms, duration_ms)
        if end - pos >= 200:
            segments.append((pos, end))
        pos = end
    return segments


# ---------------------------------------------------------------------------
# 音频截取
# ---------------------------------------------------------------------------

def _extract_segment(
    audio: AudioSegment, start_ms: int, end_ms: int, sr: int = 16000
) -> np.ndarray:
    """Extract a time segment from *audio_path* as a float32 numpy array.

    Slices the preloaded audio by millisecond offsets.
    Returns a 1-D float32 array normalised to [-1, 1].
    """
    segment = audio[start_ms:end_ms].set_sample_width(2)

    samples = np.array(segment.get_array_of_samples(), dtype=np.float32)
    if segment.channels == 2:
        samples = samples.reshape(-1, 2).mean(axis=1)
    # pcm_s16le → normalise
    samples /= 32768.0
    # Resample if needed
    if segment.frame_rate != sr:
        import librosa
        samples = librosa.resample(samples, orig_sr=segment.frame_rate, target_sr=sr)
    return samples


# ---------------------------------------------------------------------------
# ASR 推理
# ---------------------------------------------------------------------------

def _build_bad_words_ids(tokenizer) -> list[list[int]]:
    """Build ``bad_words_ids`` to suppress non-ASR special tokens.

    ARK-ASR uses a chat-template format with tokens like ``<|user|>``,
    ``<|audio|>``, ``<|begin_of_audio|>`` etc.  During ASR generation we
    only want the EOS token to be allowed among special tokens.
    """
    eos_ids = tokenizer.eos_token_id
    keep_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    bad_ids = set(tokenizer.all_special_ids) - keep_ids
    bad_ids.update(
        token_id
        for token, token_id in tokenizer.get_added_vocab().items()
        if token.startswith("<") and token.endswith(">") and token_id not in keep_ids
    )
    return [[token_id] for token_id in sorted(bad_ids)]


def _transcribe_chunk(
    audio_array: np.ndarray,
    model,
    processor,
    tokenizer,
    bad_words_ids: list[list[int]],
    device: str,
    dtype,
) -> str:
    """Transcribe a single audio chunk (numpy float32 array) → text string."""
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "array": audio_array, "sampling_rate": 16000},
                {"type": "text", "text": "Please transcribe this audio."},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        return_tensors="pt",
        sampling_rate=16000,
        audio_padding="longest",
        text_kwargs={"padding": "longest"},
        audio_max_length=30 * 16000,
    )
    inputs = inputs.to(device)
    if "audios" in inputs:
        inputs["audios"] = inputs["audios"].to(dtype=dtype)

    import torch
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=512,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            bad_words_ids=bad_words_ids,
        )
    decoded = tokenizer.batch_decode(
        outputs[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    text = (decoded[0] if decoded else "").strip()
    # 清理可能残留的 prompt 回显
    text = re.sub(r"^Please transcribe this audio\.?\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


# ---------------------------------------------------------------------------
# 句子级拆分
# ---------------------------------------------------------------------------

def _split_text_to_sentences(text: str) -> list[str]:
    """Split *text* into sentences by sentence-ending punctuation.

    Handles English (.!?), Chinese (。！？), and mixed punctuation.
    Preserves the punctuation at the end of each sentence.
    """
    if not text or not text.strip():
        return []

    # 按句末标点切分，保留标点
    parts: list[str] = []
    current: list[str] = []
    for i, ch in enumerate(text):
        current.append(ch)
        if ch in '.!?!\u3002\uff01\uff1f\uff1b' and not is_numeric_punctuation(text, i):
            chunk = ''.join(current).strip()
            if chunk:
                parts.append(chunk)
            current = []
    # 尾部无标点的残留
    trailing = ''.join(current).strip()
    if trailing:
        parts.append(trailing)
    return parts if len(parts) > 1 else ([text.strip()] if text.strip() else [])


def _distribute_utterances(
    text: str,
    start_ms: int,
    end_ms: int,
) -> list[dict[str, Any]]:
    """Split *text* by punctuation and distribute timestamps proportionally.

    Returns a list of utterance dicts with ``text``, ``start_time``,
    ``end_time``, ``words: []``.  If the text has only one sentence (or
    no punctuation), returns a single utterance spanning the full range.
    """
    sentences = _split_text_to_sentences(text)
    if len(sentences) <= 1:
        return [{
            "text": text,
            "start_time": start_ms,
            "end_time": end_ms,
            "words": [],
        }]

    # 按字符数比例分配时间
    total_chars = max(1, sum(len(s) for s in sentences))
    duration = end_ms - start_ms
    result: list[dict[str, Any]] = []
    cursor = start_ms
    for i, sent in enumerate(sentences):
        weight = len(sent) / total_chars
        if i == len(sentences) - 1:
            sent_end = end_ms
        else:
            sent_end = cursor + int(round(duration * weight))
            # 确保不超过总结束时间
            sent_end = min(sent_end, end_ms)
        result.append({
            "text": sent,
            "start_time": cursor,
            "end_time": sent_end,
            "words": [],
        })
        cursor = sent_end
    return result


# ---------------------------------------------------------------------------
# 词级强制对齐与保标点重切分
# ---------------------------------------------------------------------------

_ALL_PUNCT = set(".!?,;:\u3002\uff0c\u3001\uff01\uff1f\uff1b\uff1a")
_SOFT_PUNCT = set(",;:\uff0c\uff1b\uff1a\u3001")
_TERMINAL_PUNCT = set(".!?\u3002\uff01\uff1f\uff1b\uff1a")

# 词间停顿切分阈值（毫秒）：避免在短换气处切碎，兼顾逐句声音克隆稳定性
_PAUSE_SPLIT_MS = 650
_STRONG_PAUSE_SPLIT_MS = 1100

# 超长无标点/连读句触发二次切分的上限（目标切后落在 4~9 秒的声音克隆黄金区间）
_MAX_UTTERANCE_MS = 10500
EN_SENTENCE_LIMITS = (15000, 48)
_MAX_CJK_CHARS = 58

# 停顿恰好出现在这些连词/话题词右侧时，优先将切点前移一词，让连词归属下一句开头
_SHIFT_BEFORE_CONJUNCTIONS = {
    "and", "but", "so", "because", "or", "then", "well", "now", "however",
    "although", "though", "while", "whereas", "if", "when", "unless", "until",
}

# 强分句起始词（适合作为新子句开头）
_STRONG_CLAUSE_STARTERS = {
    "but", "however", "because", "so", "now", "then", "actually", "basically",
    "anyway", "otherwise", "meanwhile", "also", "plus", "although", "though",
    "while", "whereas", "unless", "until", "if", "when", "where", "which",
    "first", "second", "finally", "next",
}

# "and" 紧跟这些词时大概率开启新分句，而非并列名词短语
_AND_CLAUSE_FOLLOWERS = {
    "then", "i", "i'm", "i've", "i'll", "you", "you're", "we", "they", "he",
    "she", "it", "it's", "this", "that", "that's", "there", "there's", "here",
    "here's", "now", "so", "if", "when", "also", "just", "like", "what",
}

# 口播无标点长句中常开启新主句的代词
_SUBJECT_STARTERS = {
    "i", "i'm", "i've", "i'll", "you", "you're", "you've", "we", "we're",
    "they", "they're", "he", "he's", "she", "she's", "it's", "that's",
    "this", "there's", "here's",
}

# 冠词/介词/所有格：在短停顿处不宜作为前句结尾（避免切出 "a | belt"）
_WEAK_LEFT_WORDS = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "from",
    "by", "as", "into", "about", "my", "your", "his", "her", "our", "their",
    "this", "that", "these", "those",
}

# 第二层评分中强烈避开的左词（不宜收尾的虚词/助动词/否定词）
_BAD_LEFT_WORDS = _WEAK_LEFT_WORDS | _SHIFT_BEFORE_CONJUNCTIONS | {
    "not", "don't", "doesn't", "didn't", "won't", "can't", "isn't", "aren't",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "will", "would", "could", "should", "can", "may", "might", "must",
    "just", "very", "really", "kind", "sort", "pretty", "quite", "using",
}

# 英文分词结果状语起始词（常在长句中自然开启后半子句，如 "allowing me to..."）
_PARTICIPLE_CLAUSE_STARTERS = {
    "allowing", "making", "causing", "leaving", "giving", "creating",
    "leading", "resulting", "forcing", "letting", "meaning",
}

# 不宜作为子句开头的黏着介词/副词小品词
_BAD_RIGHT_WORDS = {
    "of", "to", "in", "on", "at", "for", "with", "from", "by", "than", "as",
    "about", "into", "onto", "out", "up", "down", "off", "over",
}

# 30 秒硬切边界处，ARK 强行补上孤立句号时常见的悬空虚词/必然未完结词尾
_DANGLING_TAIL_WORDS = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "from",
    "by", "as", "into", "about", "and", "but", "or", "so", "because", "if",
    "when", "while", "that", "which", "my", "your", "his", "her", "our", "their",
    "just", "very", "gonna", "wanna", "gotta", "being", "trying",
    "making", "getting", "taking", "giving", "keeping", "letting", "causing", "allowing",
    "it's", "that's", "there's", "here's", "i'm", "you're", "we're", "they're",
    "he's", "she's", "i've", "you've", "we've", "they've",
    "i'll", "you'll", "we'll", "they'll", "i'd", "you'd", "we'd", "they'd",
}

# 块尾接大写分词续词时可明确判定未完结的系动词/助动词
_COPULA_AUX_TAIL = {"be", "been", "were", "was", "are", "is"}
_IRREGULAR_PARTICIPLES = {
    "done", "gone", "made", "taken", "given", "shown", "known", "seen",
    "built", "kept", "left", "sent", "broken", "chosen", "written", "spoken",
    "driven", "drawn", "thrown", "grown", "blown", "worn", "torn",
}
# 必然要求后续接动词的情态/不定式/修饰词（其后接 -ly 副词加伪句号时即便下块首字母大写也应缝合）
_MODAL_BEFORE_ADVERB_STRICT = {
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "to", "just", "not",
}

# 块尾接小写续词时，明显不能独立收句的系动词/助动词/及物轻动词与修饰词
_DANGLING_VERB_OR_AUX_TAIL = {
    "is", "are", "was", "were", "be", "been", "being", "am",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "can", "could", "shall", "should", "may", "might", "must",
    "don't", "doesn't", "didn't", "won't", "can't", "couldn't", "shouldn't",
    "make", "makes", "made", "making", "get", "gets", "got", "getting",
    "take", "takes", "took", "taking", "give", "gives", "gave", "giving",
    "keep", "keeps", "kept", "keeping", "let", "let's",
    "want", "need", "try", "trying", "going", "gonna", "wanna", "gotta",
    "just", "very", "really", "pretty", "quite", "not", "also", "only", "even", "still", "already",
}

# 常位于 "-ly" 副词之前、要求后续接动词的助动词/情态词（如 "can instantly. | create"）
_MODAL_OR_AUX_BEFORE_ADVERB = {
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "is", "are", "was", "were", "be", "been", "have", "has", "had",
    "do", "does", "did", "to", "just", "not",
}


def _clean_word_key(token: str) -> str:
    """提取用于规则判断的小写英文词形（剥离首尾标点）。"""
    return token.strip().strip(".,!?;:\"'()[]{}“”‘’").lower()


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3400 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _strip_internal_word_fields(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """输出标准词级时间戳结构，剥离内部字符索引字段。"""
    return [
        {
            "text": w["text"],
            "start_time": w["start_time"],
            "end_time": w["end_time"],
        }
        for w in words
    ]


def _map_words_to_text(words: list[dict[str, Any]], full_text: str) -> list[dict[str, Any]]:
    """将强制对齐器返回的词序列大小写不敏感地映射到原文字符区间。

    保留原文大小写与全部标点；每个返回词附加 ``orig_start`` 与 ``orig_end``
    （闭区间索引，匹配失败时为 ``-1``）。
    """
    if not words or not full_text:
        return []

    # 剥离标点并建立清洗串索引 -> 原文索引映射
    cleaned_chars: list[str] = []
    clean_to_orig: list[int] = []
    for oi, ch in enumerate(full_text):
        if ch not in _ALL_PUNCT:
            cleaned_chars.append(ch)
            clean_to_orig.append(oi)
    cleaned_lower = "".join(cleaned_chars).lower()
    n_clean = len(cleaned_lower)
    max_slide = 200

    mapped: list[dict[str, Any]] = []
    ci = 0
    last_good_ci = 0
    for word in words:
        token = str(word.get("text", "")).strip()
        if not token or token in _ALL_PUNCT:
            continue
        token_lower = token.lower()
        tlen = len(token_lower)

        # 尝试 1：当前位置直接匹配
        if ci + tlen <= n_clean and cleaned_lower[ci:ci + tlen] == token_lower:
            orig_start = clean_to_orig[ci]
            orig_end = clean_to_orig[ci + tlen - 1]
            ci += tlen
            last_good_ci = ci
        else:
            # 尝试 2：局部前向滑动（跳过空格或个别未对齐字符）
            slide_limit = min(ci + max_slide, n_clean - tlen + 1)
            found = -1
            for j in range(ci + 1, slide_limit):
                if cleaned_lower[j:j + tlen] == token_lower:
                    found = j
                    break
            # 尝试 3：从上次安全位置全局恢复
            if found < 0:
                found = cleaned_lower.find(token_lower, last_good_ci)
            if found >= 0:
                orig_start = clean_to_orig[found]
                orig_end = clean_to_orig[found + tlen - 1]
                ci = found + tlen
                last_good_ci = ci
            else:
                orig_start = -1
                orig_end = -1
                ci = last_good_ci

        mapped.append({
            "text": word["text"],
            "start_time": word["start_time"],
            "end_time": word["end_time"],
            "orig_start": orig_start,
            "orig_end": orig_end,
        })
    return mapped


def _has_soft_punct_between(full_text: str, left_end: int, right_start: int) -> bool:
    """判断两个相邻词之间的原文间隙是否包含非数字软标点（逗号/分号/冒号等）。"""
    if left_end < 0 or right_start <= left_end + 1:
        return False
    for idx in range(left_end + 1, min(right_start, len(full_text))):
        ch = full_text[idx]
        if ch in _SOFT_PUNCT and not is_numeric_punctuation(full_text, idx):
            return True
    return False


def _slice_mapped_utterance(
    full_text: str,
    char_start: int,
    char_end: int,
    words: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """根据原文字符区间与词列表构建带内部偏移信息的 utterance。"""
    text = full_text[char_start:char_end].strip()
    if not text or not words:
        return None
    start_time = words[0]["start_time"]
    end_time = max(w["end_time"] for w in words)
    if end_time <= start_time:
        return None
    return {
        "text": text,
        "start_time": start_time,
        "end_time": end_time,
        "words": words,
        "_char_start": char_start,
        "_char_end": char_end,
    }


def _split_mapped_by_pauses(
    full_text: str,
    char_start: int,
    char_end: int,
    words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """第一层切分：按词间真实声学停顿切开长句，遇到停顿前为连词时自动前移一词。"""
    if len(words) < 4:
        item = _slice_mapped_utterance(full_text, char_start, char_end, words)
        return [item] if item else []

    cut_indices: list[int] = []
    seg_start = 0
    total = len(words)
    i = 1
    while i < total:
        gap = words[i]["start_time"] - words[i - 1]["end_time"]
        if gap < _PAUSE_SPLIT_MS:
            i += 1
            continue

        strong = gap >= _STRONG_PAUSE_SPLIT_MS
        # 保障切后两侧都具备足够时长，避免切出过短片段降低逐句克隆音色稳定性
        min_left_ms = 2200 if strong else 3200
        min_left_words = 4 if strong else 6
        min_right_ms = 2200 if strong else 3000
        min_right_words = 4 if strong else 5

        left_key = _clean_word_key(words[i - 1]["text"])
        candidate = i

        # 说话人常在说出连词后停顿想词（如 "happens so [800ms] mana..."），
        # 将切点前移到连词之前，让两段都保持语法自然完整。
        if left_key in _SHIFT_BEFORE_CONJUNCTIONS and i - 1 > seg_start:
            shifted = i - 1
            if words[shifted]["orig_start"] >= 0:
                left_dur = words[shifted - 1]["end_time"] - words[seg_start]["start_time"]
                if left_dur >= min_left_ms and (shifted - seg_start) >= min_left_words:
                    candidate = shifted
        elif left_key in _WEAK_LEFT_WORDS and gap < 1400:
            # 停顿发生在冠词/介词后面（如 "a [960ms] belt"）通常是找词犹豫，非强停顿时避开。
            i += 1
            continue

        if (
            candidate <= seg_start
            or candidate >= total
            or words[candidate]["orig_start"] < 0
        ):
            i += 1
            continue

        left_dur = words[candidate - 1]["end_time"] - words[seg_start]["start_time"]
        right_dur = words[-1]["end_time"] - words[candidate]["start_time"]
        if (
            left_dur >= min_left_ms
            and (candidate - seg_start) >= min_left_words
            and right_dur >= min_right_ms
            and (total - candidate) >= min_right_words
        ):
            cut_indices.append(candidate)
            seg_start = candidate
            i = candidate + 1
            continue
        i += 1

    if not cut_indices:
        item = _slice_mapped_utterance(full_text, char_start, char_end, words)
        return [item] if item else []

    results: list[dict[str, Any]] = []
    bounds = [0, *cut_indices, total]
    for lo, hi in zip(bounds, bounds[1:]):
        sub_start = char_start if lo == 0 else words[lo]["orig_start"]
        sub_end = char_end if hi == total else words[hi]["orig_start"]
        item = _slice_mapped_utterance(full_text, sub_start, sub_end, words[lo:hi])
        if item:
            results.append(item)
    return results


def _needs_length_split(text: str, words: list[dict[str, Any]], language: str) -> bool:
    """判断单个分句是否仍然过长、需要进入第二层语义/标点拆分。"""
    if len(words) < 12:
        return False
    duration = words[-1]["end_time"] - words[0]["start_time"]
    max_duration, max_words = EN_SENTENCE_LIMITS if language == "en" else (_MAX_UTTERANCE_MS, 36)
    if duration > max_duration:
        return True
    # 短于 6.5 秒时即使语速快也不强行拆分，避免切出 <3 秒碎片影响克隆稳定性
    if duration < 6500:
        return False
    if language in {"zh", "ja"}:
        cjk_count = sum(1 for ch in text if _is_cjk_char(ch))
        return cjk_count > _MAX_CJK_CHARS
    return len(words) > max_words


def _pick_long_split_index(
    full_text: str,
    words: list[dict[str, Any]],
    language: str,
) -> int | None:
    """在超长无标点/连读句中选择最自然的切分词索引（切在 words[i-1] 与 words[i] 之间）。"""
    total = len(words)
    start_t = words[0]["start_time"]
    end_t = words[-1]["end_time"]
    total_dur = max(1, end_t - start_t)

    # 优先保证切后左右均 >= 3.0 秒，既守住逐句克隆稳定性，也避免被迫错过 3.0~3.5 秒处的自然从句边界
    min_left_ms = 3000 if total_dur >= 7000 else int(total_dur * 0.35)
    min_right_ms = 3000 if total_dur >= 7000 else int(total_dur * 0.35)
    candidates = [
        i for i in range(6, total - 5)
        if words[i]["orig_start"] >= 0
        and words[i - 1]["end_time"] - start_t >= min_left_ms
        and end_t - words[i]["start_time"] >= min_right_ms
    ]
    if not candidates:
        candidates = [
            i for i in range(5, total - 4)
            if words[i]["orig_start"] >= 0
        ]
    if not candidates:
        return None

    best_idx: int | None = None
    best_score = float("-inf")
    for i in candidates:
        prev_w = words[i - 1]
        cur_w = words[i]
        score = 0.0

        # 1. 原文软标点（逗号/分号/冒号/顿号）优先级最高
        if _has_soft_punct_between(full_text, prev_w["orig_end"], cur_w["orig_start"]):
            score += 60.0

        # 2. 词间声学停顿（即使不足 500ms，200~450ms 的小气口也是极佳切点）
        gap = max(0, cur_w["start_time"] - prev_w["end_time"])
        score += min(gap, 500) * 0.14

        # 3. 英文语义起句词与短语保护规则
        if language == "en":
            prev_key = _clean_word_key(prev_w["text"])
            cur_key = _clean_word_key(cur_w["text"])
            next_key = _clean_word_key(words[i + 1]["text"]) if i + 1 < total else ""

            # 有气口时优先在整个并列从句之前切，保护「how + 主语」的衔接。
            coordinated_clause = cur_key in {"and", "or"} and next_key == "how" and gap >= 180
            if coordinated_clause or cur_key in _STRONG_CLAUSE_STARTERS:
                score += 34.0
            elif cur_key == "and":
                score += 34.0 if next_key in _AND_CLAUSE_FOLLOWERS else 18.0
            elif cur_key in _PARTICIPLE_CLAUSE_STARTERS and prev_key not in _BAD_LEFT_WORDS:
                score += 22.0
            elif cur_key in _SUBJECT_STARTERS and prev_key not in _BAD_LEFT_WORDS:
                score += 16.0

            if prev_key == "how" and cur_key in _SUBJECT_STARTERS and gap < 350:
                score -= 100.0
            if prev_key in _BAD_LEFT_WORDS and not coordinated_clause:
                score -= 55.0
            if cur_key in _BAD_RIGHT_WORDS:
                score -= 48.0

        # 4. 均衡度微调：略微倾向于切在前半到中后段，避免切出极端不均衡的两端
        ratio = (cur_w["start_time"] - start_t) / total_dur
        score += 12.0 * max(0.0, 1.0 - abs(ratio - 0.5) * 2.0)

        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def _split_long_utterance_recursive(
    full_text: str,
    char_start: int,
    char_end: int,
    words: list[dict[str, Any]],
    language: str,
) -> list[dict[str, Any]]:
    """第二层切分：递归拆分仍超过时长/词数上限的超长句，始终保持原文本切片完整。"""
    text = full_text[char_start:char_end].strip()
    if not _needs_length_split(text, words, language):
        item = _slice_mapped_utterance(full_text, char_start, char_end, words)
        return [item] if item else []

    cut = _pick_long_split_index(full_text, words, language)
    if cut is None or cut <= 0 or cut >= len(words):
        item = _slice_mapped_utterance(full_text, char_start, char_end, words)
        return [item] if item else []

    cut_char = words[cut]["orig_start"]
    left = _split_long_utterance_recursive(full_text, char_start, cut_char, words[:cut], language)
    right = _split_long_utterance_recursive(full_text, cut_char, char_end, words[cut:], language)
    return left + right


def _resegment_mapped_sentence(
    full_text: str,
    char_start: int,
    char_end: int,
    words: list[dict[str, Any]],
    language: str,
) -> list[dict[str, Any]]:
    """对单条对齐句子依次执行：真实停顿切分 -> 超长无标点子句拆分。"""
    pause_parts = _split_mapped_by_pauses(full_text, char_start, char_end, words)
    refined: list[dict[str, Any]] = []
    for part in pause_parts:
        refined.extend(
            _split_long_utterance_recursive(
                full_text,
                part["_char_start"],
                part["_char_end"],
                part["words"],
                language,
            )
        )
    return refined


def _has_spurious_chunk_period(text: str, next_text: str, language: str) -> bool:
    """判断 30 秒块尾的孤立句号是否属于截断伪标点（如 "they just make." | "sense ..."）。"""
    if language != "en":
        return False
    stripped = text.strip()
    if not stripped.endswith(".") or stripped.endswith("..."):
        return False
    tokens = stripped[:-1].strip().split()
    if not tokens:
        return False
    last = _clean_word_key(tokens[-1])
    if last in _DANGLING_TAIL_WORDS:
        return True
    next_clean = next_text.strip()
    if not next_clean:
        return False
    prev = _clean_word_key(tokens[-2]) if len(tokens) >= 2 else ""
    if next_clean[0].islower():
        if last in _DANGLING_VERB_OR_AUX_TAIL:
            return True
        if last.endswith("ly") and len(last) >= 5 and prev in _MODAL_OR_AUX_BEFORE_ADVERB:
            return True
        return False
    # ARK 独立识别下一 VAD 块时常把块首续词大写（如 "can't be." | "Done..."、"will just randomly." | "Create..."）
    next_first = _clean_word_key(next_clean.split(None, 1)[0])
    if (
        last.endswith("ly")
        and len(last) >= 5
        and prev in _MODAL_BEFORE_ADVERB_STRICT
        and next_first not in (_STRONG_CLAUSE_STARTERS | _SUBJECT_STARTERS)
    ):
        return True
    if last in _COPULA_AUX_TAIL and (
        (next_first.endswith(("ed", "ing")) and len(next_first) >= 5)
        or next_first in _IRREGULAR_PARTICIPLES
    ):
        return True
    return False


def _is_truncated_chunk_ending(text: str, language: str, next_text: str = "") -> bool:
    """判断块尾句子是否疑似被 30 秒边界硬截断（无句末标点或截断处被强行补了孤立句号）。"""
    stripped = text.strip()
    if not stripped:
        return False
    if stripped[-1] not in _TERMINAL_PUNCT:
        return True
    return _has_spurious_chunk_period(stripped, next_text, language)


def _stitch_cross_chunk_utterances(
    chunk_groups: list[list[dict[str, Any]]],
    language: str,
) -> list[dict[str, Any]]:
    """缝合因 30 秒截断在块边界被劈开的半句话，并对其重新做词级停顿/语义断句。"""
    stitched: list[dict[str, Any]] = []
    for group in chunk_groups:
        if not group:
            continue
        if (
            stitched
            and stitched[-1].get("words")
            and group[0].get("words")
            and -100 <= group[0]["start_time"] - stitched[-1]["end_time"] <= 450
            and _is_truncated_chunk_ending(stitched[-1]["text"], language, group[0]["text"])
        ):
            prev = stitched.pop()
            first = group[0]
            left_text = prev["text"].strip()
            right_text = first["text"].strip()
            # 去掉截断处模型为悬空词补上的孤立句号，恢复自然连贯语句
            if _has_spurious_chunk_period(left_text, right_text, language):
                left_text = left_text[:-1].rstrip()
            sep = "" if (language in {"zh", "ja"} and left_text and right_text
                         and _is_cjk_char(left_text[-1]) and _is_cjk_char(right_text[0])) else " "
            merged_text = left_text + sep + right_text

            # 合并词流并保障时间戳单调非减
            prev_words = [dict(w) for w in prev["words"]]
            prev_end = prev_words[-1]["end_time"]
            next_words = []
            for w in first["words"]:
                nw = dict(w)
                if nw["start_time"] < prev_end:
                    nw["start_time"] = prev_end
                    nw["end_time"] = max(nw["end_time"], nw["start_time"] + 1)
                next_words.append(nw)
            merged_words = _map_words_to_text(prev_words + next_words, merged_text)
            if merged_words:
                re_split = _resegment_mapped_sentence(merged_text, 0, len(merged_text), merged_words, language)
                if re_split:
                    for u in re_split:
                        stitched.append({
                            "text": u["text"],
                            "start_time": u["start_time"],
                            "end_time": u["end_time"],
                            "words": _strip_internal_word_fields(u["words"]),
                        })
                    stitched.extend(group[1:])
                    continue
            # 映射异常时保持原样，避免丢失文本
            stitched.append(prev)
        stitched.extend(group)
    return stitched


# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------

def _load_forced_aligner(language: str, device: str):
    if language not in {"en", "zh", "ja"}:
        return None

    from ..config import DATA_DIR, MODEL_CACHE_DIR

    local = next((p for p in (
        MODEL_CACHE_DIR / "models/Qwen/Qwen3-ForcedAligner-0.6B",
        DATA_DIR / "asr-models/granite-aligner",
    ) if (p / "config.json").is_file()), None)
    if local is None:
        logger.info("ARK-ASR: 未找到本地强制对齐模型，使用语音区间和标点")
        return None

    import torch
    from qwen_asr import Qwen3ForcedAligner

    return Qwen3ForcedAligner.from_pretrained(
        str(local), dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32, device_map=device,
    )


def _align_utterances(aligner, audio_array: np.ndarray, text: str, start_ms: int,
                      end_ms: int, language: str) -> list[dict[str, Any]]:
    from .qwen3_asr import _split_full_text_to_sentence_ranges

    items = aligner.align(audio=(audio_array, 16000), text=text, language=_LANG_MAP[language])[0].items
    raw_words = [
        {"text": item.text, "start_time": min(end_ms, start_ms + max(0, _to_ms(item.start_time))),
         "end_time": min(end_ms, start_ms + max(0, _to_ms(item.end_time)))}
        for item in items
    ]
    mapped = _map_words_to_text(raw_words, text)
    if not mapped:
        return []

    # 按原文句末强标点先分组，再对每句做词间停顿与超长无标点子句拆分
    sentence_ranges = _split_full_text_to_sentence_ranges(text)
    if not sentence_ranges:
        return []

    grouped_sentences: list[tuple[int, int, list[dict[str, Any]]]] = []
    current_words: list[dict[str, Any]] = []
    current_si = 0
    for word in mapped:
        orig_pos = word["orig_start"]
        if orig_pos < 0:
            current_words.append(word)
            continue
        word_si = current_si
        for si in range(current_si, len(sentence_ranges)):
            s_start, s_end = sentence_ranges[si]
            if s_start <= orig_pos <= s_end:
                word_si = si
                break
        if word_si != current_si and current_words:
            s_start, s_end = sentence_ranges[current_si]
            grouped_sentences.append((s_start, s_end + 1, current_words))
            current_words = []
            current_si = word_si
        current_words.append(word)
    if current_words:
        s_start, s_end = sentence_ranges[current_si]
        grouped_sentences.append((s_start, s_end + 1, current_words))

    refined_raw: list[dict[str, Any]] = []
    for s_start, s_end_excl, s_words in grouped_sentences:
        refined_raw.extend(_resegment_mapped_sentence(text, s_start, s_end_excl, s_words, language))

    # 校验文本完整保留（忽略空白与大小写差异），且允许并夹紧极小边界重叠以减少无谓回退
    compact = "".join(text.split())
    if "".join("".join(u["text"].split()) for u in refined_raw) != compact:
        return []

    utterances: list[dict[str, Any]] = []
    previous_end = start_ms
    for u in refined_raw:
        u_start = max(previous_end, u["start_time"])
        u_end = min(end_ms, u["end_time"])
        if u_end <= u_start:
            return []
        utterances.append({
            "text": u["text"],
            "start_time": u_start,
            "end_time": u_end,
            "words": _strip_internal_word_fields(u["words"]),
        })
        previous_end = u_end
    return utterances


def recognize_speech(
    vocals_file: Path, session: Path, language: str, *, model_id: str | None = None
) -> Path:
    """Recognize speech using ARK-ASR-3B with FSMN-VAD pre-segmentation.

    Pipeline:
    1. Run ``fsmn-vad`` to get time-stamped speech segments.
    2. For each segment, extract audio and transcribe with ARK-ASR-3B.
    3. Align recognized sentences to words with the local checkpoint when available.

    Returns the path to ``metadata/asr.json``.
    """
    metadata_dir = session / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    output_file = metadata_dir / "asr.json"
    if output_file.exists():
        return output_file

    vocals_path = str(vocals_file)
    audio = AudioSegment.from_file(vocals_file)
    duration_ms = len(audio)
    logger.info("ARK-ASR: running FSMN-VAD on %s", vocals_file.name)
    segments = _vad_segments(vocals_path, duration_ms=duration_ms, audio=audio)
    if not segments:
        segments = _force_split(duration_ms)

    model, processor, tokenizer = _load_model()
    device = _resolve_device()
    dtype = next(model.parameters()).dtype
    bad_words_ids = _build_bad_words_ids(tokenizer)
    chunks = []
    for idx, (start_ms, end_ms) in enumerate(segments):
        audio_array = _extract_segment(audio, start_ms, end_ms)
        text = ""
        if audio_array.size:
            text = _transcribe_chunk(audio_array, model, processor, tokenizer, bad_words_ids, device, dtype)
        chunks.append({"start_ms": start_ms, "end_ms": end_ms, "index": idx, "text": text})
        if (idx + 1) % 10 == 0:
            logger.info("ARK-ASR: processed %d/%d segments", idx + 1, len(segments))

    if not any(chunk["text"] for chunk in chunks):
        raise RuntimeError("ARK-ASR-3B did not produce any utterances.")

    # 先释放识别模型再加载对齐器，避免两个模型同时占用显存。
    del model, processor, tokenizer
    release_model()
    try:
        aligner = _load_forced_aligner(language, device)
    except (ImportError, OSError, RuntimeError, ValueError):
        logger.warning("ARK-ASR: 强制对齐器加载失败，使用语音区间和标点", exc_info=True)
        aligner = None

    chunk_groups: list[list[dict[str, Any]]] = []
    try:
        for chunk in chunks:
            text = chunk["text"]
            if not text:
                continue
            start_ms, end_ms = chunk["start_ms"], chunk["end_ms"]
            aligned = []
            if aligner is not None:
                try:
                    audio_array = _extract_segment(audio, start_ms, end_ms)
                    aligned = _align_utterances(aligner, audio_array, text, start_ms, end_ms, language)
                except (RuntimeError, ValueError, IndexError):
                    logger.warning("ARK-ASR: 第 %d 块对齐失败，使用语音区间和标点", chunk["index"] + 1, exc_info=True)
            chunk["timing"] = "forced_alignment" if aligned else "proportional"
            chunk_groups.append(aligned or _distribute_utterances(text, start_ms, end_ms))
    finally:
        if aligner is not None:
            del aligner
            _clear_gpu_cache()

    utterances = _stitch_cross_chunk_utterances(chunk_groups, language)

    full_text = " ".join(chunk["text"] for chunk in chunks if chunk["text"])
    raw_output = metadata_dir / "asr.raw.arkasr.json"
    raw_output.write_text(
        json.dumps({"segments": chunks, "full_text": full_text, "utterances": utterances,
                    "language": language, "model": "AutoArk-AI/ARK-ASR-3B"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    payload = {
        "audio_info": {"duration": duration_ms},
        "result": {
            "text": full_text,
            "utterances": utterances,
        },
    }
    output_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "ARK-ASR: recognized %d segments -> %s", len(utterances), output_file.name
    )
    return output_file
