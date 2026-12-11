from __future__ import annotations

from bisect import bisect_right
import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Filler-word filter — multi-language (en / zh / ja)
# ---------------------------------------------------------------------------

# Multi-character filler phrases (longest-first so shorter substrings don't
# eat parts of longer phrases).
_FILLER_PHRASES: list[str] = sorted([
    # English
    "you know", "i mean", "sort of", "kind of",
    # Chinese
    "就是说", "怎么说", "这样子", "就是说呢", "那个那个", "这个这个",
    # Japanese
    "あのう", "ええと", "あのー", "えーと", "そうですね", "なんか",
    "はぁ", "ふぅ", "はぁー", "うぅ", "あぁ",
], key=len, reverse=True)

# Word-level fillers (English / romanised interjections).
_FILLER_WORDS: set[str] = {
    "um", "uh", "ah", "er", "hmm", "mm", "mmm", "Mmhmm", "hm", "huh", "eh", "oh",
    "ugh", "ahem", "erm", "like", "well", "so", "actually",
    "basically", "literally", "right", "okay", "yeah", "yep", "yup",
    "nope", "nah", "mhm", "pff", "tsk", "shh", "whoa", "wow",
    "ooh", "aah", "haha", "hehe", "hoho", "lala", "dada", "baba",
    "gaga", "dunno", "gonna", "wanna", "gotta", "kinda", "sorta",
    "yay", "boo", "phew", "duh", "meh", "bleh", "blah", "wah",
    "eww", "yuck", "yum", "ouch", "oops", "whoops", "huhuhu",
}

# CJK single-character fillers — each char is one token.
_FILLER_CHARS_CJK: set[str] = set(
    # Chinese
    "嗯啊呃哦噢唔哼哈呵哎唉呀哟嘛呢吧哇咦嘿诶呐咯咧啵嘞喽喔哒咩喵呱"
    "咔嘭咚啪吱嘶嘻嘘噗咻嘣嘎啦嘤咿吖嗷咕嘟哔啵呵嘛嘿呐呗嘞啰咯噢嚯"
    # Japanese hiragana common fillers
    "あのえうんまさはいへふーらおやれわをがぎぐげござじずぜぞだぢづでど"
    "ばびぶべぼぱぴぷぺぽゃゅょっ"
)

# Punctuation / symbol regex (Unicode + CJK punctuation).
# Python's built-in re doesn't support \p{…} — use explicit ranges.
_PUNCT_RE = re.compile(
    r"[\s"
    r"\u0020-\u002F"   # ASCII punctuation & symbols  !"#$%&'()*+,-./
    r"\u003A-\u0040"   # :;<=>?@
    r"\u005B-\u0060"   # [\]^_`
    r"\u007B-\u007E"   # {|}~
    r"\u00A0-\u00BF"   # Latin-1 punctuation
    r"\u2000-\u206F"   # General Punctuation
    r"\u3000-\u303F"   # CJK Symbols and Punctuation
    r"\uFE30-\uFE4F"   # CJK Compatibility Forms
    r"\uFF01-\uFF0F"   # Fullwidth ASCII variants
    r"\uFF1A-\uFF20"
    r"\uFF3B-\uFF40"
    r"\uFF5B-\uFF65"
    r"]+",
    re.UNICODE,
)


def _strip_punctuation(text: str) -> str:
    """Remove punctuation / whitespace / symbols, keep only word characters."""
    return _PUNCT_RE.sub(" ", text).strip()


def _is_all_filler(text: str) -> bool:
    """Return True when *every* content token is a filler word/char.

    Punctuation is ignored so that ``嗯。`` or ``um,`` are considered 100 % filler.
    """
    cleaned = _strip_punctuation(text)
    if not cleaned:
        return True  # only punctuation → treat as filler

    # 1. Remove multi-char filler phrases first.
    for phrase in _FILLER_PHRASES:
        cleaned = cleaned.replace(phrase, " ")

    # 2. Split into tokens.
    parts = cleaned.split()
    tokens: list[str] = []
    for part in parts:
        # If every character is CJK, split into individual chars.
        cjk = [c for c in part if _is_cjk(c)]
        if len(cjk) == len(part):
            tokens.extend(cjk)
        else:
            tokens.append(part.lower())

    if not tokens:
        return True

    return all(t in _FILLER_WORDS or t in _FILLER_CHARS_CJK for t in tokens)


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF    # CJK Unified
        or 0x3400 <= cp <= 0x4DBF  # CJK Extension A
        or 0x3040 <= cp <= 0x309F  # Hiragana
        or 0x30A0 <= cp <= 0x30FF  # Katakana
    )


def _filter_fillers(utterances: list[dict], log_path: Path | None = None) -> list[dict]:
    """Remove utterances that consist entirely of filler words / punctuation.

    Returns the filtered list and, when *log_path* is given, writes a JSON
    record of every removed sentence.
    """
    kept: list[dict] = []
    removed: list[dict] = []
    for idx, u in enumerate(utterances):
        if _is_all_filler(u.get("text", "")):
            removed.append({
                "original_index": idx,
                "text": u["text"],
                "start_time": u.get("start_time"),
                "end_time": u.get("end_time"),
            })
        else:
            kept.append(u)

    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            json.dumps(
                {
                    "original_count": len(utterances),
                    "kept_count": len(kept),
                    "filtered_count": len(removed),
                    "removed": removed,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    return kept


# ---------------------------------------------------------------------------
# Consecutive-short-utterance dedup
# ---------------------------------------------------------------------------
_DEDUP_MAX_TEXT_LEN = 4        # only dedup utterances with ≤ 4 chars
_DEDUP_MAX_GAP_MS = 1000       # consecutive gap ≤ 1 s
_DEDUP_MAX_DURATION_MS = 4000  # cap merged duration at 4 s


def _dedup_repeated(utterances: list[dict],
                    max_text_len: int = _DEDUP_MAX_TEXT_LEN,
                    max_gap: int = _DEDUP_MAX_GAP_MS,
                    max_duration: int = _DEDUP_MAX_DURATION_MS,
                    log_path: Path | None = None) -> list[dict]:
    """Merge consecutive identical short utterances.

    When the same short text (≤ *max_text_len* chars) repeats within
    *max_gap* ms, keep only the first occurrence and extend its end_time
    to cover later ones (capped so the merged span ≤ *max_duration* ms).
    """
    if not utterances:
        return utterances

    kept: list[dict] = []
    removed: list[dict] = []
    prev = {**utterances[0]}

    for u in utterances[1:]:
        text = u["text"]
        same = (text == prev["text"]
                and _speaker(u) == _speaker(prev)
                and len(text) <= max_text_len
                and (u["start_time"] - prev["end_time"]) <= max_gap)
        if same:
            # extend prev, but cap the total duration
            cap = prev["start_time"] + max_duration
            prev["end_time"] = min(u["end_time"], cap)
            removed.append({
                "text": u["text"],
                "start_time": u["start_time"],
                "end_time": u["end_time"],
            })
        else:
            kept.append(prev)
            prev = {**u}
    kept.append(prev)

    if log_path and removed:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        existing: dict = {}
        if log_path.exists():
            try:
                existing = json.loads(log_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        existing["dedup_removed"] = removed
        existing["dedup_removed_count"] = len(removed)
        existing["dedup_kept_count"] = len(kept)
        log_path.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return kept


def _start_pad(idx: int, utts: list, start_pad: int, end_pad: int, min_gap: int) -> int:
    orig_start = utts[idx]["start_time"]
    if idx == 0:
        return max(0, orig_start - start_pad)

    prev_end = utts[idx - 1]["end_time"]
    gap = orig_start - prev_end
    total = start_pad + end_pad

    if gap >= total + min_gap:
        return orig_start - start_pad
    if gap > min_gap:
        share = int((gap - min_gap) * start_pad / total)
        return orig_start - share
    return prev_end + gap // 2


def _end_pad(idx: int, utts: list, duration: int, start_pad: int, end_pad: int, min_gap: int) -> int:
    orig_end = utts[idx]["end_time"]
    if idx == len(utts) - 1:
        return min(duration, orig_end + end_pad) if duration else orig_end + end_pad

    next_start = utts[idx + 1]["start_time"]
    gap = next_start - orig_end
    total = start_pad + end_pad

    if gap >= total + min_gap:
        return orig_end + end_pad
    if gap > min_gap:
        share = int((gap - min_gap) * end_pad / total)
        return orig_end + share
    return orig_end + gap // 2


def _apply_padding(utts: list, duration: int, start_pad: int, end_pad: int) -> list:
    if not utts:
        return utts

    min_gap = 50
    result = []
    for idx in range(len(utts)):
        new_start = _start_pad(idx, utts, start_pad, end_pad, min_gap)
        new_end = _end_pad(idx, utts, duration, start_pad, end_pad, min_gap)
        clamped_end = min(duration, new_end) if duration else new_end
        result.append({
            **utts[idx],
            "start_time": max(0, new_start),
            "end_time": clamped_end,
        })
    return result


def _normalize(utterances: list) -> list:
    result = []
    for utterance in utterances:
        text = utterance.get("text", "").strip()
        if not text:
            continue
        row = {"text": text, "start_time": utterance["start_time"], "end_time": utterance["end_time"]}
        for key in ("speaker", "additions"):
            if key in utterance:
                row[key] = utterance[key]
        result.append(row)
    return result


def _speaker(utterance: dict) -> str | None:
    speaker = utterance.get("speaker")
    additions = utterance.get("additions")
    if isinstance(additions, dict):
        speaker = additions.get("speaker", speaker)
    return None if speaker is None else str(speaker)


def _merge_short_segments(utterances: list[dict], language: str, turn_starts: list[int]) -> list[dict]:
    merged: list[dict] = []
    for current in utterances:
        if merged:
            previous = merged[-1]
            start = previous["start_time"]
            end = max(previous["end_time"], current["end_time"])
            cut = bisect_right(turn_starts, start)
            # 使用补边前的音频时间。字幕换人标记可以补足模型缺失的说话人标签。
            if (min(previous["end_time"] - start, current["end_time"] - current["start_time"]) < 2000
                    and -200 <= current["start_time"] - previous["end_time"] <= 500
                    and end - start <= 8000
                    and _speaker(previous) == _speaker(current)
                    and (cut == len(turn_starts) or turn_starts[cut] >= end)):
                left, right = previous["text"], current["text"]
                separator = ""
                if language != "zh" or (left[-1].isascii() and right[0].isascii()):
                    separator = " "
                merged[-1] = {**previous, "text": left + separator + right, "end_time": end}
                continue
        merged.append(current)
    return merged


def fix_asr_sentences(asr_file: Path, session: Path,
                     start_pad: int = 100, end_pad: int = 300,
                     language: str = "en",
                     filter_fillers: bool = False, *,
                     merge_short_sentences: bool = False,
                     speaker_timeline=None,
                     asr_model: str = "",
                     ) -> Path:
    output_file = session / "metadata" / "asr_fixed.json"
    if output_file.exists():
        return output_file

    data = json.loads(Path(asr_file).read_text(encoding="utf-8"))
    from ._asr_punctuation import merge_source_decimal_splits
    from ._asr_resegment import _VocalPauseIndex, apply_speaker_timeline, resegment_utterances

    result = data["result"]
    utterances = merge_source_decimal_splits(result["utterances"], result.get("text") or "")
    duration = data.get("audio_info", {}).get("duration", 0)

    # 读取字幕换人标记（>>），用于词级重切与短句合并时避免跨说话人拼接
    turn_starts: list[int] = []
    if language == "en":
        from .youtube_assets import read_session_cues

        turn_starts = [cue.start for cue in read_session_cues(session) if cue.text.startswith(">>")]

    # 利用词级时间戳与原片人声停顿修复句中硬切（无 words 字段时自动透传）
    vocals_file = session / "media" / "audio_vocals.wav"
    pause_index = _VocalPauseIndex(vocals_file if vocals_file.is_file() else None)
    if speaker_timeline is not None:
        utterances = apply_speaker_timeline(
            utterances, language, speaker_timeline, turn_starts=turn_starts, pause_index=pause_index,
        )
    sentence_limits = None
    if language == "en" and asr_model.startswith("arkasr:"):
        from .ark_asr import EN_SENTENCE_LIMITS

        sentence_limits = EN_SENTENCE_LIMITS
    utterances = resegment_utterances(
        utterances,
        language=language,
        turn_starts=turn_starts,
        sentence_limits=sentence_limits,
        pause_index=pause_index,
    )

    new_utts = _normalize(utterances)
    if not new_utts:
        raise RuntimeError("ASR result has no utterances.")

    # ---- filler-word filter (before padding) ----
    filtered_count = 0
    if filter_fillers:
        before = len(new_utts)
        filter_log = session / "metadata" / "filtered_sentences.json"
        new_utts = _filter_fillers(new_utts, log_path=filter_log)
        filtered_count = before - len(new_utts)
        if not new_utts:
            raise RuntimeError("All utterances were filtered out as filler words.")
    # --------------------------------------------

    # ---- consecutive-short-utterance dedup (after filler filter) ----
    if filter_fillers:
        dedup_log = session / "metadata" / "filtered_sentences.json"
        before_dedup = len(new_utts)
        new_utts = _dedup_repeated(new_utts, log_path=dedup_log)
        dedup_count = before_dedup - len(new_utts)
        filtered_count += dedup_count
    # --------------------------------------------

    if merge_short_sentences:
        merge_boundaries = turn_starts
        if speaker_timeline is not None:
            merge_boundaries = sorted(set(turn_starts + speaker_timeline.changes))
        new_utts = _merge_short_segments(new_utts, language, merge_boundaries)

    padded = _apply_padding(new_utts, duration, start_pad, end_pad)
    payload = {
        "audio_info": data.get("audio_info", {}),
        "result": {"text": data["result"].get("text", ""), "utterances": padded},
    }
    output_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_file
