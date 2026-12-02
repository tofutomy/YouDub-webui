from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from difflib import SequenceMatcher
import logging
from pathlib import Path
import re

import numpy as np
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError

from .youtube_assets import Cue

log = logging.getLogger(__name__)
_WINDOW = 20_000
_STEP = 10_000
_TOLERANCE = 2_000
_MIN_WORDS = 20
_MIN_MATCH = 0.50
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SOUND = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_MUSIC = re.compile(r"\[\s*music\s*\]", re.IGNORECASE)


@dataclass(frozen=True)
class _Window:
    start: int
    end: int
    words: list[str]
    match: float


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.casefold().replace("’", "'"))


def _ms(stamp: float) -> int:
    return round(stamp * 1000)


def _asr_words(segments: list[dict]) -> list[tuple[int, str]]:
    result = []
    for segment in segments:
        words = segment.get("words") or []
        if words:
            for word in words:
                result.extend((_ms(word["start"]), token) for token in _tokens(word["word"]))
        else:
            start, end = _ms(segment["start"]), _ms(segment["end"])
            tokens = _tokens(segment["text"])
            result.extend((start + i * (end - start) // len(tokens), token) for i, token in enumerate(tokens))
    return sorted(result, key=lambda item: item[0])


def _caption_words(cues: list[Cue]) -> list[tuple[int, str]]:
    result = []
    for cue in cues:
        tokens = _tokens(_SOUND.sub("", cue.text))
        result.extend((cue.start + i * (cue.end - cue.start) // len(tokens), token)
                      for i, token in enumerate(tokens))
    return sorted(result, key=lambda item: item[0])


def _words_in(words: list[tuple[int, str]], start: int, end: int) -> list[str]:
    return [word for _, word in words[bisect_left(words, (start, "")):bisect_left(words, (end, ""))]]


def _match(words: list[str], asr: list[tuple[int, str]], start: int, end: int) -> float:
    best = 0.0
    for offset in (-_TOLERANCE, -1000, 0, 1000, _TOLERANCE):
        candidate = _words_in(asr, start + offset, end + offset)
        matched = sum(block.size for block in SequenceMatcher(None, words, candidate, autojunk=False).get_matching_blocks())
        best = max(best, matched / max(len(words), len(candidate)))
    return best


def _reference_windows(cues: list[Cue], duration: int) -> Iterator[tuple[int, int, list[str]]]:
    reference = _caption_words(cues)
    for start in range(0, duration, _STEP):
        end = min(start + _WINDOW, duration)
        words = _words_in(reference, start, end)
        if len(words) >= _MIN_WORDS:
            yield start, end, words


def has_caption_reference(cues: list[Cue], duration: int) -> bool:
    """字幕词数达到局部复识别的要求时，首轮才使用跨窗口上下文。"""
    return bool(cues) and next(_reference_windows(cues, duration), None) is not None


def _suspect_regions(segments: list[dict], cues: list[Cue], duration: int) -> list[list[_Window]]:
    # 少量术语、标点和窗口边缘的时间差不触发重跑。
    asr = _asr_words(segments)
    groups: list[list[_Window]] = []
    for start, end, words in _reference_windows(cues, duration):
        match = _match(words, asr, start, end)
        if match >= _MIN_MATCH:
            continue
        window = _Window(start, end, words, match)
        if not groups or start > groups[-1][-1].end:
            groups.append([])
        groups[-1].append(window)
    return groups


def _inside(segments: list[dict], start: int, end: int) -> list[dict]:
    result = []
    for segment in segments:
        left, right = _ms(segment["start"]), _ms(segment["end"])
        if right <= start or left >= end:
            continue
        if start <= left and right <= end:
            result.append(segment)
            continue
        words = segment.get("words") or []
        if not words:
            if start <= (left + right) // 2 < end:
                result.append({**segment, "start": max(start, left) / 1000, "end": min(end, right) / 1000})
            continue
        kept = [word for word in words if start <= _ms((word["start"] + word["end"]) / 2) < end]
        if kept:
            kept = [{**word, "start": max(start / 1000, word["start"]), "end": min(end / 1000, word["end"])}
                    for word in kept]
            text = "".join(word["word"] for word in kept)
            result.append({**segment, "text": " " + text.lstrip(), "words": kept,
                           "start": kept[0]["start"], "end": kept[-1]["end"]})
    return result


def _shift(segments: list[dict], offset: float) -> list[dict]:
    return [
        {**seg, "start": seg["start"] + offset, "end": seg["end"] + offset,
         "words": [{**word, "start": word["start"] + offset, "end": word["end"] + offset}
                   for word in seg.get("words", [])]}
        for seg in segments if seg["text"].strip()
    ]


def _samples(audio: AudioSegment, start: int, end: int) -> np.ndarray:
    clip = audio[start:end].set_channels(1).set_frame_rate(16000).set_sample_width(2)
    return np.asarray(clip.get_array_of_samples(), dtype=np.float32) / 32768


def _turbo(model, samples: np.ndarray) -> list[dict]:
    return model.transcribe(samples, language="en", word_timestamps=True, verbose=None,
                            condition_on_previous_text=False, temperature=0.0).get("segments", [])


def _parakeet(recognizer, samples: np.ndarray) -> list[dict]:
    from .parakeet_asr import _word_times
    from ._native_asr_audio import timed_sentences

    stream = recognizer.create_stream()
    stream.accept_waveform(16000, samples)
    recognizer.decode_stream(stream)
    result = stream.result
    words = _word_times(result.tokens, result.timestamps, result.durations, 0, round(len(samples) / 16))
    return [
        {"text": " " + item["text"], "start": item["start_time"] / 1000, "end": item["end_time"] / 1000,
         "words": [{"word": " " + w["text"], "start": w["start_time"] / 1000, "end": w["end_time"] / 1000}
                   for w in item["words"]]}
        for item in timed_sentences(words, result.text.strip())
    ]


def _redecode(audio: AudioSegment, start: int, end: int, decode) -> list[dict]:
    result = []
    left = start
    # 中间至多 24 秒，优先在附近较安静的位置切分，两侧保留上下文。
    while left < end:
        right = min(end, left + 24_000)
        if right < end:
            right = min(range(right - 1800, right + 1801, 150),
                        key=lambda t: audio[t - 80:t + 80].rms)
        clip_start, clip_end = max(0, left - 1200), min(len(audio), right + 1200)
        decoded = _shift(decode(_samples(audio, clip_start, clip_end)), clip_start / 1000)
        result.extend(_inside(decoded, left, right))
        left = right
    return result


def _speech_overlaps(cues: list[Cue], start: int, end: int) -> bool:
    return any(c.start < end and c.end > start and _tokens(_SOUND.sub("", c.text)) for c in cues)


def recover(model, audio: AudioSegment, segments: list[dict], cues: list[Cue], source: Path):
    report = []
    alternate = None
    alternate_unavailable = False
    original_audio = None

    def parakeet(samples):
        nonlocal alternate, alternate_unavailable
        if alternate is None and not alternate_unavailable:
            from .parakeet_asr import _recognizer
            try:
                alternate = _recognizer()
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                log.warning("Whisper 字幕复核无法加载 Parakeet：%s", exc)
                alternate_unavailable = True
        if alternate_unavailable:
            raise RuntimeError("Parakeet 不可用")
        return _parakeet(alternate, samples)

    for group in _suspect_regions(segments, cues, len(audio)):
        start, end = group[0].start, group[-1].end
        before = [w.match for w in group]
        record = {"start_time": start, "end_time": end, "reason": "caption_mismatch", "action": "unresolved",
                  "match_before": [round(score, 3) for score in before]}
        report.append(record)
        for method in ("whisper", "parakeet", "original_audio"):
            try:
                if method == "original_audio":
                    if not source.is_file():
                        continue
                    if original_audio is None:
                        original_audio = AudioSegment.from_file(source)
                    candidate = _redecode(original_audio, start, end, lambda clip: _turbo(model, clip))
                else:
                    decode = (lambda clip: _turbo(model, clip)) if method == "whisper" else parakeet
                    candidate = _redecode(audio, start, end, decode)
            except (CouldntDecodeError, ImportError, OSError, RuntimeError, ValueError) as exc:
                log.warning("Whisper 异常区间 %s–%s ms 的 %s 复识别失败：%s", start, end, method, exc)
                continue
            merged = _inside(segments, 0, start) + candidate + _inside(segments, end, len(audio) + 1)
            words = _asr_words(merged)
            after = [_match(w.words, words, w.start, w.end) for w in group]
            if min(after) < _MIN_MATCH or sum(after) - sum(before) < 0.15 * len(group):
                continue
            segments = merged
            record.update(action="replaced", recognizer=method, match_after=[round(score, 3) for score in after])
            break
        else:
            if min(before) <= 0.25:
                record["action"] = "review_required"

    # 字幕缺席不能证明无对白。只有分离轨近乎静音、原片也独立复核为空时，才删无字幕的短句。
    kept = []
    music = [(cue.start, cue.end) for cue in cues if _MUSIC.fullmatch(cue.text.strip())]
    for segment in segments:
        start, end = _ms(segment["start"]), _ms(segment["end"])
        if end <= start or _speech_overlaps(cues, start - _TOLERANCE, end + _TOLERANCE):
            kept.append(segment)
            continue
        left, right = max(0, start - 1000), min(len(audio), end + 1000)
        music_caption = any(a <= start and end <= b for a, b in music)
        # 长音乐也逐条核对，避免用短句规则删掉大段结果。
        quiet = end - start <= 3000 and audio[left:right].dBFS <= -60
        if not music_caption and (not quiet or not source.is_file()):
            kept.append(segment)
            continue

        try:
            if source.is_file():
                clip = (original_audio[left:right] if original_audio is not None else
                        AudioSegment.from_file(source, start_second=left / 1000, duration=(right - left) / 1000))
                decoded = parakeet(_samples(clip, 0, len(clip)))
            else:
                decoded = parakeet(_samples(audio, left, right))
        except (CouldntDecodeError, ImportError, OSError, RuntimeError, ValueError):
            decoded = None

        if decoded == []:
            reason = "music_caption" if music_caption else "silent_vocals_confirmed_on_source"
            report.append({"start_time": start, "end_time": end, "reason": reason,
                           "action": "removed", "recognizer": "parakeet"})
        else:
            kept.append(segment)
            if music_caption and decoded is not None:
                report.append({"start_time": start, "end_time": end, "reason": "music_caption",
                               "action": "unresolved"})
    return kept, report
