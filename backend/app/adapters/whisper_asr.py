from __future__ import annotations

import gc
import json
import logging
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from pydub import AudioSegment

from ..devices import resolve_device
from .youtube_assets import Cue, read_session_cues

log = logging.getLogger(__name__)
_MODEL = None


def _whisper_cache_file(whisper, name: str, download_root: str | None) -> Path | None:
    if not download_root:
        return None
    model_url = getattr(whisper, "_MODELS", {}).get(name)
    if not model_url:
        return None
    filename = Path(urlparse(model_url).path).name
    if not filename:
        return None
    return Path(download_root).expanduser() / filename


def _is_checksum_error(exc: RuntimeError) -> bool:
    return "sha256 checksum" in str(exc).lower()


def _remove_corrupt_whisper_cache(whisper, name: str, download_root: str | None) -> bool:
    cache_file = _whisper_cache_file(whisper, name, download_root)
    if not cache_file or not cache_file.exists():
        return False
    cache_file.unlink()
    return True


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    import whisper

    name = os.getenv("WHISPER_MODEL", "large-v3-turbo")
    whisper_device = resolve_device("whisper").selected
    download_root = os.getenv("WHISPER_DOWNLOAD_ROOT") or None
    try:
        _MODEL = whisper.load_model(name, device=whisper_device, download_root=download_root)
    except RuntimeError as exc:
        if not _is_checksum_error(exc):
            raise
        if not _remove_corrupt_whisper_cache(whisper, name, download_root):
            raise
        _MODEL = whisper.load_model(name, device=whisper_device, download_root=download_root)

    return _MODEL


def release_model() -> None:
    """Release the Whisper model from GPU memory.

    Call this after ``recognize_speech`` completes to free VRAM when the
    model is no longer needed.  Subsequent calls to ``recognize_speech``
    will reload the model automatically.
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


def _to_ms(seconds: float) -> int:
    return int(round(float(seconds) * 1000))


def _convert_words(words: list) -> list:
    return [
        {
            "text": w.get("word", ""),
            "start_time": _to_ms(w.get("start", 0.0)),
            "end_time": _to_ms(w.get("end", 0.0)),
        }
        for w in words or []
    ]


def _convert_segments(segments: list) -> list:
    return [
        {
            "text": seg.get("text", "").strip(),
            "start_time": _to_ms(seg.get("start", 0.0)),
            "end_time": _to_ms(seg.get("end", 0.0)),
            "words": _convert_words(seg.get("words", [])),
        }
        for seg in segments
    ]



def _caption_gap_candidates(audio: AudioSegment, segments: list, cues: list[Cue]) -> list[tuple[int, int]]:
    # 长时间显示的旧字幕不构成新讲话。只看空档内新出现、有正文的字幕。
    speech_starts = [
        cue.start for cue in cues
        if any(ch.isalnum() for ch in re.sub(r"\[[^\]]*\]|\([^)]*\)", "", cue.text))
    ]
    cursor = 0
    gaps = []
    boundaries = [(_to_ms(seg["start"]), _to_ms(seg["end"])) for seg in segments]
    for start, end in [*boundaries, (len(audio), len(audio))]:
        stop = min(start, len(audio))
        if stop - cursor >= 8000:
            for left in range(cursor, stop, 30000):
                right = min(left + 30000, stop)
                if any(left <= onset < right for onset in speech_starts) and audio[left:right].dBFS > -50:
                    gaps.append((left, right))
        cursor = max(cursor, end)
    return gaps


def _window_gap_candidates(audio: AudioSegment, segments: list) -> list[tuple[int, int]]:
    from whisper.audio import FRAMES_PER_SECOND, N_FRAMES

    gaps = []
    for before, after in zip(segments, segments[1:]):
        seek = before.get("seek")
        next_seek = after.get("seek")
        if type(seek) is not int or type(next_seek) is not int or next_seek - seek != N_FRAMES:
            continue
        # 无原字幕时仍可用完整解码窗口跳转定位疑似漏段。
        start = _to_ms(before["end"])
        stop = min(_to_ms(after["start"]), _to_ms(next_seek / FRAMES_PER_SECOND))
        if stop - start >= 8000 and audio[start:stop].dBFS > -50:
            gaps.append((start, stop))
    return gaps


def _recover_window_gaps(model, vocals_file: Path, audio: AudioSegment, segments: list, language: str, *,
                         cues: list[Cue] | None = None):
    gaps = _caption_gap_candidates(audio, segments, cues) if cues else _window_gap_candidates(audio, segments)
    if not gaps:
        return segments, []

    try:
        retry = model.transcribe(
            str(vocals_file), language=language, word_timestamps=True, verbose=None,
            condition_on_previous_text=False, temperature=0.0,
            clip_timestamps=[stamp / 1000 for gap in gaps for stamp in gap],
        )
    except (RuntimeError, ValueError) as exc:
        log.warning("Whisper 跳过区间补识别失败，保留原识别结果：%s", exc)
        return segments, []

    extra, report = [], []
    for start, stop in gaps:
        recovered = [
            seg for seg in retry.get("segments", ())
            if start <= _to_ms(seg["start"]) < _to_ms(seg["end"]) <= stop
            and seg.get("text", "").strip()
            and seg.get("avg_logprob", float("-inf")) >= -0.6
            and seg.get("no_speech_prob", 1.0) <= 0.5
        ]
        if sum(len(seg.get("words") or ()) for seg in recovered) >= 4:
            extra.extend(recovered)
            report.append({"start_time": start, "end_time": stop, "added_segments": len(recovered)})
    if not extra:
        return segments, []
    return sorted([*segments, *extra], key=lambda seg: seg["start"]), report


def recognize_speech(vocals_file: Path, session: Path, language: str) -> Path:
    metadata_dir = session / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    output_file = metadata_dir / "asr.json"
    if output_file.exists():
        return output_file

    model = _load_model()
    result = model.transcribe(
        str(vocals_file),
        language=language,
        word_timestamps=True,
        verbose=False,
    )

    # 保存首次解码的原生数据，便于和补识别、分句后的产物对照。
    (metadata_dir / "asr.raw.whisper.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    segments = result.get("segments") or []
    if not segments:
        raise RuntimeError("Whisper did not return any segments.")

    audio = AudioSegment.from_file(vocals_file)
    cues = read_session_cues(session) if language == "en" else []
    segments, recovery = _recover_window_gaps(model, vocals_file, audio, segments, language, cues=cues)
    text = "".join(seg["text"] for seg in segments) if recovery else (result.get("text") or "")
    payload = {
        "audio_info": {"duration": len(audio)},
        "result": {"text": text.strip(), "utterances": _convert_segments(segments)},
    }
    if recovery:
        payload["whisper_gap_recovery"] = recovery
    output_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_file
