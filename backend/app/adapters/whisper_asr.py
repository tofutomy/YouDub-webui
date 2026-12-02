from __future__ import annotations

import gc
import json
import logging
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from pydub import AudioSegment

from ..devices import resolve_device
from . import whisper_caption_recovery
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


def _uncovered_voice(vocals_file: Path, audio: AudioSegment, segments: list,
                     known_gaps: list[tuple[int, int]]) -> list[tuple[int, int]]:
    # 缺字幕时，用语音活动检测找持续讲话的空档。VAD 不可用则沿用 Whisper 的跳窗补识别。
    covered = [(_to_ms(seg["start"]), _to_ms(seg["end"])) for seg in segments]
    duration = len(audio)
    cursor = 0
    gaps = []
    for start, end in sorted([*covered, *known_gaps, (duration, duration)]):
        if start - cursor >= 8000 and audio[cursor:start].dBFS > -50:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if not gaps:
        return []
    try:
        from .ark_asr import _vad_segments
        speech = _vad_segments(str(vocals_file))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        log.warning("Whisper 无字幕语音检测不可用：%s", exc)
        return []

    detected = []
    for start, end in gaps:
        for left in range(start, end, 30_000):
            right = min(left + 30_000, end)
            voiced = [(max(a, left), min(b, right)) for a, b in speech if a < right and b > left]
            if sum(b - a for a, b in voiced) >= 8000:
                detected.append((voiced[0][0], voiced[-1][1]))
    return detected


def _recover_window_gaps(model, vocals_file: Path, audio: AudioSegment, segments: list, language: str, *,
                         cues: list[Cue] | None = None, check_voice: bool = False):
    gaps = _caption_gap_candidates(audio, segments, cues) if cues else _window_gap_candidates(audio, segments)
    if check_voice and not cues:
        gaps = sorted([*gaps, *_uncovered_voice(vocals_file, audio, segments, gaps)])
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


# 过滤大段纯音乐/无人声空档的参数（保守阈值，避免误裁轻声对白或打断上下文）
_SILENCE_FRAME_MS = 250
_MIN_SKIP_SILENCE_MS = 6000
_CLIP_PAD_MS = 1000
_HALLUCINATION_SILENCE_THRESHOLD_S = 2.0


def _speech_clip_timestamps(audio: AudioSegment) -> list[float] | None:
    """检测人声分离轨中的大段无人声/纯音乐静音区，返回需要解码的宏语音区间（秒）。

    仅在检测到至少一段连续 >= 6 秒的明显低能量空档（同时低于 -50 dBFS 且比正常人声低
    26 dB 以上）时才启用分片；普通连续讲话视频返回 None，保持原生全段解码行为。
    """
    duration_ms = len(audio)
    if duration_ms < _MIN_SKIP_SILENCE_MS + _SILENCE_FRAME_MS:
        return None

    mono = audio.set_channels(1)
    sample_width = mono.sample_width
    scale = float(1 << (8 * sample_width - 1)) if sample_width in (1, 2, 4) else 32768.0
    samples = np.asarray(mono.get_array_of_samples(), dtype=np.float32) / scale
    if sample_width == 1:
        # 8-bit PCM 为无符号偏移
        samples = samples - 1.0

    frame_samples = max(1, int(round(mono.frame_rate * _SILENCE_FRAME_MS / 1000)))
    frame_count = len(samples) // frame_samples
    if frame_count < 4:
        return None

    blocks = samples[:frame_count * frame_samples].reshape(frame_count, frame_samples)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    frame_dbfs = 20.0 * np.log10(np.maximum(rms, 1e-9))

    active_dbfs = frame_dbfs[frame_dbfs > -55.0]
    if active_dbfs.size == 0:
        return None

    # 保守安静门限：同时低于 -50 dBFS 且比正常说话 85 分位低 26 dB，避免误剪轻声人声
    ref_dbfs = float(np.percentile(active_dbfs, 85))
    quiet_dbfs = min(-50.0, ref_dbfs - 26.0)
    voiced = frame_dbfs >= quiet_dbfs

    # 收集有声区间
    raw_spans: list[tuple[int, int]] = []
    idx = 0
    while idx < frame_count:
        if not voiced[idx]:
            idx += 1
            continue
        start_idx = idx
        while idx < frame_count and voiced[idx]:
            idx += 1
        start_ms = start_idx * _SILENCE_FRAME_MS
        end_ms = min(duration_ms, idx * _SILENCE_FRAME_MS)
        raw_spans.append((start_ms, end_ms))
    if not raw_spans:
        return None

    # 将间隔小于 _MIN_SKIP_SILENCE_MS 的有声区间合并为宏语音块，保持 Whisper 长上下文
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for start_ms, end_ms in raw_spans[1:]:
        prev_start, prev_end = merged[-1]
        if start_ms - prev_end < _MIN_SKIP_SILENCE_MS:
            merged[-1] = (prev_start, max(prev_end, end_ms))
        else:
            merged.append((start_ms, end_ms))

    # 两侧各外扩安全余量，并合并外扩后产生重叠的区间
    padded: list[tuple[int, int]] = []
    for start_ms, end_ms in merged:
        p_start = max(0, start_ms - _CLIP_PAD_MS)
        p_end = min(duration_ms, end_ms + _CLIP_PAD_MS)
        if padded and p_start <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], p_end))
        else:
            padded.append((p_start, p_end))

    # 仅当确实跳过了 >= 6 秒的纯无人声区域时才传 clip_timestamps
    covered_ms = sum(end_ms - start_ms for start_ms, end_ms in padded)
    if duration_ms - covered_ms < _MIN_SKIP_SILENCE_MS:
        return None

    return [round(stamp / 1000, 3) for span in padded for stamp in span]


def recognize_speech(vocals_file: Path, session: Path, language: str) -> Path:
    metadata_dir = session / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    output_file = metadata_dir / "asr.json"
    if output_file.exists():
        return output_file

    audio = AudioSegment.from_file(vocals_file)
    speech_clips = _speech_clip_timestamps(audio)
    cues = read_session_cues(session) if language == "en" else []
    caption_context = whisper_caption_recovery.has_caption_reference(cues, len(audio))
    model = _load_model()
    transcribe_kwargs = {
        "language": language,
        "word_timestamps": True,
        "verbose": False,
        # 有原字幕可以及时发现跨窗口复读，允许首轮利用上下文；局部复识别关闭。
        "condition_on_previous_text": caption_context,
        # 对被 >= 2 秒静音包围的异常词片段触发内置静音跳过
        "hallucination_silence_threshold": _HALLUCINATION_SILENCE_THRESHOLD_S,
    }
    if speech_clips:
        transcribe_kwargs["clip_timestamps"] = speech_clips
        log.info("Whisper 跳过大段无人声/纯音乐区间，仅解码 %d 个语音宏区间", len(speech_clips) // 2)

    result = model.transcribe(str(vocals_file), **transcribe_kwargs)

    # 保存首次解码的原生数据，便于和补识别、分句后的产物对照。
    (metadata_dir / "asr.raw.whisper.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    segments = result.get("segments") or []
    turbo = os.getenv("WHISPER_MODEL", "large-v3-turbo") in {"turbo", "large-v3-turbo"}
    if not segments and not (turbo or caption_context):
        raise RuntimeError("Whisper did not return any segments.")

    segments, recovery = _recover_window_gaps(
        model, vocals_file, audio, segments, language, cues=cues, check_voice=turbo,
    )
    caption_report = []
    if cues and (turbo or caption_context):
        segments, caption_report = whisper_caption_recovery.recover(
            model, audio, segments, cues, session / "media" / "video_source.mp4",
        )
        report_file = metadata_dir / "whisper_caption_recovery.json"
        if caption_report:
            report_file.write_text(json.dumps(caption_report, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            report_file.unlink(missing_ok=True)
        unresolved = [row for row in caption_report if row["action"] == "review_required"]
        if unresolved:
            ranges = "、".join(f"{row['start_time'] / 1000:.2f}–{row['end_time'] / 1000:.2f} 秒"
                              for row in unresolved)
            raise RuntimeError(f"ASR 待复核：{ranges}。原字幕与复识别结果仍有明显差异。")

    if not segments:
        raise RuntimeError("Whisper did not return any speech segments.")

    text = ("".join(seg["text"] for seg in segments)
            if recovery or caption_report else (result.get("text") or ""))
    payload = {
        "audio_info": {"duration": len(audio)},
        "result": {"text": text.strip(), "utterances": _convert_segments(segments)},
    }
    if recovery:
        payload["whisper_gap_recovery"] = recovery
    if caption_report:
        payload["whisper_caption_recovery"] = caption_report
    output_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_file
