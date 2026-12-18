"""为每个已确认的说话人选择固定原声及匹配转写。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

# 固定原声参考片段筛选参数：在理想时长窗内避开异常轻声、削波与大段静音片段
_IDEAL_MIN_SEC = 2.5
_IDEAL_MAX_SEC = 8.0
_TARGET_SEC = 5.2
_LONG_MIN_SEC = 8.0
_LONG_MAX_SEC = 11.0
_LONG_TARGET_SEC = 9.5
_ACTIVE_FRAME_SEC = 0.05
_ACTIVE_RMS_GATE = 0.0056  # 约 -45 dBFS
_MIN_ADAPTIVE_GATE = 0.001  # 约 -60 dBFS，兼容整体录音很轻的视频
_SILENCE_RMS_FLOOR = 1e-6
_LOW_OUTLIER_DB = 2.0
_HIGH_OUTLIER_DB = 4.0
_CLIP_PEAK_LIMIT = 0.99
_MIN_ACTIVE_RATIO = 0.50


@dataclass(frozen=True)
class _VoiceCandidate:
    reference: Path
    transcript: str
    duration: float
    rms_db: float | None
    active_ratio: float
    peak: float
    dubbing_joined: bool


def _probe_candidate(
    reference: Path, transcript: str, *, dubbing_joined: bool = False,
) -> _VoiceCandidate | None:
    """测量参考切片的时长、有效说话段 RMS（dBFS）、有声占比与峰值。"""
    try:
        info = sf.info(reference)
        duration = info.duration
        if duration <= 0:
            return None
        data, sr = sf.read(reference, dtype="float32", always_2d=True)
    except (RuntimeError, OSError):
        return None

    if data.size == 0 or sr <= 0:
        return _VoiceCandidate(reference, transcript, duration, None, 0.0, 0.0, dubbing_joined)

    mono = data.mean(axis=1)
    peak = float(np.max(np.abs(mono)))
    # 整体偏轻的录音下按峰值自适应放宽有声门限，避免把正常轻声误判为静音
    gate = min(_ACTIVE_RMS_GATE, max(_MIN_ADAPTIVE_GATE, peak * 0.08))
    frame_len = max(1, int(sr * _ACTIVE_FRAME_SEC))
    frame_count = len(mono) // frame_len
    if frame_count > 0:
        frames = mono[: frame_count * frame_len].reshape(frame_count, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        active = frame_rms[frame_rms > gate]
        active_ratio = float(len(active)) / frame_count
        if len(active) > 0:
            rms = float(np.sqrt(np.mean(active * active)))
        else:
            rms = float(np.sqrt(np.mean(mono * mono)))
    else:
        rms = float(np.sqrt(np.mean(mono * mono)))
        active_ratio = 1.0 if rms > gate else 0.0

    rms_db = 20.0 * math.log10(rms) if rms > _SILENCE_RMS_FLOOR else None
    return _VoiceCandidate(reference, transcript, duration, rms_db, active_ratio, peak, dubbing_joined)


def _select_best_candidate(
    candidates: list[_VoiceCandidate], *, prefer_long_reference: bool = False,
) -> _VoiceCandidate:
    """在同说话人的候选中优先挑选时长合适且响度具代表性的参考切片。"""
    audible = [c for c in candidates if c.rms_db is not None]
    if audible:
        ideal_audible = [c for c in audible if _IDEAL_MIN_SEC <= c.duration <= _IDEAL_MAX_SEC]
        pool = ideal_audible or audible
        median_db: float | None = float(np.median([c.rms_db for c in pool if c.rms_db is not None]))
    else:
        median_db = None

    def _rank(c: _VoiceCandidate) -> tuple[bool, bool, bool, bool, float, float]:
        is_silent = c.rms_db is None
        out_of_duration = not (_IDEAL_MIN_SEC <= c.duration <= _IDEAL_MAX_SEC)
        if median_db is None or is_silent:
            is_outlier = False
            quiet_penalty = 0.0
        else:
            # 避开明显低于中位数的轻声句、极端喊叫/削波句以及大片静音句
            is_outlier = (
                c.rms_db < median_db - _LOW_OUTLIER_DB
                or c.rms_db > median_db + _HIGH_OUTLIER_DB
                or c.peak >= _CLIP_PEAK_LIMIT
                or c.active_ratio < _MIN_ACTIVE_RATIO
            )
            quiet_penalty = max(0.0, median_db - c.rms_db) if is_outlier else 0.0
        # 优先选有完整句尾的自然长句，合句和音质异常的长句走原有回退排序。
        if (
            prefer_long_reference and not is_silent and not is_outlier
            and _LONG_MIN_SEC <= c.duration <= _LONG_MAX_SEC and not c.dubbing_joined
        ):
            transcript = c.transcript.rstrip("\"'”’」』）)] ")
            if transcript.endswith((".", "!", "?", "。", "！", "？", "؟", "।")) and not transcript.endswith("..."):
                return (False, False, False, False, 0.0, abs(c.duration - _LONG_TARGET_SEC))
        return (True, is_silent, out_of_duration, is_outlier, quiet_penalty, abs(c.duration - _TARGET_SEC))

    return min(candidates, key=_rank)


def source_voice_references(
    items: list[dict], vocals_dir: Path, *,
    per_speaker: bool, require_transcript: bool = False, prefer_long_reference: bool = False,
) -> dict[int, tuple[Path, str]]:
    groups: dict[str, list[int]] = {}
    candidates: dict[str, list[_VoiceCandidate]] = {}
    for index, row in enumerate(items, 1):
        speaker = str(row.get("speaker") or "")
        # 不确定说话人的片段不和其他人合用音色。
        key = (speaker if speaker.startswith("spk-") else f"unknown-{index}") if per_speaker else "all"
        groups.setdefault(key, []).append(index)
        transcript = str(row.get("src") or "").strip()
        if require_transcript and not transcript:
            continue
        candidate = _probe_candidate(
            vocals_dir / f"{index:04d}.wav", transcript, dubbing_joined=bool(row.get("dubbing_joined")),
        )
        if candidate is None:
            continue
        candidates.setdefault(key, []).append(candidate)

    references = {
        key: _select_best_candidate(pool, prefer_long_reference=prefer_long_reference)
        for key, pool in candidates.items()
    }
    return {index: (references[key].reference, references[key].transcript)
            for key, indexes in groups.items() if key in references for index in indexes}
