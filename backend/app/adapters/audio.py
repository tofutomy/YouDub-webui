from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import numpy as np
import soundfile as sf
from pydub import AudioSegment

from ..config import ffmpeg_binary
from .ffmpeg import (
    DEFAULT_DUBBING_ENHANCE_MODE,
    MAX_TAIL_FREEZE_MS,
    build_reference_vocal_filter,
    normalize_dubbing_enhance_mode,
    probe_video_duration,
)

MAX_LAG_MS = 1000
RECOVERY_LEAD_MS = 300
RECOVERY_TEMPO = 2.2
PREFERRED_TEMPO = 1.55
PLANNING_TEMPO = 2.8
MAX_TEMPO = 3.0
TAIL_GUARD_MS = 100
TEMPO_PAD_MS = 45
TEMPO_MARGIN_MS = 20
# 紧邻句自然衔接参数：仅作用于原音频无明显停顿的相邻句对，避免机械断句产生突兀空拍。
CONTIGUOUS_SOURCE_GAP_MS = 200
CONTIGUOUS_VOCAL_PAUSE_MS = 250
# 前句停在明显未完结的半句处时，适当放宽人声连贯停顿阈值，避免 250~420ms 气口被误判为完整句界。
CONTIGUOUS_MID_SENTENCE_VOCAL_PAUSE_MS = 420
CONTIGUOUS_LEAD_MS = 600
BRIDGE_GAP_MS = 30
MIN_STRETCH_TEMPO = 0.88
# 只在句中仍有多余空白时，允许后句略慢，从尾部锚点向前补齐。
MIN_FOLLOWING_STRETCH_TEMPO = 0.84
FOLLOWING_STRETCH_LEAD_MS = 850
MIN_STRETCH_GAIN_MS = 40
EXCESS_DUBBING_PAUSE_MS = 1000
ALIGNMENT_VERSION = 9
# 同说话人软响度收敛参数：保留大部分戏剧动态，仅柔化极端句间音量断崖。
SOFT_LEVEL_MIN_CLIPS = 3
SOFT_LEVEL_DEADBAND_DB = 1.0
SOFT_LEVEL_PULL_RATIO = 0.55
SOFT_LEVEL_MAX_BOOST_DB = 4.0
SOFT_LEVEL_MAX_CUT_DB = 3.0
SOFT_LEVEL_PEAK_CEILING = 0.944  # 约 -0.5 dBFS，确保补增益绝不引入削波失真


def split_audio_by_translation(
    vocals_file: Path,
    translation_file: Path,
    session: Path,
    *,
    enhance_dubbing_audio: bool | str | int | None = DEFAULT_DUBBING_ENHANCE_MODE,
    speaker_timeline=None,
) -> Path:
    """按译文时间戳切分参考人声片段；按需先做克隆前去炸麦与柔化预处理（不改动原人声轨）。"""
    from .dubbing_translation import dubbing_segment_dir

    output_dir = dubbing_segment_dir(session, translation_file, "vocals")
    output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(translation_file.read_text(encoding="utf-8"))
    items = data["translation"]
    enhance_mode = normalize_dubbing_enhance_mode(enhance_dubbing_audio)
    state_file = output_dir / ".split_audio_state.json"
    desired_state = {"enhance_dubbing_audio": enhance_mode}
    if speaker_timeline is not None:
        desired_state["speaker_turns"] = [
            [turn.start, turn.end, turn.speaker, turn.candidate] for turn in speaker_timeline.turns
        ]

    cached_state = None
    if state_file.is_file():
        try:
            raw_state = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(raw_state, dict) and "enhance_dubbing_audio" in raw_state:
                cached_state = {**raw_state, "enhance_dubbing_audio": normalize_dubbing_enhance_mode(
                    raw_state["enhance_dubbing_audio"]
                )}
        except ValueError:
            cached_state = None

    same_mode = cached_state == desired_state
    # 同档位且所有参考片段都已存在时直接复用缓存，避免重复运行 FFmpeg 预处理。
    if same_mode and all((output_dir / f"{index:04d}.wav").exists() for index in range(1, len(items) + 1)):
        return output_dir

    ref_filter, _ = build_reference_vocal_filter(
        vocals_file, enhance_dubbing_audio=enhance_mode
    )
    if ref_filter:
        with TemporaryDirectory(prefix="youdub-preclone-") as tmp_dir:
            polished_vocals = Path(tmp_dir) / "vocals_polished.wav"
            result = subprocess.run(
                [
                    ffmpeg_binary(),
                    "-y",
                    "-i",
                    str(vocals_file),
                    "-af",
                    ref_filter,
                    str(polished_vocals),
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg pre-clone vocal polish failed: {result.stderr[-500:]}"
                )
            audio = AudioSegment.from_file(polished_vocals)
    else:
        audio = AudioSegment.from_file(vocals_file)

    for index, item in enumerate(items, start=1):
        output_file = output_dir / f"{index:04d}.wav"
        if same_mode and output_file.exists():
            continue
        start = max(0, int(item["start_time"]) - 80)
        end = min(len(audio), int(item["end_time"]) + 160)
        if speaker_timeline is not None and (speaker := item.get("speaker")):
            if isinstance(speaker, str) and speaker.startswith("unknown-"):
                # 归属未确认时只保留本句参考，不借到相邻说话人的人声。
                start = max(0, int(item["start_time"]))
                end = min(len(audio), int(item["end_time"]))
            else:
                bounds = speaker_timeline.reference_bounds(speaker, start, end)
                if bounds is not None:
                    start, end = bounds
        audio[start:end].export(output_file, format="wav")

    state_file.write_text(json.dumps(desired_state, ensure_ascii=False), encoding="utf-8")
    return output_dir


def _speech_span(file: Path) -> tuple[int, int, int]:
    samples, sample_rate = sf.read(file, dtype="float32", always_2d=True)
    level = np.abs(samples).max(axis=1)
    # 仅收掉片段首尾接近无声的部分，保留辅音和收尾余量。
    voiced = np.flatnonzero(level >= max(0.001, float(level.max(initial=0)) * 0.003))
    if not len(voiced):
        return 0, len(samples), sample_rate
    guard = round(sample_rate * 0.045)
    start = max(0, int(voiced[0]) - guard)
    end = min(len(samples), int(voiced[-1]) + 1 + guard)
    return start, end - start, sample_rate


class _AlignmentError(RuntimeError):
    pass


def _sync_error(index: int, segment: dict) -> _AlignmentError:
    start = segment["start_time"] / 1000
    return _AlignmentError(
        f"第 {index + 1} 句（原片 {int(start // 60):02d}:{start % 60:06.3f}）"
        "配音在允许的延迟和语速内放不下。请缩短该处译文或重新生成该处配音。"
    )


def _clip_budget(frames: int, sample_rate: int, tempo: float) -> int:
    pad = round(TEMPO_PAD_MS * sample_rate / 1000)
    margin = round(TEMPO_MARGIN_MS * sample_rate / 1000)
    return min(frames, math.ceil((frames + pad) / tempo) + margin)


def _alignment_windows(
    translation: list[dict], lengths: list[int], sample_rate: int, video_end: int,
    lead_ms: int, tempo: float, *, tail_freeze_ms: int = 0, allow_skips: bool = False,
) -> list[tuple[int, int, int]]:
    lag = round(MAX_LAG_MS * sample_rate / 1000)
    lead = round(lead_ms * sample_rate / 1000)
    windows = [(0, 0, 0)] * len(translation)
    next_start = video_end + round(tail_freeze_ms * sample_rate / 1000)
    # 从片尾倒推，为后续句子留出完整语音的空间。允许的提前量只在排不开时使用。
    for index in reversed(range(len(translation))):
        item = translation[index]
        start = max(0, math.floor(item["start_time"] * sample_rate / 1000))
        source_end = math.floor(item["end_time"] * sample_rate / 1000)
        # 定格只给尾句增加空间，其余句仍要在各自的同步窗口里结束。
        end = next_start if tail_freeze_ms and index == len(translation) - 1 else min(next_start, source_end + lag)
        latest_start = min(start + lag, end - _clip_budget(lengths[index], sample_rate, tempo))
        earliest = max(0, start - lead)
        if latest_start < earliest:
            if not allow_skips:
                raise _sync_error(index, item)
            # 不为放不下的句子挤占其他句子；实际混音时仍在剩余窗口尝试极限语速。
            windows[index] = start, earliest, end
            continue
        windows[index] = start, latest_start, end
        next_start = latest_start
    return windows


def _plan_alignment(
    translation: list[dict], lengths: list[int], sample_rate: int, video_end: int,
) -> list[tuple[int, int, int]]:
    attempts = (
        (0, PLANNING_TEMPO, 0),
        (RECOVERY_LEAD_MS, RECOVERY_TEMPO, 0),
        (RECOVERY_LEAD_MS, PLANNING_TEMPO, 0),
        (RECOVERY_LEAD_MS, RECOVERY_TEMPO, MAX_TAIL_FREEZE_MS),
        (RECOVERY_LEAD_MS, PLANNING_TEMPO, MAX_TAIL_FREEZE_MS),
    )
    for lead, tempo, freeze in attempts:
        try:
            return _alignment_windows(translation, lengths, sample_rate, video_end, lead, tempo, tail_freeze_ms=freeze)
        except _AlignmentError:
            continue
    return _alignment_windows(translation, lengths, sample_rate, video_end, RECOVERY_LEAD_MS, MAX_TEMPO,
                              tail_freeze_ms=MAX_TAIL_FREEZE_MS, allow_skips=True)


def _fit_clip(
    clip: np.ndarray, source_rate: int, sample_rate: int, frames: int,
) -> tuple[np.ndarray, float] | None:
    natural = math.ceil(len(clip) * sample_rate / source_rate)
    if natural <= frames and source_rate == sample_rate:
        return clip, 1.0

    pad = round(TEMPO_PAD_MS * source_rate / 1000) if natural > frames else 0
    data = np.pad(clip, (0, pad)).astype("<f4", copy=False).tobytes()
    safety = round(0.01 * sample_rate)
    tempo = min(MAX_TEMPO, max(1.0, (len(clip) + pad) * sample_rate / source_rate / max(1, frames - safety)))
    for attempt in range(4):
        if attempt == 3:
            tempo = MAX_TEMPO
        factors = (math.sqrt(tempo),) * 2 if tempo > 2 else (tempo,)
        filters = ",".join(f"atempo={factor:.8f}" for factor in factors)
        result = subprocess.run(
            [ffmpeg_binary(), "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(source_rate), "-ac", "1",
             "-i", "pipe:0", "-af", filters, "-ar", str(sample_rate), "-f", "f32le", "pipe:1"],
            input=data, capture_output=True, check=True,
        )
        audio = np.frombuffer(result.stdout, dtype="<f4")
        if 0 < len(audio) <= frames:
            return audio, tempo
        if tempo >= MAX_TEMPO:
            return None
        tempo = min(MAX_TEMPO, tempo * max(1.025, len(audio) / max(1, frames - safety)))
    return None


def _vocal_boundary_pause_ms(vocals: sf.SoundFile, prev_item: dict, next_item: dict) -> int | None:
    """测量原片人声在相邻两句边界处的连续静音时长（毫秒）；无法判定时返回 None。"""
    sr = vocals.samplerate
    if sr <= 0 or vocals.frames <= 0:
        return None

    prev_start = max(0, int(prev_item["start_time"]))
    prev_end = max(prev_start, int(prev_item["end_time"]))
    next_start = max(prev_end, int(next_item["start_time"]))
    next_end = max(next_start, int(next_item["end_time"]))
    mid_ms = (prev_end + next_start) // 2

    # 在边界前后各取 700ms，用于估算局部正常说话响度并覆盖 asr_fixed 边界扩充区间。
    win_start_ms = max(0, mid_ms - 700)
    win_end_ms = min(math.ceil(vocals.frames * 1000 / sr), mid_ms + 700)
    start_frame = max(0, min(vocals.frames, round(win_start_ms * sr / 1000)))
    end_frame = max(start_frame, min(vocals.frames, round(win_end_ms * sr / 1000)))
    if end_frame - start_frame < max(1, round(sr * 0.04)):
        return None

    vocals.seek(start_frame)
    segment = vocals.read(end_frame - start_frame, dtype="float32", always_2d=True)
    if not len(segment):
        return None
    mono = segment.mean(axis=1)

    step = max(1, round(sr * 0.01))
    count = len(mono) // step
    if count < 4:
        return None
    blocks = mono[:count * step].reshape(count, step)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    ref_rms = float(np.percentile(rms, 80))
    if ref_rms < 0.003:
        # 整段几乎无有效人声信号，回退到时间戳判定。
        return None

    threshold = max(0.003, ref_rms * 0.10)
    silent = rms < threshold

    # 仅统计与边界核心区重叠的最长静音段，并向句内收进 20ms 避免串入前句之前或后句之后的停顿。
    zone_start_ms = min(prev_end, max(prev_start + 20, prev_end - 150))
    zone_end_ms = max(next_start, min(next_end - 20, next_start + 150))
    zone_lo = max(0, min(count - 1, round((zone_start_ms - win_start_ms) / 10)))
    zone_hi = max(zone_lo, min(count - 1, round((zone_end_ms - win_start_ms) / 10)))

    longest = 0
    idx = 0
    while idx < count:
        if not silent[idx]:
            idx += 1
            continue
        run_start = idx
        while idx < count and silent[idx]:
            idx += 1
        run_end = idx - 1
        if run_end >= zone_lo and run_start <= zone_hi:
            longest = max(longest, (run_end - run_start + 1) * 10)
    return longest


def _is_mid_sentence_break(item: dict) -> bool:
    """判断当前句在语义上是否明显未完结（句中切分），用于保护半句衔接不被人为拆出停顿。"""
    dst = (item.get("dst") or "").strip().rstrip("\"'”’)]}》」』】")
    if dst.endswith(("，", ",", "、", "；", ";", "：", ":", "……", "...", "——", "--")):
        return True
    src = (item.get("src") or "").strip().rstrip("\"'”’)]}")
    # 同时存在原文与译文且译文没有句末标点时（即便原文末尾被 ASR 强行加了伪句号，
    # 例如 "in just." -> "所以它不能"），也视为明显未完结的半句切分。
    if src and dst and dst[-1] not in ".!?。！？":
        return True
    return False


def _detect_contiguous_boundaries(
    translation: list[dict], vocals_file: Path | None,
) -> list[bool]:
    """判定每条译文与其下一句在原音频中是否连续无停顿。"""
    count = len(translation)
    if count <= 1:
        return [False] * count

    flags = [False] * count
    candidates = [
        index for index in range(count - 1)
        if translation[index + 1]["start_time"] - translation[index]["end_time"] <= CONTIGUOUS_SOURCE_GAP_MS
    ]
    if not candidates:
        return flags

    if vocals_file is None or not vocals_file.is_file():
        for index in candidates:
            flags[index] = True
        return flags

    try:
        with sf.SoundFile(vocals_file, "r") as vocals:
            for index in candidates:
                pause_ms = _vocal_boundary_pause_ms(vocals, translation[index], translation[index + 1])
                limit_ms = (
                    CONTIGUOUS_MID_SENTENCE_VOCAL_PAUSE_MS
                    if _is_mid_sentence_break(translation[index])
                    else CONTIGUOUS_VOCAL_PAUSE_MS
                )
                flags[index] = True if pause_ms is None else pause_ms <= limit_ms
    except (RuntimeError, OSError, ValueError):
        # 原片人声文件异常时降级为按时间戳间隔判定，不影响主流程。
        for index in candidates:
            flags[index] = True
    return flags


def _stretch_clip(
    clip: np.ndarray, source_rate: int, sample_rate: int, target_frames: int, max_frames: int,
    *, min_tempo: float = MIN_STRETCH_TEMPO,
) -> tuple[np.ndarray, float] | None:
    """轻度放慢语音以缩减紧邻句之间的突兀静音；增益过小或超出硬边界时返回 None。"""
    natural = math.ceil(len(clip) * sample_rate / source_rate)
    capped_target = min(target_frames, max_frames)
    if capped_target <= natural:
        return None

    tempo = max(min_tempo, natural / capped_target)
    if tempo >= 1.0:
        return None
    expected_frames = math.ceil(natural / tempo)
    min_gain = round(MIN_STRETCH_GAIN_MS * sample_rate / 1000)
    if expected_frames - natural < min_gain:
        return None

    data = clip.astype("<f4", copy=False).tobytes()
    safety = round(0.01 * sample_rate)
    for _ in range(2):
        result = subprocess.run(
            [ffmpeg_binary(), "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(source_rate), "-ac", "1",
             "-i", "pipe:0", "-af", f"atempo={tempo:.8f}", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"],
            input=data, capture_output=True, check=True,
        )
        audio = np.frombuffer(result.stdout, dtype="<f4")
        if natural < len(audio) <= max_frames:
            return audio, tempo
        if len(audio) <= natural:
            return None
        # WSOLA 实际产出略超硬上限时回调一点速度再试一次。
        adjusted = min(1.0, tempo * (len(audio) / max(1, max_frames - safety)))
        if adjusted >= 0.99 or adjusted <= tempo:
            return None
        tempo = adjusted
    return None


def _source_pause_ms(vocals: sf.SoundFile, left: dict, right: dict) -> int | None:
    measured = _vocal_boundary_pause_ms(vocals, left, right)
    if measured is None:
        return None
    # 时间戳之间的间隔也保留，避免把长于测量窗的原片停顿压掉。
    return max(measured, right["start_time"] - left["end_time"])


def _stretch_following_clip(
    output: sf.SoundFile, item: dict, placement: tuple[int, int], earliest_start: int,
) -> int:
    """保持结束点固定，返回后句向前延长的帧数。"""
    start, end = placement
    if earliest_start >= start:
        return 0
    rate = output.samplerate
    tempo = item["tempo"]
    minimum = min(1.0, max(MIN_FOLLOWING_STRETCH_TEMPO, MIN_FOLLOWING_STRETCH_TEMPO / tempo))
    output.seek(start)
    clip = output.read(end - start, dtype="float32")
    available = end - earliest_start
    stretched = _stretch_clip(clip, rate, rate, available, available, min_tempo=minimum)
    if stretched is None:
        return 0
    voice, factor = stretched
    new_start = end - len(voice)
    output.seek(new_start)
    output.write(voice)
    item["tempo"] = round(tempo * factor, 8)
    item["actual_start_time"] = round(new_start * 1000 / rate)
    return start - new_start


def _reduce_excess_pauses(
    audio_file: Path, vocals_file: Path, translation: list[dict],
    placements: list[tuple[int, int] | None], windows: list[tuple[int, int, int]],
) -> list[dict]:
    """先在后句起点内调整前句，再用后句自身时长补明显的句中空白。"""
    try:
        vocals = sf.SoundFile(vocals_file, "r")
    except (OSError, RuntimeError):
        return []

    adjustments = {}
    with vocals, sf.SoundFile(audio_file, "r+") as output:
        rate = output.samplerate
        lag = round(MAX_LAG_MS * rate / 1000)
        minimum_excess = round(EXCESS_DUBBING_PAUSE_MS * rate / 1000)
        # 使用原排程作为每个后句的独立锚点，相邻两处调整也不会传递时间偏差。
        original = list(placements)
        for index, (current, following) in enumerate(zip(original, original[1:])):
            if current is None or following is None:
                continue
            start, end = current
            next_start = following[0]
            gap = next_start - end
            if gap < minimum_excess:
                continue
            item, next_item = translation[index:index + 2]
            source_pause = _source_pause_ms(vocals, item, next_item)
            if source_pause is None or gap - round(source_pause * rate / 1000) < minimum_excess:
                continue
            source_start, _, deadline = windows[index]
            available = min(deadline, next_start - round(source_pause * rate / 1000)) - start
            if available <= end - start:
                continue
            output.seek(start)
            clip = output.read(end - start, dtype="float32")
            tempo = item["tempo"]
            # 句子已经放慢过时，累计语速仍要留在同一个下限之上。
            min_tempo = min(1.0, max(MIN_STRETCH_TEMPO, MIN_STRETCH_TEMPO / tempo))
            stretched = _stretch_clip(clip, rate, rate, available, available, min_tempo=min_tempo)
            if stretched is not None:
                clip, factor = stretched
                tempo *= factor

            previous = placements[index - 1] if index else None
            earlier_pause = (
                _source_pause_ms(vocals, translation[index - 1], item)
                if previous is not None else None
            )
            if (
                previous is not None
                and _is_mid_sentence_break(translation[index - 1])
                and (earlier_pause is None or earlier_pause <= CONTIGUOUS_MID_SENTENCE_VOCAL_PAUSE_MS)
            ):
                # 前一句尚未完结且原音频连贯时，禁止把当前句往后推，避免把后面的空白撕到半句中间。
                delay = 0
            else:
                earlier_excess = max(0, start - source_start)
                if previous is not None:
                    earlier_excess = max(0, start - previous[1] - round((earlier_pause or 0) * rate / 1000))
                # 给当前句稍晚开口的空间，但避免把后面的空白整个搬到前面。
                balanced_delay = (available - len(clip) - earlier_excess) // 2
                delay = max(0, min(lag, source_start + lag - start, balanced_delay))
            new_start = start + delay
            new_end = new_start + len(clip)
            if new_end == end:
                continue

            output.seek(start)
            if delay:
                output.write(np.zeros(delay, dtype=np.float32))
            output.write(clip)
            placements[index] = new_start, new_end
            item["tempo"] = round(tempo, 8)
            item["actual_start_time"] = round(new_start * 1000 / rate)
            item["actual_end_time"] = round(new_end * 1000 / rate)
            adjustments[index] = {
                "sentence": index + 1,
                "source_pause_ms": source_pause,
                "gap_before_ms": round(gap * 1000 / rate),
                "delay_ms": round(delay * 1000 / rate),
                "added_voice_ms": round((len(clip) - (end - start)) * 1000 / rate),
            }

        lead = round(FOLLOWING_STRETCH_LEAD_MS * rate / 1000)
        bridge = round(BRIDGE_GAP_MS * rate / 1000)
        for index, (current, following) in enumerate(zip(placements, placements[1:])):
            if current is None or following is None:
                continue
            gap = following[0] - current[1]
            item, next_item = translation[index:index + 2]
            if gap < minimum_excess or not _is_mid_sentence_break(item) or item.get("speaker") != next_item.get("speaker"):
                continue
            source_pause = _source_pause_ms(vocals, item, next_item)
            if source_pause is None or source_pause > CONTIGUOUS_MID_SENTENCE_VOCAL_PAUSE_MS:
                continue
            preserved_pause = max(bridge, round(source_pause * rate / 1000))
            if gap - preserved_pause < minimum_excess:
                continue
            earliest = max(current[1] + preserved_pause, windows[index + 1][0] - lead)
            added = _stretch_following_clip(output, next_item, following, earliest)
            if added:
                placements[index + 1] = following[0] - added, following[1]
                adjustment = adjustments.setdefault(index, {
                    "sentence": index + 1,
                    "source_pause_ms": source_pause,
                    "gap_before_ms": round(gap * 1000 / rate),
                    "delay_ms": 0,
                    "added_voice_ms": 0,
                })
                adjustment["following_added_voice_ms"] = round(added * 1000 / rate)

        for index, adjustment in adjustments.items():
            adjustment["gap_after_ms"] = (
                translation[index + 1]["actual_start_time"] - translation[index]["actual_end_time"]
            )
    return [adjustments[index] for index in sorted(adjustments)]


def _compute_speaker_soft_gains(
    translation: list[dict],
    tts_files: list[Path],
    spans: list[tuple[int, int, int]],
) -> list[float]:
    """按说话人计算每句的软响度收敛线性增益，避免极端句间音量跳变同时保留戏剧动态。"""
    n = len(translation)
    gains = [1.0] * n
    if n < SOFT_LEVEL_MIN_CLIPS:
        return gains

    has_diarization = any(str(row.get("speaker") or "").startswith("spk-") for row in translation)
    clip_rms_db: list[float | None] = [None] * n
    clip_peak: list[float] = [0.0] * n
    groups: dict[str, list[int]] = {}

    for idx, (row, path, (offset, size, _)) in enumerate(zip(translation, tts_files, spans, strict=True)):
        if size <= 0 or not path.is_file():
            continue
        speaker = str(row.get("speaker") or "").strip()
        if has_diarization:
            if not speaker.startswith("spk-"):
                continue
            key = speaker
        else:
            key = "all"
        try:
            data, _ = sf.read(path, start=offset, frames=size, dtype="float32", always_2d=True)
        except (RuntimeError, OSError):
            continue
        mono = data.mean(axis=1)
        peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
        rms = float(np.sqrt(np.mean(mono * mono))) if len(mono) else 0.0
        # 跳过纯静音占位或过弱片段，避免把空句拉噪
        if rms < 0.0056 or peak <= 0.0:  # 约 -45 dBFS
            continue
        clip_rms_db[idx] = 20.0 * math.log10(rms)
        clip_peak[idx] = peak
        groups.setdefault(key, []).append(idx)

    for indices in groups.values():
        if len(indices) < SOFT_LEVEL_MIN_CLIPS:
            continue
        vals = sorted(clip_rms_db[i] for i in indices if clip_rms_db[i] is not None)
        if len(vals) < SOFT_LEVEL_MIN_CLIPS:
            continue
        mid = len(vals) // 2
        median_db = vals[mid] if len(vals) % 2 == 1 else (vals[mid - 1] + vals[mid]) / 2.0

        for i in indices:
            rms_db = clip_rms_db[i]
            if rms_db is None:
                continue
            diff_db = median_db - rms_db  # 正值表示偏轻需要微提，负值表示偏响需要微压
            if abs(diff_db) <= SOFT_LEVEL_DEADBAND_DB:
                continue
            excess = diff_db - math.copysign(SOFT_LEVEL_DEADBAND_DB, diff_db)
            adj_db = excess * SOFT_LEVEL_PULL_RATIO
            adj_db = max(-SOFT_LEVEL_MAX_CUT_DB, min(SOFT_LEVEL_MAX_BOOST_DB, adj_db))
            linear = 10.0 ** (adj_db / 20.0)
            if linear > 1.0 and clip_peak[i] * linear > SOFT_LEVEL_PEAK_CEILING:
                linear = max(1.0, SOFT_LEVEL_PEAK_CEILING / clip_peak[i])
            gains[i] = linear

    return gains


def merge_tts_audio(
    translation_file: Path, tts_dir: Path, session: Path, *, video_file: Path | None = None,
    vocals_file: Path | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> tuple[Path, Path]:
    dubbing_file = session / "tmp" / "audio_dubbing.wav"
    timings_file = session / "metadata" / "timings.json"
    source_video = video_file if video_file is not None else session / "media" / "video_source.mp4"
    source_vocals = vocals_file if vocals_file is not None else session / "media" / "audio_vocals.wav"
    dubbing_file.parent.mkdir(parents=True, exist_ok=True)
    timings_file.parent.mkdir(parents=True, exist_ok=True)

    translation = json.loads(translation_file.read_text(encoding="utf-8"))["translation"]
    if not translation:
        raise RuntimeError("未找到需要合成的配音片段。")
    tts_files = [tts_dir / f"{i:04d}.wav" for i in range(1, len(translation) + 1)]
    inputs = (translation_file, source_video, *tts_files)
    if source_vocals.is_file():
        inputs += (source_vocals,)
    newest_input = max(path.stat().st_mtime_ns for path in inputs)
    if dubbing_file.exists() and timings_file.exists() and min(
        dubbing_file.stat().st_mtime_ns, timings_file.stat().st_mtime_ns,
    ) >= newest_input:
        try:
            previous = json.loads(timings_file.read_text(encoding="utf-8"))
        except ValueError:
            previous = {}
        if previous.get("alignment_version") == ALIGNMENT_VERSION:
            return dubbing_file, timings_file

    spans = [_speech_span(path) for path in tts_files]
    soft_gains = _compute_speaker_soft_gains(translation, tts_files, spans)
    sample_rate = spans[0][2]
    lengths = [math.ceil(size * sample_rate / rate) for _, size, rate in spans]
    duration = probe_video_duration(source_video)
    video_frames = math.floor(duration * sample_rate)
    guard = min(round(TAIL_GUARD_MS * sample_rate / 1000), video_frames // 10)
    windows = _plan_alignment(translation, lengths, sample_rate, video_frames - guard)
    contiguous_next = _detect_contiguous_boundaries(translation, source_vocals)
    bridge_gap = round(BRIDGE_GAP_MS * sample_rate / 1000)
    contiguous_lead = round(CONTIGUOUS_LEAD_MS * sample_rate / 1000)
    anomalies = []
    placements: list[tuple[int, int] | None] = [None] * len(translation)

    with TemporaryDirectory(prefix="dubbing-", dir=dubbing_file.parent) as staging:
        scratch_dub = Path(staging) / dubbing_file.name
        scratch_timing = Path(staging) / timings_file.name
        with sf.SoundFile(scratch_dub, "w", sample_rate, 1) as output:
            cursor = 0
            prev_placed = False
            for index, (item, file, span, raw_frames, window) in enumerate(
                zip(translation, tts_files, spans, lengths, windows, strict=True)
            ):
                source_start, latest_start, latest_end = window
                start = max(cursor, min(source_start, latest_start))
                if prev_placed and contiguous_next[index - 1] and start > cursor + bridge_gap:
                    # 前一句已完整收尾、当前句本身停在半句且自身时长充裕时，不提前抢跑以免拉宽后面的半句空隙。
                    preserve_following_mid_sentence = (
                        contiguous_next[index]
                        and _is_mid_sentence_break(item)
                        and not _is_mid_sentence_break(translation[index - 1])
                        and raw_frames < math.floor(item["end_time"] * sample_rate / 1000) - source_start
                    )
                    if not preserve_following_mid_sentence:
                        # 上一句与本句在原音频连续无停顿：允许本句适度前移吸合剩余空拍。
                        earliest_join = max(cursor + bridge_gap, source_start - contiguous_lead)
                        start = min(start, earliest_join)
                joined = (
                    item.get("dubbing_joined") and index + 1 < len(windows)
                    and item.get("speaker") == translation[index + 1].get("speaker")
                    and 0 <= translation[index + 1]["start_time"] - item["end_time"] <= CONTIGUOUS_SOURCE_GAP_MS
                )
                if joined and prev_placed:
                    # 合并译文比原片口语短时，将富余时间分到整句两侧，避免全留在末尾。
                    next_start = min(latest_end, windows[index + 1][0])
                    slow_frames = math.ceil(raw_frames / MIN_STRETCH_TEMPO)
                    center = (cursor + next_start - slow_frames) // 2
                    start = max(start, min(latest_start, center))
                source_end = math.floor(item["end_time"] * sample_rate / 1000)
                # 前一句占用的时间优先用正常语速范围内的余量补回来；前移吸合后允许使用完整窗口。
                source_span = max(0, source_end - start)
                preferred = min(raw_frames, max(source_span, _clip_budget(raw_frames, sample_rate, PREFERRED_TEMPO)))
                budget = min(preferred, latest_end - start)
                fitted = None
                if budget > 0 and start <= source_start + round(MAX_LAG_MS * sample_rate / 1000):
                    offset, size, source_rate = span
                    clip, _ = sf.read(file, start=offset, frames=size, dtype="float32", always_2d=True)
                    mono = clip.mean(axis=1)
                    if (contiguous_next[index] or joined) and raw_frames <= budget:
                        # 拉长仍受语速下限约束，原片有停顿的合并句留出换气时间。
                        next_source_start = windows[index + 1][0]
                        pause = bridge_gap if contiguous_next[index] else round(CONTIGUOUS_VOCAL_PAUSE_MS * sample_rate / 1000)
                        stretch_ceiling = min(latest_end, next_source_start) - start
                        stretch_target = min(latest_end, max(start, next_source_start - pause)) - start
                        if stretch_target > raw_frames and stretch_ceiling > raw_frames:
                            fitted = _stretch_clip(mono, source_rate, sample_rate, stretch_target, stretch_ceiling)
                    if fitted is None:
                        fitted = _fit_clip(mono, source_rate, sample_rate, budget)
                    if fitted is None and budget < latest_end - start:
                        # 变速滤镜的实际长度会波动。优先使用窗口余量，保留后续句的预留。
                        fitted = _fit_clip(mono, source_rate, sample_rate, latest_end - start)
                position = {"sentence": index + 1, "start_time": item["start_time"], "end_time": item["end_time"]}
                if fitted is None:
                    anomalies.append({**position, "action": "skipped"})
                    item["dubbing_skipped"] = True
                    prev_placed = False
                    if progress_callback:
                        progress_callback(round(100 * (index + 1) / len(translation)), f"第 {index + 1} 句无法对齐，已跳过")
                    continue
                audio, tempo = fitted
                gain = soft_gains[index]
                if gain != 1.0:
                    audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32, copy=False)
                item["tempo"] = round(tempo, 8)
                if tempo > PLANNING_TEMPO:
                    anomalies.append({**position, "action": "extreme_tempo", "tempo": item["tempo"]})
                gap = start - cursor
                silence = np.zeros(min(gap, sample_rate * 5), dtype=np.float32)
                while gap:
                    output.write(silence[:gap])
                    gap -= min(gap, len(silence))
                output.write(audio)
                cursor = start + len(audio)
                placements[index] = start, cursor
                prev_placed = True
                item["actual_start_time"] = round(start * 1000 / sample_rate)
                item["actual_end_time"] = round(cursor * 1000 / sample_rate)
                if progress_callback:
                    progress_callback(round(100 * (index + 1) / len(translation)),
                                      f"已对齐 {index + 1}/{len(translation)} 句配音")
            if cursor == 0:
                # 全部跳过时仍提供有效的静音输入，后续合成保留原片背景音。
                output.write(np.zeros(1, dtype=np.float32))

        adjustments = _reduce_excess_pauses(scratch_dub, source_vocals, translation, placements, windows)
        extension = max(0, math.ceil((cursor + guard - video_frames) * 1000 / sample_rate))
        # 需要定格时至少补一秒，为视频帧取整和尾句收音留余量。
        tail_freeze_ms = max(1000, extension) if extension else 0
        scratch_timing.write_text(
            json.dumps({"alignment_version": ALIGNMENT_VERSION, "translation": translation,
                        "tail_freeze_ms": tail_freeze_ms, "anomalies": anomalies,
                        "pause_adjustments": adjustments}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # 时间轴作为最后提交的产物，重跑时不会复用只写了一半的音轨。
        timings_file.unlink(missing_ok=True)
        scratch_dub.replace(dubbing_file)
        scratch_timing.replace(timings_file)
    return dubbing_file, timings_file
