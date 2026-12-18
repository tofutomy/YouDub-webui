from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from ..config import ffmpeg_binary, ffprobe_binary
from .video_encoding import DEFAULT_VIDEO_ENCODER, VideoEncoder, video_encoding

SUBTITLE_PUNCTUATION = {"，", ",", "；", ";", "：", ":", "。", "?", "？", "!", "！", "、"}
SUBTITLE_PROTECTED_PAIRS = {"《": "》", "（": "）", "【": "】", "「": "」", "『": "』"}
SUBTITLE_CLOSING_QUOTES = {'"', "'", "」", "』", "》", "）", "】", "\u201d", "\u2019", "]"}
SUBTITLE_MIN_FRAGMENT_LEN = 5
SUBTITLE_MIN_DURATION_MS = 200
SUBTITLE_DURATION_FLOOR_MS = 600


SUBTITLE_FONTS = {
    "zh": "Noto Sans CJK SC",
    "en": "Arial",
}

SUBTITLE_FONT_SIZES = {
    "zh": {"portrait": 12, "landscape": 24},
    "en": {"portrait": 9, "landscape": 18},
}


def _subtitle_style(font: str, size: int, margin_v: int) -> str:
    return (
        f"FontName={font},"
        f"FontSize={size},"
        "PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,"
        "BorderStyle=1,"
        "Outline=2,"
        "Alignment=2,"
        f"MarginV={margin_v}"
    )


def _srt_time(ms: int) -> str:
    hours = ms // 3_600_000
    ms -= hours * 3_600_000
    minutes = ms // 60_000
    ms -= minutes * 60_000
    seconds = ms // 1000
    millis = ms - seconds * 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _split_protected(text: str) -> list[str]:
    segments: list[str] = []
    buf: list[str] = []
    inside = None
    for ch in text:
        if inside is None and ch in SUBTITLE_PROTECTED_PAIRS:
            inside = SUBTITLE_PROTECTED_PAIRS[ch]
            buf.append(ch)
            continue
        if inside is not None and ch == inside:
            inside = None
            buf.append(ch)
            continue
        if inside is None and ch in SUBTITLE_PUNCTUATION:
            chunk = "".join(buf).strip()
            if chunk:
                segments.append(chunk)
            buf.clear()
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _attach_closing_quotes(segments: list[str]) -> list[str]:
    fixed: list[str] = []
    for seg in segments:
        if seg and seg[0] in SUBTITLE_CLOSING_QUOTES and fixed:
            fixed[-1] = f"{fixed[-1]}{seg}".strip()
            continue
        fixed.append(seg.strip())
    return fixed


def _merge_short_fragments(segments: list[str]) -> list[str]:
    merged: list[str] = []
    i = 0
    while i < len(segments):
        cur = segments[i]
        if len(cur.strip()) < SUBTITLE_MIN_FRAGMENT_LEN and i + 1 < len(segments):
            segments[i + 1] = f"{cur}{segments[i + 1]}".strip()
            i += 1
            continue
        merged.append(cur)
        i += 1
    return merged


def _strip_trailing_punct(segments: list[str]) -> list[str]:
    cleaned: list[str] = []
    for item in segments:
        text = item.strip()
        if not text:
            continue
        if text.endswith(("，", ",", "。")):
            text = text[:-1]
        cleaned.append(re.sub(r"\s+", " ", text).strip())
    return cleaned


def split_subtitle_text(text: str) -> list[str]:
    original = (text or "").strip()
    if not original:
        return []
    segments = _split_protected(original)
    if not segments:
        return [original]
    segments = _attach_closing_quotes(segments)
    segments = _merge_short_fragments(segments)
    cleaned = _strip_trailing_punct(segments)
    return cleaned or [original]


def _allocate_durations(fragments: list[str], total_duration: int) -> list[int]:
    if len(fragments) == 1:
        return [total_duration]
    weights = [max(1, len(f.replace(" ", ""))) for f in fragments]
    total_weight = sum(weights)
    durations: list[int] = []
    remaining = total_duration
    minimum = SUBTITLE_MIN_DURATION_MS if total_duration >= SUBTITLE_DURATION_FLOOR_MS else SUBTITLE_MIN_DURATION_MS // 2
    minimum = min(minimum, total_duration // len(fragments))
    for index, weight in enumerate(weights[:-1]):
        share = round(total_duration * weight / total_weight)
        ceiling = remaining - minimum * (len(fragments) - index - 1)
        allocated = max(minimum, min(share, ceiling))
        durations.append(allocated)
        remaining -= allocated
    durations.append(remaining)
    return durations


def _segment_times(item: dict) -> tuple[int, int]:
    start = int(item.get("actual_start_time", item["start_time"]))
    end = int(item.get("actual_end_time", item["end_time"]))
    return start, end


def _dst_lang(translation: list[dict]) -> str:
    for item in translation:
        lang = item.get("dst_lang")
        if lang:
            return lang
    return "zh"


def _dst_text(item: dict) -> str:
    return item.get("dst") or item.get("zh") or ""


def _subtitle_text(item: dict) -> str:
    text = _dst_text(item)
    hints = sorted(item.get("subtitle_term_hints", ()), key=lambda hint: -len(hint["from"]))
    if not hints:
        return text
    names = {hint["from"].casefold().replace("’", "'"): hint["zh"] for hint in hints}
    pattern = "|".join(re.escape(name).replace("'", "['’]") for name in names)
    def annotate(match):
        english = match.group()
        chinese = names[english.casefold().replace("’", "'")]
        return f"{english}（{chinese}？）"

    return re.sub(r"(?<![A-Za-z0-9])(?:" + pattern + r")(?![A-Za-z0-9])", annotate, text, flags=re.I)


def write_srt(translation_file: Path, session: Path) -> Path:
    data = json.loads(translation_file.read_text(encoding="utf-8"))
    translation = data["translation"]
    dst_lang = _dst_lang(translation)
    output_file = session / "metadata" / f"subtitles.{dst_lang}.srt"
    lines: list[str] = []
    idx = 1
    for item in translation:
        if item.get("dubbing_skipped"):
            continue
        start, end = _segment_times(item)
        if end <= start:
            continue
        subtitle = _subtitle_text(item)
        fragments = split_subtitle_text(subtitle)
        if not fragments:
            continue
        if len(fragments) * 100 > end - start:
            fragments = [subtitle.strip()]
        cursor = start
        for fragment, duration in zip(fragments, _allocate_durations(fragments, end - start)):
            lines.extend([str(idx), f"{_srt_time(cursor)} --> {_srt_time(cursor + duration)}", fragment, ""])
            cursor += duration
            idx += 1
    output_file.write_text("\n".join(lines), encoding="utf-8")
    return output_file


def probe_video_duration(video_file: Path) -> float:
    result = subprocess.run(
        [ffprobe_binary(), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=duration:format=duration", "-of", "json", str(video_file)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    # 优先使用画面流的时长，封装总时长有时会被较长的原声拉长。
    for entry in [*data.get("streams", []), data.get("format", {})]:
        try:
            duration = float(entry.get("duration", "nan"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(duration) and duration > 0:
            return duration
    raise RuntimeError("无法确定原视频画面的时长。")


def source_duration_seconds(session: Path, metadata_duration: object) -> float | None:
    """Use the source metadata when available, otherwise inspect the imported video."""
    if isinstance(metadata_duration, (float, int, str)) and not isinstance(metadata_duration, bool):
        try:
            seconds = float(metadata_duration)
            if math.isfinite(seconds) and seconds > 0:
                return seconds
        except (ValueError, OverflowError):
            pass
    video = session / "media" / "video_source.mp4"
    try:
        if video.is_file():
            return probe_video_duration(video)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        pass
    return None


def probe_video_size(video_file: Path) -> tuple[int, int] | None:
    result = subprocess.run(
        [
            ffprobe_binary(),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(video_file),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None

    lines = result.stdout.strip().splitlines()
    if not lines:
        return None
    parts = lines[0].split(",", maxsplit=1)
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def get_video_orientation(video_file: Path) -> str:
    size = probe_video_size(video_file)
    if size is None:
        return "landscape"
    width, height = size
    return "portrait" if height > width else "landscape"


def subtitle_style_for_orientation(orientation: str, font: str, lang: str = "zh") -> str:
    sizes = SUBTITLE_FONT_SIZES.get(lang, SUBTITLE_FONT_SIZES["zh"])
    margin_v = 70 if orientation == "portrait" else 5
    return _subtitle_style(font, size=sizes[orientation], margin_v=margin_v)


def _subtitle_filter_path(subtitle_file: Path, session: Path) -> str:
    try:
        return subtitle_file.resolve().relative_to(session.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError("Subtitle file must be inside the session directory.") from exc


def subtitle_filter(video_file: Path, subtitle_file: Path, session: Path) -> str:
    lang = subtitle_file.stem.rsplit(".", 1)[-1]
    font = SUBTITLE_FONTS.get(lang, "Arial")
    style = subtitle_style_for_orientation(get_video_orientation(video_file), font, lang)
    sub_path = _subtitle_filter_path(subtitle_file, session)
    return f"subtitles=filename='{sub_path}':force_style='{style}'"


def _find_or_generate_srt(session: Path, timings_file: Path) -> Path | None:
    # 成片字幕和配音使用同一份最终时间轴，兼容只有旧字幕的任务。
    if timings_file.exists():
        return write_srt(timings_file, session)
    return next((session / "metadata").glob("subtitles.*.srt"), None)


MAX_TAIL_FREEZE_MS = 3000

# 配音圆润与防炸修复档位定义（关闭 / 标准 / 强力）
DubbingEnhanceMode = Literal["off", "standard", "strong"]
DUBBING_ENHANCE_MODES: tuple[DubbingEnhanceMode, ...] = ("off", "standard", "strong")
DEFAULT_DUBBING_ENHANCE_MODE: DubbingEnhanceMode = "standard"

# 自适应配音润色阈值：统计 1.5k~5kHz 上中频相对 250~1kHz 核心人声的能量差（dB）
# 干净温暖的人声一般在 -16 ~ -20 dB，炸麦/刺耳麦克风一般在 -8 ~ -12 dB
_HARSH_DB_LOW = -15.0
_HARSH_DB_HIGH = -11.0

# 偏轻配音轨的整轨纯线性底线补增益：仅在有效说话段明显偏轻时等比抬升，
# 不改变句间动态与语气起伏，正常响度配音返回 0.0 dB 保持零改动。
_DUBBING_FLOOR_TRIGGER_DB = -23.5
_DUBBING_FLOOR_TARGET_DB = -20.5
_DUBBING_FLOOR_MAX_GAIN_DB = 18.0
_DUBBING_SILENCE_GATE_MIN = 0.001  # 约 -60 dBFS，防止把纯静音或底噪轨误抬高
_AUDIO_MIX_VERSION = 2


def normalize_dubbing_enhance_mode(value: object, *, strict: bool = False) -> DubbingEnhanceMode:
    """将布尔/整型/字符串形式的配音润色配置统一规整为 off / standard / strong 档位。"""
    if value is None:
        return DEFAULT_DUBBING_ENHANCE_MODE
    if isinstance(value, bool):
        return "standard" if value else "off"
    if isinstance(value, int):
        if value == 0:
            return "off"
        if value == 1:
            return "standard"
        if value == 2:
            return "strong"
        if strict:
            raise ValueError(f"不支持的配音润色档位：{value!r}")
        return DEFAULT_DUBBING_ENHANCE_MODE
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            if strict:
                raise ValueError("配音润色档位不能为空。")
            return DEFAULT_DUBBING_ENHANCE_MODE
        if cleaned in {"off", "false", "0", "none"}:
            return "off"
        if cleaned in {"standard", "true", "1", "on"}:
            return "standard"
        if cleaned in {"strong", "2"}:
            return "strong"
    if strict:
        raise ValueError(f"不支持的配音润色档位：{value!r}")
    return DEFAULT_DUBBING_ENHANCE_MODE


def analyze_dubbing_harshness(dubbing_file: Path) -> float:
    """抽样评估配音轨的上中频刺耳程度，返回 0.0（柔和干净）到 1.0（刺耳炸麦）的自适应强度。"""
    if not dubbing_file.is_file():
        return 0.0
    try:
        import numpy as np
        import soundfile as sf

        info = sf.info(str(dubbing_file))
        sr = info.samplerate
        total = info.frames
        nfft = 4096
        if sr < 12000 or total < nfft:
            return 0.0

        freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
        win = np.hanning(nfft)
        # 均匀抽样最多 180 帧覆盖全片，15 分钟音频耗时约 0.2 秒
        max_windows = 180
        step = max(nfft, (total - nfft) // max_windows)
        psd = np.zeros(len(freqs), dtype=np.float64)
        used = 0
        # 兜底累积整体录音偏轻时的有效帧，避免 -35 dBFS 以下音频被固定静音门限全数跳过
        low_psd = np.zeros(len(freqs), dtype=np.float64)
        low_used = 0
        with sf.SoundFile(str(dubbing_file)) as audio:
            pos = 0
            while pos + nfft <= total and used < max_windows * 2:
                audio.seek(pos)
                seg = audio.read(nfft, dtype="float32", always_2d=True).mean(axis=1)
                pos += step
                frame_rms = float(np.sqrt(np.mean(seg ** 2)))
                if frame_rms >= 0.015:
                    psd += np.abs(np.fft.rfft(seg * win)) ** 2
                    used += 1
                elif frame_rms >= 0.002:
                    low_psd += np.abs(np.fft.rfft(seg * win)) ** 2
                    low_used += 1
        if used < 5 and low_used > 0:
            psd = psd + low_psd
            used += low_used
        if used == 0:
            return 0.0

        core_mask = (freqs >= 250) & (freqs < 1000)
        harsh_mask = (freqs >= 1500) & (freqs < 5000)
        core_energy = float(psd[core_mask].mean()) + 1e-18
        harsh_energy = float(psd[harsh_mask].mean()) + 1e-18
        harsh_db = 10.0 * float(np.log10(harsh_energy / core_energy))
        return max(0.0, min(1.0, (harsh_db - _HARSH_DB_LOW) / (_HARSH_DB_HIGH - _HARSH_DB_LOW)))
    except Exception:
        return 0.0


def build_reference_vocal_filter(
    vocals_file: Path,
    *,
    enhance_dubbing_audio: bool | str | int | None = DEFAULT_DUBBING_ENHANCE_MODE,
) -> tuple[str | None, float]:
    """构造克隆前参考人声的去炸麦与柔化滤镜链，按 off / standard / strong 档位工作。

    相比混音阶段的后期润色，参考人声不做重度动态压缩，避免把分离残留底噪与呼吸声
    抬高后被克隆模型学进去；标准档在原人声干净时直接透传（返回 None）。
    """
    mode = normalize_dubbing_enhance_mode(enhance_dubbing_audio)
    if mode == "off":
        return None, 0.0

    strength = analyze_dubbing_harshness(vocals_file)
    if mode == "strong":
        # 强力档：保证基础防炸与柔化力度（下限 0.50），高刺耳度人声平滑拉满至 1.0
        effective = max(0.50, min(1.0, 0.35 + 0.75 * strength))
        chain: list[str] = [
            "highpass=f=85:p=2",
            "adeclip=w=55:o=75:a=10:t=8",
            "adeclick=w=55:o=75:a=2:t=1.8",
            f"equalizer=f=160:t=q:w=1.0:g={2.5 * effective:.2f}",
            f"equalizer=f=450:t=q:w=1.2:g={-1.5 * effective:.2f}",
            f"equalizer=f=2000:t=q:w=1.1:g={-4.2 * effective:.2f}",
            f"equalizer=f=3600:t=q:w=1.2:g={-4.8 * effective:.2f}",
            f"equalizer=f=5500:t=q:w=1.4:g={-3.8 * effective:.2f}",
            f"treble=g={-4.0 * effective:.2f}:f=7000:t=q:w=0.7",
            f"deesser=i={0.25 + 0.35 * effective:.2f}:m={0.40 + 0.25 * effective:.2f}:f=0.42:s=o",
            "alimiter=limit=-2.0dB:attack=2.5:release=60:level=false",
        ]
        return ",".join(chain), effective

    # 标准档：仅在检测到原人声上中频偏刺耳/过载时才介入，干净人声零损耗直接透传
    if strength < 0.15:
        return None, 0.0

    chain = [
        "highpass=f=80:p=2",
        "adeclip=w=55:o=75:a=8:t=10",
    ]
    if strength >= 0.35:
        chain.append("adeclick=w=55:o=75:a=2:t=2.0")
    chain.extend([
        f"equalizer=f=160:t=q:w=1.0:g={1.8 * strength:.2f}",
        f"equalizer=f=450:t=q:w=1.2:g={-1.0 * strength:.2f}",
        f"equalizer=f=2000:t=q:w=1.1:g={-2.8 * strength:.2f}",
        f"equalizer=f=3600:t=q:w=1.2:g={-3.2 * strength:.2f}",
        f"equalizer=f=5500:t=q:w=1.4:g={-2.4 * strength:.2f}",
        f"treble=g={-2.5 * strength:.2f}:f=7500:t=q:w=0.7",
        f"deesser=i={0.18 + 0.25 * strength:.2f}:m={0.35 + 0.20 * strength:.2f}:f=0.42:s=o",
        "alimiter=limit=-1.5dB:attack=3:release=50:level=false",
    ])
    return ",".join(chain), strength


def compute_dubbing_floor_gain_db(dubbing_file: Path) -> float:
    """抽样测量配音轨有效说话段 RMS，仅在明显偏轻时返回整轨纯线性补偿增益（dB）。"""
    if not dubbing_file.is_file():
        return 0.0
    try:
        import numpy as np
        import soundfile as sf

        info = sf.info(str(dubbing_file))
        sr = info.samplerate
        total = info.frames
        win = max(1, int(sr * 0.05))
        if sr <= 0 or total < win:
            return 0.0

        # 均匀抽样最多 400 个 50ms 窗覆盖全片，耗时约 0.1 秒
        max_windows = 400
        step = max(win, (total - win) // max_windows)
        rms_vals: list[float] = []
        with sf.SoundFile(str(dubbing_file)) as audio:
            pos = 0
            while pos + win <= total and len(rms_vals) < max_windows + 50:
                audio.seek(pos)
                seg = audio.read(win, dtype="float32", always_2d=True).mean(axis=1)
                pos += step
                val = float(np.sqrt(np.mean(seg * seg)))
                if val > 1e-6:
                    rms_vals.append(val)
        if not rms_vals:
            return 0.0

        arr = np.array(rms_vals, dtype=np.float64)
        p90 = float(np.percentile(arr, 90))
        # 全轨无有效人声（纯静音/极低底噪）时绝不盲目拉高
        if p90 < _DUBBING_SILENCE_GATE_MIN:
            return 0.0
        # 使用相对 p90 的自适应门限分离说话帧与停顿空白，兼容不同录音电平
        gate = max(_DUBBING_SILENCE_GATE_MIN, p90 * 0.12)
        active = arr[arr >= gate]
        if active.size == 0:
            return 0.0
        active_rms = float(np.sqrt(np.mean(active * active)))
        active_db = 20.0 * float(np.log10(active_rms))
        if active_db >= _DUBBING_FLOOR_TRIGGER_DB:
            return 0.0
        gain_db = min(_DUBBING_FLOOR_MAX_GAIN_DB, max(0.0, _DUBBING_FLOOR_TARGET_DB - active_db))
        return round(gain_db, 2)
    except Exception:
        return 0.0


def build_dubbing_mix_filter(
    dubbing_file: Path,
    *,
    enhance_dubbing_audio: bool | str | int | None = DEFAULT_DUBBING_ENHANCE_MODE,
    floor_gain_db: float | None = None,
) -> tuple[str, float]:
    """构造配音与背景音的混音滤镜链，按 off / standard / strong 档位调节防炸与圆润参数。"""
    mode = normalize_dubbing_enhance_mode(enhance_dubbing_audio)
    gain_db = compute_dubbing_floor_gain_db(dubbing_file) if floor_gain_db is None else max(0.0, float(floor_gain_db))
    if mode == "off":
        if gain_db > 0.0:
            return (
                f"[0:a]volume={gain_db:+.2f}dB,alimiter=limit=-1.5dB:attack=5:release=50:level=false[a0];"
                "[1:a]volume=0.30[a1];"
                "[a0][a1]amix=inputs=2:duration=longest:normalize=0,"
                "alimiter=limit=-1.5dB:attack=5:release=50:level=false[aout]",
                0.0,
            )
        return (
            "[0:a]volume=1.0[a0];[1:a]volume=0.30[a1];"
            "[a0][a1]amix=inputs=2:duration=longest:normalize=0[aout]",
            0.0,
        )

    strength = analyze_dubbing_harshness(dubbing_file)
    if mode == "strong":
        # 强力档：保证基础暖润与防炸力度（下限 0.45），高刺耳度音频平滑拉满至 1.0
        effective = max(0.45, min(1.0, 0.35 + 0.75 * strength))
        # 更积极的低切、削波重建与微爆裂修复，针对炸麦/毛躁人声做重点收敛
        chain: list[str] = [
            "highpass=f=80:p=2",
            "adeclip=w=55:o=75:a=10:t=8",
            "adeclick=w=55:o=75:a=2:t=1.8",
        ]
        if gain_db > 0.0:
            # 在去削波修复后、动态控制前做整轨纯线性抬升，不压缩情绪起伏
            chain.append(f"volume={gain_db:+.2f}dB")
        chain.extend([
            f"equalizer=f=160:t=q:w=1.0:g={2.6 * effective:.2f}",
            f"equalizer=f=450:t=q:w=1.2:g={-1.6 * effective:.2f}",
            f"equalizer=f=2000:t=q:w=1.1:g={-4.0 * effective:.2f}",
            f"equalizer=f=3600:t=q:w=1.2:g={-4.4 * effective:.2f}",
            f"equalizer=f=5500:t=q:w=1.4:g={-3.8 * effective:.2f}",
            f"treble=g={-4.5 * effective:.2f}:f=7000:t=q:w=0.7",
            f"deesser=i={0.22 + 0.36 * effective:.2f}:m={0.40 + 0.25 * effective:.2f}:f=0.42:s=o",
        ])
        # 软拐点动态压缩（knee 控制在 FFmpeg 合法上限 8.0 以内），更快拦截突峰并补偿响度
        threshold = -20.0 - 4.0 * effective
        ratio = 3.0 + 0.8 * effective
        attack = 4.0 - 2.0 * effective
        release = 110.0 + 30.0 * effective
        knee = 7.0 + 1.0 * effective
        makeup = 1.5 + 2.3 * effective
        chain.append(
            f"acompressor=threshold={threshold:.1f}dB:ratio={ratio:.2f}"
            f":attack={attack:.1f}:release={release:.0f}:knee={knee:.1f}:makeup={makeup:.2f}dB"
        )
        # 强力档混音前留 2.5dB 余量，叠加 BGM 与 AAC 编码时更不易二次削波
        chain.append("alimiter=limit=-2.5dB:attack=2.5:release=65:level=false")
        dub_filters = ",".join(chain)
        filter_complex = (
            f"[0:a]{dub_filters},volume=1.0[a0];"
            "[1:a]volume=0.30[a1];"
            "[a0][a1]amix=inputs=2:duration=longest:normalize=0,"
            "alimiter=limit=-1.5dB:attack=5:release=50:level=false[aout]"
        )
        return filter_complex, effective

    # 标准档：基础防炸保护，低切去掉喷麦轰鸣，adeclip 仅对削波平顶样本生效（干净音频几乎透传）
    chain = [
        "highpass=f=75:p=2",
        "adeclip=w=55:o=75:a=8:t=10",
    ]
    # 明显刺耳/过载时开启微爆裂修复
    if strength >= 0.35:
        chain.append("adeclick=w=55:o=75:a=2:t=2.0")
    if gain_db > 0.0:
        # 仅当配音整体偏轻时做纯线性底线补增益，保留完整语调与情绪动态
        chain.append(f"volume={gain_db:+.2f}dB")
    # 仅在检测到上中频偏刺耳时按强度注入暖润塑形与动态去齿音，保证正常视频原汁原味
    if strength >= 0.15:
        chain.extend([
            f"equalizer=f=160:t=q:w=1.0:g={2.0 * strength:.2f}",
            f"equalizer=f=450:t=q:w=1.2:g={-1.2 * strength:.2f}",
            f"equalizer=f=2000:t=q:w=1.1:g={-3.0 * strength:.2f}",
            f"equalizer=f=3600:t=q:w=1.2:g={-3.2 * strength:.2f}",
            f"equalizer=f=5500:t=q:w=1.4:g={-2.8 * strength:.2f}",
            f"treble=g={-3.5 * strength:.2f}:f=7000:t=q:w=0.7",
            f"deesser=i={0.15 + 0.30 * strength:.2f}:m={0.35 + 0.25 * strength:.2f}:f=0.42:s=o",
        ])

    # 软拐点动态控制：正常人声门限偏高(-18dB)几乎不压，刺耳/炸峰人声平滑收口并补偿同响度
    threshold = -18.0 - 4.0 * strength
    ratio = 2.5 + 0.7 * strength
    attack = 5.0 - 2.5 * strength
    release = 100.0 + 20.0 * strength
    knee = 6.0 + 2.0 * strength
    makeup = 1.0 + 2.0 * strength
    chain.append(
        f"acompressor=threshold={threshold:.1f}dB:ratio={ratio:.2f}"
        f":attack={attack:.1f}:release={release:.0f}:knee={knee:.1f}:makeup={makeup:.2f}dB"
    )
    # 混音前留 2dB 余量，混音出口再加 -1.5dB 限幅，防止叠加 BGM 与 AAC 编码二次削波
    chain.append("alimiter=limit=-2.0dB:attack=3:release=60:level=false")
    dub_filters = ",".join(chain)
    filter_complex = (
        f"[0:a]{dub_filters},volume=1.0[a0];"
        "[1:a]volume=0.30[a1];"
        "[a0][a1]amix=inputs=2:duration=longest:normalize=0,"
        "alimiter=limit=-1.5dB:attack=5:release=50:level=false[aout]"
    )
    return filter_complex, strength


def merge_video(
    video_file: Path,
    dubbing_file: Path,
    bgm_file: Path,
    timings_file: Path,
    session: Path,
    *,
    add_subtitles: bool = True,
    enhance_dubbing_audio: bool | str | int | None = DEFAULT_DUBBING_ENHANCE_MODE,
    video_encoder: VideoEncoder = DEFAULT_VIDEO_ENCODER,
    log: Callable[[str], None] | None = None,
) -> Path:
    tmp_dir = session / "tmp"
    media_dir = session / "media"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    media_dir.mkdir(parents=True, exist_ok=True)
    final_video = media_dir / "video_final.mp4"
    render_state_file = tmp_dir / "merge_video_state.json"
    enhance_mode = normalize_dubbing_enhance_mode(enhance_dubbing_audio)
    desired_state = {
        "add_subtitles": bool(add_subtitles),
        "enhance_dubbing_audio": enhance_mode,
        "video_encoder": video_encoder,
        "audio_mix_version": _AUDIO_MIX_VERSION,
    }
    if final_video.exists():
        last_render = final_video.stat().st_mtime_ns
        inputs = (video_file, dubbing_file, bgm_file, timings_file)
        cached_state = None
        if render_state_file.is_file():
            try:
                raw_state = json.loads(render_state_file.read_text(encoding="utf-8"))
                if isinstance(raw_state, dict) and "add_subtitles" in raw_state and "enhance_dubbing_audio" in raw_state:
                    # 兼容旧版缓存中的布尔值（True -> standard, False -> off）
                    cached_state = {
                        "add_subtitles": bool(raw_state["add_subtitles"]),
                        "enhance_dubbing_audio": normalize_dubbing_enhance_mode(raw_state["enhance_dubbing_audio"]),
                        # 新字段出现之前的缓存均由 CPU H.264 渲染。
                        "video_encoder": raw_state.get("video_encoder", "cpu_h264"),
                        "audio_mix_version": raw_state.get("audio_mix_version", 1),
                    }
            except ValueError:
                cached_state = None
        if cached_state == desired_state and all(
            path.stat().st_mtime_ns <= last_render for path in inputs if path.exists()
        ):
            return final_video

    session_dir = session.resolve()
    video_input = video_file.resolve()
    dubbing_input = dubbing_file.resolve()
    bgm_input = bgm_file.resolve()
    mixed_audio = tmp_dir / "audio_mixed.m4a"
    mixed_audio_output = mixed_audio.resolve()
    final_video_output = final_video.resolve()
    timeline = json.loads(timings_file.read_text(encoding="utf-8")) if timings_file.is_file() else {}
    tail_freeze_ms = timeline.get("tail_freeze_ms", 0)
    if type(tail_freeze_ms) is not int or not 0 <= tail_freeze_ms <= MAX_TAIL_FREEZE_MS:
        raise RuntimeError("片尾定格时长无效，请从「合并音频」级联重跑。")
    total_duration = 0.0
    if tail_freeze_ms or dubbing_input.is_file():
        total_duration = probe_video_duration(video_input) + tail_freeze_ms / 1000
    if dubbing_input.is_file():
        import soundfile as sf

        if sf.info(dubbing_input).duration > total_duration:
            raise RuntimeError("配音轨超过成片画面时长。请从「合并音频」级联重跑，避免截去片尾配音。")
    encoding = video_encoding(video_input, video_encoder)
    if log:
        log(encoding.description)
    floor_gain_db = compute_dubbing_floor_gain_db(dubbing_input)
    if log and floor_gain_db > 0.0:
        log(f"配音轨整体响度偏低，混音前已线性补增益 {floor_gain_db:+.2f} dB")
    mix_filter, _ = build_dubbing_mix_filter(
        dubbing_input,
        enhance_dubbing_audio=enhance_mode,
        floor_gain_db=floor_gain_db,
    )
    subprocess.run(
        [
            ffmpeg_binary(),
            "-y",
            "-i",
            str(dubbing_input),
            "-i",
            str(bgm_input),
            "-filter_complex",
            mix_filter,
            "-map",
            "[aout]",
            "-c:a",
            "aac",
            str(mixed_audio_output),
        ],
        check=True,
    )

    # Build the final video command, conditionally including subtitles
    cmd = [
        ffmpeg_binary(),
        "-y",
        *encoding.input_args,
        "-i",
        str(video_input),
        "-i",
        str(mixed_audio_output),
    ]

    video_filters = [encoding.input_filter] if encoding.input_filter else []
    if tail_freeze_ms:
        # 先延长画面再生成字幕，使新增帧仍按真实配音时间显示字幕。
        video_filters.append("tpad=stop_mode=clone:stop=-1")
        # 成片按时间截止，避免定格滤镜按帧四舍五入导致少补一帧。
        cmd.extend(["-t", f"{total_duration:.6f}"])
    if add_subtitles:
        subtitles = _find_or_generate_srt(session, timings_file)
        if subtitles:
            video_filters.append(subtitle_filter(video_input, subtitles, session_dir))
    if video_filters:
        cmd.extend(["-vf", ",".join(video_filters)])

    cmd.extend([
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        *encoding.output_args,
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        "-af",
        "apad",
        "-shortest",
    ])

    # 渲染失败时保留上一版成片，完成后再一次性替换。
    with TemporaryDirectory(prefix="render-", dir=media_dir) as staging:
        output = Path(staging).resolve() / final_video.name
        subprocess.run([*cmd, str(output)], check=True, cwd=session_dir)
        output.replace(final_video_output)
    render_state_file.write_text(json.dumps(desired_state, ensure_ascii=False), encoding="utf-8")
    return final_video
