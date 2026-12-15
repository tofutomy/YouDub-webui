"""成片编码参数和原片码率估算。"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

from ..config import ffmpeg_binary, ffprobe_binary

VideoEncoder = Literal["gpu_h264", "gpu_av1", "cpu_h264"]
DEFAULT_VIDEO_ENCODER: VideoEncoder = "gpu_h264"

# 同样的原片码率下，H.264 通常需要比 AV1 多一些预算。
# AV1 原片以 2.84 Mbps 的同片样测为起点，约对应 H.264 4.5 Mbps / AV1 3.0 Mbps。
_SOURCE_RATE_FACTORS = {
    "h264": (1.0, 0.75),
    "hevc": (1.35, 0.9),
    "vp9": (1.35, 0.9),
    "av1": (1.6, 1.05),
}
_GPU_CODECS = {"gpu_h264": "h264_nvenc", "gpu_av1": "av1_nvenc"}
_CPU_QUALITY_ARGS = ("-c:v", "libx264", "-preset", "fast", "-crf", "23")
_CUDA_INPUT = ("-hwaccel", "cuda", "-hwaccel_output_format", "cuda")
_CUDA_DOWNLOAD = "hwdownload,format=nv12,format=yuv420p"


@dataclass(frozen=True)
class VideoEncoding:
    output_args: tuple[str, ...]
    description: str
    input_args: tuple[str, ...] = ()
    input_filter: str | None = None


def _probe_source_stream(path: Path) -> dict:
    result = subprocess.run(
        [
            ffprobe_binary(), "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,pix_fmt,avg_frame_rate,r_frame_rate,bit_rate:stream_tags",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise RuntimeError("未找到原片视频轨。")
    return streams[0]


def _positive_number(value: object, fallback: float = 0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return number if math.isfinite(number) and number > 0 else fallback


def _source_fps(stream: dict) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            fps = float(Fraction(stream.get(key, "0")))
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            continue
        if math.isfinite(fps) and fps > 0:
            return fps
    return 30


def _target_bitrate_kbps(stream: dict, encoder: VideoEncoder) -> int:
    av1 = encoder == "gpu_av1"
    width = _positive_number(stream.get("width"), 1920)
    height = _positive_number(stream.get("height"), 1080)
    # 1080p60 为 1，像素和帧率越高，给缺码率素材的预算也越高。
    scale = max(0.1, (width * height / (1920 * 1080)) ** 0.8 * (_source_fps(stream) / 60) ** 0.65)
    tags = {key.upper(): value for key, value in (stream.get("tags") or {}).items()}
    source_bps = (
        _positive_number(stream.get("bit_rate"))
        or _positive_number(tags.get("BPS"))
        or _positive_number(tags.get("BPS-ENG"))
    )
    h264_factor, av1_factor = _SOURCE_RATE_FACTORS.get(stream.get("codec_name"), (1.15, 0.85))
    if source_bps:
        kbps = source_bps / 1000 * (av1_factor if av1 else h264_factor)
    else:
        # 容器缺少视频轨码率时按画面规格估算，避免把音频和其他轨道的码率算进来。
        kbps = (3000 if av1 else 4500) * scale
    minimum = (1200 if av1 else 1800) * scale
    return max(100, round(max(kbps, minimum) / 100) * 100)


def _ffmpeg_probe(args: tuple[str, ...]) -> str | None:
    try:
        result = subprocess.run(
            [ffmpeg_binary(), "-hide_banner", "-nostdin", "-v", "error", *args, "-frames:v", "1", "-f", "null", "-"],
            capture_output=True, text=True, timeout=15,
        )
    except subprocess.TimeoutExpired:
        return "FFmpeg 检测超时"
    if result.returncode:
        errors = (result.stderr or "").strip().splitlines()
        return errors[0] if errors else "FFmpeg 检测失败"
    return None


def video_encoding(source: Path, encoder: VideoEncoder) -> VideoEncoding:
    if encoder == "cpu_h264":
        return VideoEncoding(_CPU_QUALITY_ARGS, "CPU H.264 · CRF 23")

    stream = _probe_source_stream(source)
    codec = _GPU_CODECS[encoder]
    target = _target_bitrate_kbps(stream, encoder)
    peak = round(target * (1.5 if encoder == "gpu_av1" else 4 / 3))
    rate_args = ("-b:v", f"{target}k", "-maxrate", f"{peak}k", "-bufsize", f"{peak * 2}k")

    ten_bit_av1 = encoder == "gpu_av1" and stream.get("pix_fmt") in {"yuv420p10le", "p010le"}
    pixel_format = "p010le" if ten_bit_av1 else "yuv420p"
    gpu_args = ("-c:v", codec, "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-pix_fmt", pixel_format, *rate_args)
    width = int(_positive_number(stream.get("width"), 1920))
    height = int(_positive_number(stream.get("height"), 1080))
    # 用原片分辨率试编码一帧，同时检查驱动和编码器的画面规格限制。
    failure = _ffmpeg_probe(
        ("-f", "lavfi", "-i", f"color=black:s={width}x{height}:r=30,format={pixel_format}", *gpu_args)
    )
    if failure:
        if encoder == "gpu_av1":
            raise RuntimeError(f"GPU AV1 编码不可用。请在视频合成设置中选择 GPU H.264 或 CPU H.264。{failure}")
        return VideoEncoding(
            ("-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", *rate_args),
            f"CPU H.264 · 目标 {target} kb/s（GPU H.264 不可用，已回退：{failure}）",
        )

    # 字幕与片尾定格仍在 CPU 上处理。常见 8-bit 素材可先走 CUDA 解码，
    # 其他像素格式或硬件解码不支持的素材继续使用 FFmpeg 软件解码。
    cuda_decode = stream.get("pix_fmt") == "yuv420p" and _ffmpeg_probe(
        (*_CUDA_INPUT, "-i", str(source), "-map", "0:v:0", "-an", "-vf", _CUDA_DOWNLOAD)
    ) is None
    name = "GPU AV1" if encoder == "gpu_av1" else "GPU H.264"
    decode = "CUDA 解码" if cuda_decode else "CPU 解码"
    return VideoEncoding(
        gpu_args,
        f"{name} · 目标 {target} kb/s · {decode}",
        _CUDA_INPUT if cuda_decode else (),
        _CUDA_DOWNLOAD if cuda_decode else None,
    )
