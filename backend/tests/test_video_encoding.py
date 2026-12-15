from pathlib import Path

import pytest

from backend.app.adapters import video_encoding


def test_nvenc_uses_source_video_rate_and_codec(monkeypatch):
    stream = {"codec_name": "av1", "width": 1920, "height": 1080, "avg_frame_rate": "60000/1001",
              "pix_fmt": "yuv420p", "bit_rate": "2839585"}
    monkeypatch.setattr(video_encoding, "_probe_source_stream", lambda _: stream)
    monkeypatch.setattr(video_encoding, "_ffmpeg_probe", lambda _: None)
    source = Path("source.mp4")
    h264 = video_encoding.video_encoding(source, "gpu_h264")
    av1 = video_encoding.video_encoding(source, "gpu_av1")
    assert "h264_nvenc" in h264.output_args
    assert "4500k" in h264.output_args
    assert "av1_nvenc" in av1.output_args
    assert "3000k" in av1.output_args
    assert h264.input_filter.startswith("hwdownload")
    stream["bit_rate"] = "5000000"
    assert "8000k" in video_encoding.video_encoding(source, "gpu_h264").output_args
    stream["codec_name"] = "h264"
    assert "5000k" in video_encoding.video_encoding(source, "gpu_h264").output_args


def test_missing_source_bitrate_uses_video_tag_or_resolution():
    stream = {"codec_name": "av1", "width": 1280, "height": 720, "avg_frame_rate": "30/1",
              "bit_rate": "N/A", "tags": {"BPS-eng": "2500000"}}
    assert video_encoding._target_bitrate_kbps(stream, "gpu_h264") == 4000
    stream["tags"].clear()
    h264 = video_encoding._target_bitrate_kbps(stream, "gpu_h264")
    av1 = video_encoding._target_bitrate_kbps(stream, "gpu_av1")
    assert 0 < av1 < h264 < 4500


def test_nvenc_unavailable_only_falls_back_for_h264(monkeypatch):
    monkeypatch.setattr(video_encoding, "_probe_source_stream", lambda _: {"bit_rate": "3000000"})
    monkeypatch.setattr(video_encoding, "_ffmpeg_probe", lambda _: "Unsupported device")
    source = Path("source.mp4")
    fallback = video_encoding.video_encoding(source, "gpu_h264")
    assert "libx264" in fallback.output_args
    assert "-b:v" in fallback.output_args
    assert fallback.input_args == ()
    with pytest.raises(RuntimeError, match="GPU AV1"):
        video_encoding.video_encoding(source, "gpu_av1")
