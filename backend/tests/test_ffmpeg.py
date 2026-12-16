from __future__ import annotations

import json
import subprocess
from pathlib import Path

from backend.app.adapters import ffmpeg, video_encoding


def test_video_orientation_uses_height_greater_than_width(monkeypatch):
    def fake_run(cmd, capture_output=False, text=False, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="720,1280\n", stderr="")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    assert ffmpeg.get_video_orientation(Path("video.mp4")) == "portrait"


def test_video_orientation_defaults_to_landscape_when_probe_fails(monkeypatch):
    def fake_run(cmd, capture_output=False, text=False, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ffprobe failed")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    assert ffmpeg.get_video_orientation(Path("video.mp4")) == "landscape"


def test_subtitle_styles_match_backend_orientation_rules():
    portrait = ffmpeg.subtitle_style_for_orientation("portrait", "Noto Sans CJK SC", "zh")
    landscape = ffmpeg.subtitle_style_for_orientation("landscape", "Noto Sans CJK SC", "zh")

    assert "FontSize=12" in portrait
    assert "MarginV=70" in portrait
    assert "FontSize=24" in landscape
    assert "MarginV=5" in landscape


def test_subtitle_styles_use_smaller_size_for_english():
    portrait_en = ffmpeg.subtitle_style_for_orientation("portrait", "Arial", "en")
    landscape_en = ffmpeg.subtitle_style_for_orientation("landscape", "Arial", "en")

    assert "FontSize=9" in portrait_en
    assert "FontSize=18" in landscape_en


def test_subtitle_filter_picks_chinese_font_for_zh_srt(monkeypatch, tmp_path):
    monkeypatch.setattr(ffmpeg, "get_video_orientation", lambda _: "landscape")
    sub_zh = tmp_path / "subtitles.zh.srt"
    sub_zh.write_text("", encoding="utf-8")
    assert "FontName=Noto Sans CJK SC" in ffmpeg.subtitle_filter(tmp_path / "v.mp4", sub_zh, tmp_path)
    sub_en = tmp_path / "subtitles.en.srt"
    sub_en.write_text("", encoding="utf-8")
    assert "FontName=Arial" in ffmpeg.subtitle_filter(tmp_path / "v.mp4", sub_en, tmp_path)


def test_merge_video_burns_portrait_subtitles(monkeypatch, tmp_path):
    session = tmp_path / "session"
    metadata_dir = session / "metadata"
    metadata_dir.mkdir(parents=True)
    timings = metadata_dir / "timings.json"
    timings.write_text(
        json.dumps(
            {
                "translation": [
                    {
                        "start_time": 0,
                        "end_time": 1200,
                        "actual_start_time": 0,
                        "actual_end_time": 1200,
                        "zh": "你好",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    commands: list[list[str]] = []
    cwd_values: list[Path | None] = []

    def fake_run(cmd, capture_output=False, text=False, check=False, **kwargs):
        commands.append(cmd)
        cwd_values.append(kwargs.get("cwd"))
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout="720,1280\n", stderr="")
        Path(cmd[-1]).touch()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    final_video = ffmpeg.merge_video(
        tmp_path / "video.mp4",
        tmp_path / "dubbing.wav",
        tmp_path / "bgm.wav",
        timings,
        session,
        video_encoder="cpu_h264",
    )

    assert final_video == session / "media" / "video_final.mp4"
    assert len(commands) == 3
    final_command = commands[-1]
    filter_arg = final_command[final_command.index("-vf") + 1]
    assert filter_arg.startswith("subtitles=filename='metadata/subtitles.zh.srt'")
    assert "FontSize=12" in filter_arg
    assert "MarginV=70" in filter_arg
    assert "-c:s" not in final_command
    assert cwd_values[-1] == session.resolve()


def test_merge_video_uses_absolute_media_paths_when_cwd_is_session(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    session = Path("workfolder") / "uploader" / "title__videoid"
    metadata_dir = session / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    timings = metadata_dir / "timings.json"
    timings.write_text(
        json.dumps(
            {
                "translation": [
                    {
                        "start_time": 0,
                        "end_time": 1200,
                        "actual_start_time": 0,
                        "actual_end_time": 1200,
                        "zh": "你好",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    commands: list[list[str]] = []
    cwd_values: list[Path | None] = []

    def fake_run(cmd, capture_output=False, text=False, check=False, **kwargs):
        commands.append(cmd)
        cwd_values.append(kwargs.get("cwd"))
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout="720,1280\n", stderr="")
        Path(cmd[-1]).touch()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    ffmpeg.merge_video(
        session / "media" / "video_source.mp4",
        session / "tmp" / "audio_dubbing.wav",
        session / "media" / "audio_bgm.wav",
        timings,
        session,
        video_encoder="cpu_h264",
    )

    mix_command = commands[0]
    final_command = commands[-1]
    assert Path(mix_command[mix_command.index("-i") + 1]).is_absolute()
    assert Path(mix_command[mix_command.index("-i", mix_command.index("-i") + 1) + 1]).is_absolute()
    assert Path(mix_command[-1]).is_absolute()
    assert Path(final_command[final_command.index("-i") + 1]).is_absolute()
    assert Path(final_command[final_command.index("-i", final_command.index("-i") + 1) + 1]).is_absolute()
    assert Path(final_command[-1]).is_absolute()
    assert cwd_values[-1] == session.resolve()


def test_split_subtitle_text_breaks_on_punctuation_and_keeps_protected():
    out = ffmpeg.split_subtitle_text("我们今天讨论一下宇宙的边界，那是一个神秘话题；不过别担心，我会详细解释。")
    assert len(out) >= 3
    assert all(len(s) >= 2 for s in out)
    protected = ffmpeg.split_subtitle_text("他说《三体，黑暗森林》是经典，必读。")
    assert any("《三体，黑暗森林》" in s for s in protected)


def test_write_srt_splits_long_sentence_into_multiple_entries(tmp_path):
    session = tmp_path / "session"
    metadata_dir = session / "metadata"
    metadata_dir.mkdir(parents=True)
    timings = metadata_dir / "timings.json"
    timings.write_text(
        json.dumps(
            {
                "translation": [
                    {
                        "start_time": 0,
                        "end_time": 6000,
                        "actual_start_time": 0,
                        "actual_end_time": 6000,
                        "zh": "我们今天讨论宇宙的边界，那是一个神秘话题；不过别担心，我会详细解释",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    srt = ffmpeg.write_srt(timings, session)
    content = srt.read_text(encoding="utf-8")
    blocks = [b for b in content.strip().split("\n\n") if b.strip()]
    assert len(blocks) >= 3
    assert all("-->" in b for b in blocks)


def test_probe_video_size_uses_configured_ffprobe(monkeypatch):
    commands: list[list[str]] = []

    def fake_run(cmd, capture_output=False, text=False, **kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="1920,1080\n", stderr="")

    monkeypatch.setenv("FFPROBE_PATH", "/opt/bin/ffprobe")
    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    assert ffmpeg.probe_video_size(Path("video.mp4")) == (1920, 1080)
    assert commands[0][0] == "/opt/bin/ffprobe"



def test_tail_freeze_keeps_dubbing_and_subtitles_through_video_end(tmp_path):
    import numpy as np
    import soundfile as sf
    from backend.app.adapters import audio

    media = tmp_path / "media"
    media.mkdir()
    source = media / "video_source.mp4"
    subprocess.run([ffmpeg.ffmpeg_binary(), "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=64x64:rate=10:duration=1", "-c:v", "libx264", str(source)], check=True)
    tts = tmp_path / "tts"
    tts.mkdir()
    rate = 8000
    sf.write(tts / "0001.wav", np.full(int(2.2 * rate), 0.25, dtype=np.float32), rate)
    bgm = media / "audio_bgm.wav"
    sf.write(bgm, np.zeros(rate, dtype=np.float32), rate)
    draft = tmp_path / "translation.zh.json"
    draft.write_text(json.dumps({"translation": [
        {"start_time": 900, "end_time": 1000, "dst": "最后一句", "dst_lang": "zh"},
    ]}), encoding="utf-8")
    dubbing, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    timing = json.loads(timings.read_text(encoding="utf-8"))
    assert 0 < timing["tail_freeze_ms"] <= ffmpeg.MAX_TAIL_FREEZE_MS
    assert sf.info(dubbing).duration > 1
    final = ffmpeg.merge_video(source, dubbing, bgm, timings, tmp_path, video_encoder="cpu_h264")
    assert ffmpeg.probe_video_duration(final) >= sf.info(dubbing).duration
    # 画面时长按帧离散，音轨仍需覆盖尾句最后一个采样。
    audio_duration = subprocess.check_output(
        [ffmpeg.ffprobe_binary(), "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=duration", "-of", "csv=p=0", str(final)], text=True,
    )
    assert float(audio_duration) >= sf.info(dubbing).duration
    assert abs(ffmpeg.probe_video_duration(final) - (1 + timing["tail_freeze_ms"] / 1000)) <= 0.1
    subtitle = (tmp_path / "metadata" / "subtitles.zh.srt").read_text(encoding="utf-8")
    assert ffmpeg._srt_time(timing["translation"][0]["actual_end_time"]) in subtitle


def test_build_dubbing_mix_filter_adapts_to_audio_harshness(tmp_path):
    """验证自适应配音修复对干净人声零 EQ 染色，对刺耳上中频自动拉高圆润修复强度，关闭时保持原混音链。"""
    import numpy as np
    import soundfile as sf

    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)

    # 干净柔和人声：能量集中在 400Hz 核心频段
    clean_wav = tmp_path / "clean.wav"
    sf.write(clean_wav, 0.15 * np.sin(2 * np.pi * 400 * t), sr)
    clean_filter, clean_strength = ffmpeg.build_dubbing_mix_filter(clean_wav, enhance_dubbing_audio=True)
    assert clean_strength == 0.0
    assert "adeclip=" in clean_filter
    assert "alimiter=" in clean_filter
    assert "equalizer=" not in clean_filter
    assert "adeclick=" not in clean_filter

    # 刺耳炸麦人声：2.2kHz 与 3.8kHz 上中频能量显著偏高
    harsh_wav = tmp_path / "harsh.wav"
    harsh = 0.08 * np.sin(2 * np.pi * 400 * t) + 0.12 * np.sin(2 * np.pi * 2200 * t) + 0.10 * np.sin(2 * np.pi * 3800 * t)
    sf.write(harsh_wav, harsh, sr)
    harsh_filter, harsh_strength = ffmpeg.build_dubbing_mix_filter(harsh_wav, enhance_dubbing_audio="standard")
    assert harsh_strength > 0.8
    assert "adeclick=" in harsh_filter
    assert "equalizer=f=2000" in harsh_filter
    assert "deesser=" in harsh_filter

    # 强力档：即使在干净人声下也启用基础圆润塑形与更强防炸修复，刺耳人声下力度高于标准档
    strong_clean_filter, strong_clean_strength = ffmpeg.build_dubbing_mix_filter(clean_wav, enhance_dubbing_audio="strong")
    assert strong_clean_strength == 0.45
    assert "adeclip=w=55:o=75:a=10:t=8" in strong_clean_filter
    assert "adeclick=w=55:o=75:a=2:t=1.8" in strong_clean_filter
    assert "equalizer=f=2000" in strong_clean_filter
    assert "alimiter=limit=-2.5dB" in strong_clean_filter

    strong_harsh_filter, strong_harsh_strength = ffmpeg.build_dubbing_mix_filter(harsh_wav, enhance_dubbing_audio="strong")
    assert strong_harsh_strength == 1.0
    assert "equalizer=f=3600:t=q:w=1.2:g=-4.40" in strong_harsh_filter
    assert "knee=8.0" in strong_harsh_filter

    # 关闭修复档位（兼容 False / "off"）时，应完整回退到原始混音滤镜链
    off_filter, off_strength = ffmpeg.build_dubbing_mix_filter(harsh_wav, enhance_dubbing_audio=False)
    off_str_filter, off_str_strength = ffmpeg.build_dubbing_mix_filter(harsh_wav, enhance_dubbing_audio="off")
    assert off_strength == 0.0
    assert off_str_strength == 0.0
    assert off_filter == off_str_filter == "[0:a]volume=1.0[a0];[1:a]volume=0.30[a1];[a0][a1]amix=inputs=2:duration=longest:normalize=0[aout]"


def test_dubbing_floor_gain_lifts_only_quiet_tracks_without_boosting_silence(tmp_path):
    """验证混音前纯线性底线补增益：正常轨零改动、偏轻轨等比抬升且防削波、纯静音轨不放大。"""
    import numpy as np
    import soundfile as sf

    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)

    # 正常音量（RMS 约 -19.5 dBFS）：不应触发补增益
    normal_wav = tmp_path / "normal.wav"
    sf.write(normal_wav, 0.15 * np.sin(2 * np.pi * 400 * t), sr)
    assert ffmpeg.compute_dubbing_floor_gain_db(normal_wav) == 0.0
    normal_filter, _ = ffmpeg.build_dubbing_mix_filter(normal_wav, enhance_dubbing_audio="standard")
    assert "volume=+" not in normal_filter

    # 偏轻配音轨（有效段 RMS 约 -35.5 dBFS，穿插静音停顿）：应触发约 +15 dB 纯线性抬升
    quiet_wav = tmp_path / "quiet.wav"
    speech = 0.0237 * np.sin(2 * np.pi * 400 * t)
    silence = np.zeros(sr // 2, dtype=np.float32)
    sf.write(quiet_wav, np.concatenate([speech, silence, speech]), sr)
    gain_db = ffmpeg.compute_dubbing_floor_gain_db(quiet_wav)
    assert 13.5 <= gain_db <= 16.5

    std_filter, _ = ffmpeg.build_dubbing_mix_filter(quiet_wav, enhance_dubbing_audio="standard")
    assert f"volume=+{gain_db:.2f}dB" in std_filter
    assert std_filter.index("adeclip=") < std_filter.index(f"volume=+{gain_db:.2f}dB") < std_filter.index("acompressor=")

    off_filter, _ = ffmpeg.build_dubbing_mix_filter(quiet_wav, enhance_dubbing_audio="off")
    assert f"volume=+{gain_db:.2f}dB" in off_filter
    assert "alimiter=limit=-1.5dB" in off_filter

    # 纯静音与极低底噪轨（< -60 dBFS）：严禁放大底噪
    silent_wav = tmp_path / "silent.wav"
    sf.write(silent_wav, np.zeros(sr, dtype=np.float32), sr)
    assert ffmpeg.compute_dubbing_floor_gain_db(silent_wav) == 0.0

    # 偏轻但上中频刺耳的人声仍能正确识别刺耳度（不被 0.015 固定门限全部跳过）
    quiet_harsh_wav = tmp_path / "quiet_harsh.wav"
    quiet_harsh = (
        0.008 * np.sin(2 * np.pi * 400 * t)
        + 0.012 * np.sin(2 * np.pi * 2200 * t)
        + 0.010 * np.sin(2 * np.pi * 3800 * t)
    )
    sf.write(quiet_harsh_wav, quiet_harsh, sr)
    assert ffmpeg.analyze_dubbing_harshness(quiet_harsh_wav) > 0.8


def test_merge_video_rerenders_when_enhance_option_toggles(monkeypatch, tmp_path):
    """验证切换配音修复档位后重跑 merge_video 不会误用旧的成片缓存。"""
    session = tmp_path / "session"
    metadata_dir = session / "metadata"
    metadata_dir.mkdir(parents=True)
    timings = metadata_dir / "timings.json"
    timings.write_text(json.dumps({"translation": []}), encoding="utf-8")
    mix_filters: list[str] = []

    def fake_run(cmd, capture_output=False, text=False, check=False, **kwargs):
        if "-filter_complex" in cmd:
            mix_filters.append(cmd[cmd.index("-filter_complex") + 1])
        Path(cmd[-1]).touch()
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    # 首次默认标准档
    ffmpeg.merge_video(
        tmp_path / "v.mp4", tmp_path / "d.wav", tmp_path / "b.wav", timings, session,
        add_subtitles=False, video_encoder="cpu_h264",
    )
    # 同档位（兼容旧版 True）再次调用应命中缓存
    ffmpeg.merge_video(
        tmp_path / "v.mp4", tmp_path / "d.wav", tmp_path / "b.wav", timings, session,
        add_subtitles=False, enhance_dubbing_audio=True, video_encoder="cpu_h264",
    )
    assert len(mix_filters) == 1
    assert "adeclip=w=55:o=75:a=8:t=10" in mix_filters[0]

    # 切换到强力档应重新渲染
    ffmpeg.merge_video(
        tmp_path / "v.mp4", tmp_path / "d.wav", tmp_path / "b.wav", timings, session,
        add_subtitles=False, enhance_dubbing_audio="strong", video_encoder="cpu_h264",
    )
    assert len(mix_filters) == 2
    assert "adeclip=w=55:o=75:a=10:t=8" in mix_filters[1]

    # 关闭修复后应重新渲染
    ffmpeg.merge_video(
        tmp_path / "v.mp4", tmp_path / "d.wav", tmp_path / "b.wav", timings, session,
        add_subtitles=False, enhance_dubbing_audio="off", video_encoder="cpu_h264",
    )
    assert len(mix_filters) == 3
    assert "adeclip=" not in mix_filters[2]

    monkeypatch.setattr(ffmpeg, "video_encoding", lambda *_: video_encoding.VideoEncoding(("-c:v", "av1_nvenc"), "GPU AV1"))
    ffmpeg.merge_video(
        tmp_path / "v.mp4", tmp_path / "d.wav", tmp_path / "b.wav", timings, session,
        add_subtitles=False, enhance_dubbing_audio="off", video_encoder="gpu_av1",
    )
    assert len(mix_filters) == 4
    state = json.loads((session / "tmp" / "merge_video_state.json").read_text(encoding="utf-8"))
    assert state["video_encoder"] == "gpu_av1"


def test_build_reference_vocal_filter_adapts_by_mode_without_heavy_compression(tmp_path):
    """验证克隆前参考人声滤镜：off 关闭、standard 干净透传/炸麦去毛刺、strong 强力柔化且不含重压缩。"""
    import numpy as np
    import soundfile as sf

    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)

    clean_wav = tmp_path / "clean_ref.wav"
    sf.write(clean_wav, 0.15 * np.sin(2 * np.pi * 400 * t), sr)
    harsh_wav = tmp_path / "harsh_ref.wav"
    harsh = (
        0.08 * np.sin(2 * np.pi * 400 * t)
        + 0.12 * np.sin(2 * np.pi * 2200 * t)
        + 0.10 * np.sin(2 * np.pi * 3800 * t)
    )
    sf.write(harsh_wav, harsh, sr)

    # off 档完全关闭
    assert ffmpeg.build_reference_vocal_filter(harsh_wav, enhance_dubbing_audio="off") == (None, 0.0)

    # standard 档：干净人声零损耗透传（None），炸麦人声触发去削波/去爆裂/EQ/去齿音且不加 acompressor
    assert ffmpeg.build_reference_vocal_filter(clean_wav, enhance_dubbing_audio="standard") == (None, 0.0)
    std_filter, std_strength = ffmpeg.build_reference_vocal_filter(harsh_wav, enhance_dubbing_audio="standard")
    assert std_filter is not None
    assert std_strength > 0.8
    assert "adeclip=w=55:o=75:a=8:t=10" in std_filter
    assert "adeclick=" in std_filter
    assert "equalizer=f=3600" in std_filter
    assert "deesser=" in std_filter
    assert "acompressor=" not in std_filter

    # strong 档：干净人声保底 0.50，炸麦人声拉满 1.0 且同样不加 acompressor
    str_clean_filter, str_clean_strength = ffmpeg.build_reference_vocal_filter(clean_wav, enhance_dubbing_audio="strong")
    assert str_clean_filter is not None
    assert str_clean_strength == 0.50
    assert "acompressor=" not in str_clean_filter

    str_harsh_filter, str_harsh_strength = ffmpeg.build_reference_vocal_filter(harsh_wav, enhance_dubbing_audio="strong")
    assert str_harsh_filter is not None
    assert str_harsh_strength == 1.0
    assert "equalizer=f=3600:t=q:w=1.2:g=-4.80" in str_harsh_filter
    assert "alimiter=limit=-2.0dB" in str_harsh_filter
    assert "acompressor=" not in str_harsh_filter


def test_split_audio_by_translation_prepolishes_harsh_vocals_and_tracks_mode(monkeypatch, tmp_path):
    """验证 split_audio 按档位对炸麦参考人声执行克隆前修复，并在切换档位时刷新缓存。"""
    import shutil
    import numpy as np
    import soundfile as sf
    from backend.app.adapters import audio as audio_adapter

    session = tmp_path / "session"
    meta_dir = session / "metadata"
    meta_dir.mkdir(parents=True)
    translation_file = meta_dir / "translation.zh.json"
    translation_file.write_text(
        json.dumps({"translation": [{"src": "hi", "dst": "你好", "start_time": 100, "end_time": 900}]}),
        encoding="utf-8",
    )

    sr = 48000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    harsh_wav = tmp_path / "harsh_vocals.wav"
    sf.write(
        harsh_wav,
        0.08 * np.sin(2 * np.pi * 400 * t) + 0.14 * np.sin(2 * np.pi * 2400 * t),
        sr,
    )

    seen_filters: list[str] = []

    def fake_run(cmd, capture_output=False, text=False, **kwargs):
        seen_filters.append(cmd[cmd.index("-af") + 1])
        shutil.copy2(harsh_wav, Path(cmd[-1]))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(audio_adapter.subprocess, "run", fake_run)

    # standard 档在炸麦人声下应触发一次 FFmpeg 克隆前预处理
    out_dir = audio_adapter.split_audio_by_translation(
        harsh_wav, translation_file, session, enhance_dubbing_audio="standard"
    )
    assert (out_dir / "0001.wav").is_file()
    assert len(seen_filters) == 1
    assert "adeclip=w=55:o=75:a=8:t=10" in seen_filters[0]

    # 同档位再次调用应命中缓存，不重复运行 FFmpeg
    audio_adapter.split_audio_by_translation(
        harsh_wav, translation_file, session, enhance_dubbing_audio="standard"
    )
    assert len(seen_filters) == 1

    # 切换到 strong 档应触发强力克隆前预处理并覆盖旧切片
    audio_adapter.split_audio_by_translation(
        harsh_wav, translation_file, session, enhance_dubbing_audio="strong"
    )
    assert len(seen_filters) == 2
    assert "adeclip=w=55:o=75:a=10:t=8" in seen_filters[1]

    # 切换到 off 档应直接从原人声切分，不再调用 FFmpeg
    audio_adapter.split_audio_by_translation(
        harsh_wav, translation_file, session, enhance_dubbing_audio="off"
    )
    assert len(seen_filters) == 2
