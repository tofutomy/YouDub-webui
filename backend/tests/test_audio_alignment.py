from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest
import soundfile as sf

from backend.app.adapters import audio, ffmpeg


def test_dense_audio_reserves_time_and_rewrites_existing_subtitles(monkeypatch, tmp_path):
    tts = tmp_path / "segments" / "tts"
    media = tmp_path / "media"
    metadata = tmp_path / "metadata"
    for directory in (tts, media, metadata):
        directory.mkdir(parents=True)
    source = media / "video_source.mp4"
    source.touch()
    rate = 8000
    rows = [
        {"start_time": i * 350, "end_time": (i + 1) * 350, "dst": "这是完整译文", "dst_lang": "zh"}
        for i in range(12)
    ]
    for index in range(1, len(rows) + 1):
        sf.write(tts / f"{index:04d}.wav", np.full(7000, 0.25, dtype=np.float32), rate)
    draft = metadata / "translation.zh.json"
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    srt = metadata / "subtitles.zh.srt"
    srt.write_text("旧字幕", encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 4.5)
    received = []

    def fit(clip, source_rate, sample_rate, frames):
        assert source_rate == sample_rate == rate
        received.append((len(clip), frames))
        return np.full(frames, 0.25, dtype=np.float32), len(clip) / frames

    monkeypatch.setattr(audio, "_fit_clip", fit)
    dubbing, timings = audio.merge_tts_audio(draft, tts, tmp_path)
    result = json.loads(timings.read_text(encoding="utf-8"))["translation"]
    assert len(received) == len(result) == len(rows)
    assert any(maximum < raw for raw, maximum in received)
    assert result[-1]["actual_end_time"] == round(sf.info(dubbing).duration * 1000)
    assert result[-1]["actual_end_time"] <= 4400
    for original, aligned in zip(rows, result, strict=True):
        assert 0 <= aligned["actual_start_time"] - original["start_time"] <= audio.MAX_LAG_MS
        assert aligned["actual_end_time"] <= original["end_time"] + audio.MAX_LAG_MS
    assert all(a["actual_end_time"] <= b["actual_start_time"] for a, b in zip(result, result[1:]))
    assert ffmpeg._find_or_generate_srt(tmp_path, timings) == srt
    assert ffmpeg._srt_time(result[-1]["actual_end_time"]) in srt.read_text(encoding="utf-8")
    assert "旧字幕" not in srt.read_text(encoding="utf-8")


@pytest.mark.parametrize("first_ms, action", [(3060, "extreme_tempo"), (15000, "skipped")])
def test_extreme_tempo_before_skipping_and_next_line_keeps_its_audio(monkeypatch, tmp_path, first_ms, action):
    tts = tmp_path / "tts"
    tts.mkdir()
    source = tmp_path / "source.mp4"
    source.touch()
    rate = 8000
    sf.write(tts / "0001.wav", np.full(first_ms * 8, 0.25, dtype=np.float32), rate)
    sf.write(tts / "0002.wav", np.full(rate // 2, -0.5, dtype=np.float32), rate)
    draft = tmp_path / "translation.zh.json"
    rows = [{"start_time": 0, "end_time": 100, "dst": "拥挤的句子"},
            {"start_time": 1500, "end_time": 2000, "dst": "后面的句子"}]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 3.0)
    with pytest.raises(audio._AlignmentError):
        audio._alignment_windows(rows, [first_ms * 8, rate // 2], rate, 23200,
                                 audio.RECOVERY_LEAD_MS, audio.PLANNING_TEMPO, tail_freeze_ms=3000)
    dub, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    timeline = json.loads(timings.read_text(encoding="utf-8"))
    first, second = timeline["translation"]
    anomaly, = timeline["anomalies"]
    assert anomaly == {"sentence": 1, "start_time": 0, "end_time": 100, "action": action,
                       **({"tempo": first["tempo"]} if action == "extreme_tempo" else {})}
    assert second["actual_start_time"] == 1500
    samples, _ = sf.read(dub)
    assert np.allclose(samples[12000:], -0.5)
    subtitle = ffmpeg.write_srt(timings, tmp_path).read_text(encoding="utf-8")
    assert "后面的句子" in subtitle
    if action == "skipped":
        assert first["dubbing_skipped"] and not samples[:12000].any()
        assert "拥挤的句子" not in subtitle
    else:
        assert audio.PLANNING_TEMPO < first["tempo"] <= audio.MAX_TEMPO
        assert samples[:8800].any() and "拥挤的句子" in subtitle


def test_encoder_error_preserves_cached_dubbing(monkeypatch, tmp_path):
    tts = tmp_path / "tts"
    tts.mkdir()
    sf.write(tts / "0001.wav", np.full(16000, 0.25), 8000)
    source = tmp_path / "source.mp4"
    source.touch()
    draft = tmp_path / "translation.zh.json"
    draft.write_text(json.dumps({"translation": [{"start_time": 0, "end_time": 100}]}), encoding="utf-8")
    old = tmp_path / "tmp" / "audio_dubbing.wav"
    old.parent.mkdir()
    old.write_bytes(b"previous audio")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 1.0)

    def fail_encoding(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(audio.subprocess, "run", fail_encoding)
    with pytest.raises(subprocess.CalledProcessError):
        audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    assert old.read_bytes() == b"previous audio"
    assert not (tmp_path / "metadata" / "timings.json").exists()


def test_skips_only_after_filter_exhausts_full_window_at_max_tempo(monkeypatch, tmp_path):
    rate = 8000
    sf.write(tmp_path / "0001.wav", np.full(rate * 2, 0.25), rate)
    sf.write(tmp_path / "0002.wav", np.full(rate // 2, -0.5), rate)
    source = tmp_path / "source.mp4"
    source.touch()
    draft = tmp_path / "translation.zh.json"
    rows = [{"start_time": 0, "end_time": 700, "dst": "第一句"},
            {"start_time": 2000, "end_time": 2500, "dst": "第二句"}]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 3.0)
    tempos = []

    def oversized_output(command, **kwargs):
        filters = command[command.index("-af") + 1].split(",")
        tempos.append(np.prod([float(f.removeprefix("atempo=")) for f in filters]))
        return subprocess.CompletedProcess(command, 0, stdout=np.zeros(2 * rate, dtype="<f4").tobytes())

    monkeypatch.setattr(audio.subprocess, "run", oversized_output)
    dub, timings = audio.merge_tts_audio(draft, tmp_path, tmp_path, video_file=source)
    timeline = json.loads(timings.read_text(encoding="utf-8"))
    # 首选窗口和完整窗口都必须真正试过极限语速。
    assert sum(np.isclose(tempos, audio.MAX_TEMPO)) == 2
    assert timeline["anomalies"] == [{"sentence": 1, "start_time": 0, "end_time": 700, "action": "skipped"}]
    assert timeline["translation"][1]["actual_start_time"] == 2000
    samples, _ = sf.read(dub)
    assert not samples[:2 * rate].any()
    assert np.allclose(samples[2 * rate:], -0.5)



def test_short_tail_borrows_from_previous_lines_and_preserves_video_end(monkeypatch, tmp_path):
    tts = tmp_path / "tts"
    tts.mkdir()
    source = tmp_path / "source.mp4"
    source.touch()
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 120, "end_time": 1612, "dst": "那么，我们下期再见。"},
        {"start_time": 1663, "end_time": 1980, "dst": "回见！"},
        {"start_time": 1980, "end_time": 2313, "dst": "再见！"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    rate = 8000
    for index, duration in enumerate((1995, 960, 644), start=1):
        sf.write(tts / f"{index:04d}.wav", np.full(duration * 8, 0.25, dtype=np.float32), rate)
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 2.3)
    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    timing = json.loads(timings.read_text(encoding="utf-8"))
    assert timing["tail_freeze_ms"] == 0
    aligned = timing["translation"]
    assert [row["dst"] for row in aligned] == [row["dst"] for row in rows]
    assert all(a["actual_end_time"] <= b["actual_start_time"] for a, b in zip(aligned, aligned[1:]))
    assert all(0 < row["actual_end_time"] - row["actual_start_time"] for row in aligned)
    for original, result in zip(rows, aligned, strict=True):
        assert -audio.RECOVERY_LEAD_MS <= result["actual_start_time"] - original["start_time"] <= audio.MAX_LAG_MS
    assert aligned[1]["actual_start_time"] < rows[1]["start_time"]
    assert aligned[2]["actual_end_time"] <= 2200



def test_following_line_recovers_a_small_delay_at_preferred_tempo(monkeypatch, tmp_path):
    tts = tmp_path / "tts"
    tts.mkdir()
    source = tmp_path / "source.mp4"
    source.touch()
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 0, "end_time": 500, "dst": "第一句"},
        {"start_time": 500, "end_time": 1500, "dst": "第二句"},
        {"start_time": 1500, "end_time": 2200, "dst": "第三句"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    rate = 8000
    for index, duration in enumerate((1000, 900, 500), start=1):
        sf.write(tts / f"{index:04d}.wav", np.full(duration * 8, 0.25, dtype=np.float32), rate)
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 2.4)
    monkeypatch.setattr(audio, "_fit_clip", lambda clip, _, __, frames: (clip[:frames], len(clip) / frames))
    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    aligned = json.loads(timings.read_text(encoding="utf-8"))["translation"]
    assert aligned[1]["actual_start_time"] > rows[1]["start_time"]
    assert aligned[1]["actual_end_time"] <= rows[1]["end_time"]
    assert aligned[2]["actual_start_time"] == rows[2]["start_time"]


def _tone(duration_ms: int, rate: int = 8000, freq: float = 320.0) -> np.ndarray:
    """生成稳定正弦语音测试波形，确保 ffmpeg atempo 输出长度贴合预期。"""
    t = np.arange(round(duration_ms * rate / 1000), dtype=np.float32) / rate
    return (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_contiguous_short_sentence_stretches_gently_and_pulls_next_line(monkeypatch, tmp_path):
    """原音频无停顿的紧邻句：前句轻微拉长 + 后句适度前移，消除突兀空拍。"""
    tts = tmp_path / "tts"
    tts.mkdir()
    source = tmp_path / "source.mp4"
    source.touch()
    rate = 8000
    sf.write(tts / "0001.wav", _tone(1800, rate), rate)
    sf.write(tts / "0002.wav", _tone(1800, rate), rate)
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 0, "end_time": 2500, "dst": "前半句"},
        {"start_time": 2500, "end_time": 4500, "dst": "后半句"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 5.0)

    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    timeline = json.loads(timings.read_text(encoding="utf-8"))
    first, second = timeline["translation"]

    assert timeline["anomalies"] == []
    assert audio.MIN_STRETCH_TEMPO <= first["tempo"] < 1.0
    assert first["actual_end_time"] > 1950
    assert second["actual_start_time"] < 2500
    assert 2500 - second["actual_start_time"] <= audio.CONTIGUOUS_LEAD_MS
    # 句间空隙应被压缩到自然换气范围，而非原本约 700ms 的生硬静音。
    assert 0 <= second["actual_start_time"] - first["actual_end_time"] <= audio.BRIDGE_GAP_MS + 15


def test_contiguous_small_gap_resolved_by_stretch_alone_without_shifting_next(monkeypatch, tmp_path):
    """较小的句间空隙仅靠前句微幅拉长即可闭合，后句保持在原起点。"""
    tts = tmp_path / "tts"
    tts.mkdir()
    source = tmp_path / "source.mp4"
    source.touch()
    rate = 8000
    sf.write(tts / "0001.wav", _tone(2000, rate), rate)
    sf.write(tts / "0002.wav", _tone(1600, rate), rate)
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 0, "end_time": 2200, "dst": "第一句"},
        {"start_time": 2200, "end_time": 4000, "dst": "第二句"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 4.5)

    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    first, second = json.loads(timings.read_text(encoding="utf-8"))["translation"]

    assert audio.MIN_STRETCH_TEMPO < first["tempo"] < 1.0
    assert abs(second["actual_start_time"] - 2200) <= 50
    assert 0 <= second["actual_start_time"] - first["actual_end_time"] <= audio.BRIDGE_GAP_MS + 20


def test_vocals_real_pause_prevents_bridging_even_when_padded_timestamps_are_close(monkeypatch, tmp_path):
    """原片人声在边界存在真实停顿时，即使 asr_fixed 扩充后时间戳很近也不应拉长或前移。"""
    tts = tmp_path / "tts"
    media = tmp_path / "media"
    tts.mkdir()
    media.mkdir()
    source = media / "video_source.mp4"
    source.touch()
    rate = 8000
    # 0~1000ms 有声，1000~1500ms 真实停顿（500ms 静音），1500~3000ms 有声。
    vocals = np.concatenate([_tone(1000, rate), np.zeros(4000, dtype=np.float32), _tone(1500, rate)])
    sf.write(media / "audio_vocals.wav", vocals, rate)
    sf.write(tts / "0001.wav", _tone(900, rate), rate)
    sf.write(tts / "0002.wav", _tone(1200, rate), rate)
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 0, "end_time": 1300, "dst": "前一句"},
        {"start_time": 1400, "end_time": 3000, "dst": "停顿后的下一句"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 3.5)

    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    first, second = json.loads(timings.read_text(encoding="utf-8"))["translation"]

    assert first["tempo"] == 1.0
    assert second["actual_start_time"] == 1400


def test_vocals_continuous_speech_enables_bridging_and_avoids_compressing_next_line(monkeypatch, tmp_path):
    """原片人声连续无停顿时：前句拉长、后句前移，且后句能利用借来的空间保持原速。"""
    tts = tmp_path / "tts"
    media = tmp_path / "media"
    tts.mkdir()
    media.mkdir()
    source = media / "video_source.mp4"
    source.touch()
    rate = 8000
    # 全程连续人声无静音，模拟机械断句切在语流中间。
    sf.write(media / "audio_vocals.wav", _tone(6200, rate), rate)
    sf.write(tts / "0001.wav", _tone(2100, rate), rate)
    sf.write(tts / "0002.wav", _tone(3300, rate), rate)
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 0, "end_time": 3000, "dst": "前半句偏短"},
        {"start_time": 3000, "end_time": 6000, "dst": "后半句略长于原分配槽位"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 6.5)

    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    first, second = json.loads(timings.read_text(encoding="utf-8"))["translation"]

    assert audio.MIN_STRETCH_TEMPO <= first["tempo"] < 1.0
    assert second["actual_start_time"] < 3000
    assert 0 <= second["actual_start_time"] - first["actual_end_time"] <= audio.BRIDGE_GAP_MS + 15
    # 后句前移后获得足够空间，不再被不必要地加速压缩。
    assert second["tempo"] == 1.0


def test_joined_translation_distributes_extra_pause_at_complete_sentence_edges(monkeypatch, tmp_path):
    tts = tmp_path / "tts"
    tts.mkdir()
    source = tmp_path / "source.mp4"
    source.touch()
    rate = 8000
    for i, duration in enumerate((1400, 5000, 1000), 1):
        sf.write(tts / f"{i:04d}.wav", _tone(duration, rate), rate)
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 0, "end_time": 1600, "dst": "前一句"},
        {"start_time": 1600, "end_time": 9000, "dst": "接回的完整句", "dubbing_joined": True},
        {"start_time": 9000, "end_time": 10200, "dst": "后一句"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 10.6)
    monkeypatch.setattr(audio, "_detect_contiguous_boundaries", lambda *_: [False] * 3)

    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source)
    result = json.loads(timings.read_text(encoding="utf-8"))
    first, joined, last = result["translation"]
    assert result["anomalies"] == []
    assert audio.MIN_STRETCH_TEMPO <= joined["tempo"] < 1
    assert 400 <= joined["actual_start_time"] - first["actual_end_time"] <= 1600
    assert 250 <= last["actual_start_time"] - joined["actual_end_time"] <= 1600


def test_excess_pause_repair_respects_source_pause_and_keeps_following_waveform_fixed(monkeypatch, tmp_path):
    tts = tmp_path / "tts"
    tts.mkdir()
    rate = 8000
    for index, (duration, frequency) in enumerate(((1100, 300), (2000, 400), (1000, 600)), 1):
        sf.write(tts / f"{index:04d}.wav", _tone(duration, rate, frequency), rate)
    source = tmp_path / "source.mp4"
    source.touch()
    vocals = tmp_path / "vocals.wav"
    sf.write(vocals, np.concatenate([_tone(5700, rate), np.zeros(4000), _tone(2000, rate)]), rate)
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 0, "end_time": 1400, "dst": "前一句"},
        {"start_time": 1450, "end_time": 5900, "dst": "当前要拉长的句子"},
        {"start_time": 6100, "end_time": 7900, "dst": "固定起点的后句"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 8.5)
    with monkeypatch.context() as baseline:
        baseline.setattr(audio, "_reduce_excess_pauses", lambda *_: [])
        old_dub, old_timings = audio.merge_tts_audio(
            draft, tts, tmp_path / "baseline", video_file=source, vocals_file=vocals,
        )
    new_dub, new_timings = audio.merge_tts_audio(
        draft, tts, tmp_path / "adjusted", video_file=source, vocals_file=vocals,
    )
    before = json.loads(old_timings.read_text(encoding="utf-8"))
    after = json.loads(new_timings.read_text(encoding="utf-8"))
    assert after["anomalies"] == []
    assert [row["dst"] for row in after["translation"]] == [row["dst"] for row in rows]
    adjustment, = after["pause_adjustments"]
    assert adjustment["sentence"] == 2
    assert 480 <= adjustment["source_pause_ms"] <= 520
    assert 0 < adjustment["delay_ms"] <= audio.MAX_LAG_MS
    assert adjustment["added_voice_ms"] > 0
    assert adjustment["source_pause_ms"] <= adjustment["gap_after_ms"] < adjustment["gap_before_ms"]
    assert after["translation"][1]["tempo"] >= audio.MIN_STRETCH_TEMPO
    assert after["translation"][2] == before["translation"][2]
    anchor = round(after["translation"][2]["actual_start_time"] * rate / 1000)
    assert np.array_equal(sf.read(old_dub, dtype="int16")[0][anchor:], sf.read(new_dub, dtype="int16")[0][anchor:])


def test_excess_pause_repair_preserves_a_long_matching_source_pause(monkeypatch, tmp_path):
    tts = tmp_path / "tts"
    tts.mkdir()
    rate = 8000
    for index in (1, 2):
        sf.write(tts / f"{index:04d}.wav", _tone(1000, rate), rate)
    source = tmp_path / "source.mp4"
    source.touch()
    vocals = tmp_path / "vocals.wav"
    sf.write(vocals, np.concatenate([_tone(1000, rate), np.zeros(3 * rate), _tone(1000, rate)]), rate)
    draft = tmp_path / "translation.zh.json"
    draft.write_text(json.dumps({"translation": [
        {"start_time": 0, "end_time": 1000, "dst": "停顿前"},
        {"start_time": 4000, "end_time": 5000, "dst": "停顿后"},
    ]}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 5.5)

    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source, vocals_file=vocals)
    result = json.loads(timings.read_text(encoding="utf-8"))
    first, second = result["translation"]
    assert result["pause_adjustments"] == []
    assert second["actual_start_time"] - first["actual_end_time"] == 3000


def test_excess_mid_sentence_pause_stretches_following_clip_from_its_end(monkeypatch, tmp_path):
    tts = tmp_path / "tts"
    tts.mkdir()
    rate = 8000
    for index, duration in enumerate((1000, 2800, 1000), 1):
        sf.write(tts / f"{index:04d}.wav", _tone(duration, rate, 200 + 100 * index), rate)
    source = tmp_path / "source.mp4"
    source.touch()
    vocals = tmp_path / "vocals.wav"
    sf.write(vocals, _tone(9500, rate), rate)
    draft = tmp_path / "translation.zh.json"
    draft.write_text(json.dumps({"translation": [
        {"start_time": 0, "end_time": 5000, "src": "we want to see how", "dst": "我们想看看它", "speaker": "1"},
        {"start_time": 5000, "end_time": 8000, "src": "it performs.", "dst": "表现如何。", "speaker": "1"},
        {"start_time": 8000, "end_time": 9500, "src": "Next sentence.", "dst": "后面一句。", "speaker": "1"},
    ]}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 10)

    with monkeypatch.context() as baseline:
        baseline.setattr(audio, "_stretch_following_clip", lambda *_: 0)
        old_dub, old_timings = audio.merge_tts_audio(
            draft, tts, tmp_path / "baseline", video_file=source, vocals_file=vocals,
        )
    new_dub, new_timings = audio.merge_tts_audio(
        draft, tts, tmp_path / "adjusted", video_file=source, vocals_file=vocals,
    )
    before = json.loads(old_timings.read_text(encoding="utf-8"))["translation"]
    adjusted = json.loads(new_timings.read_text(encoding="utf-8"))
    after = adjusted["translation"]
    assert after[0] == before[0]
    assert after[1]["actual_start_time"] < before[1]["actual_start_time"]
    assert after[1]["actual_start_time"] >= 5000 - audio.FOLLOWING_STRETCH_LEAD_MS
    assert after[1]["actual_end_time"] == before[1]["actual_end_time"]
    assert audio.MIN_FOLLOWING_STRETCH_TEMPO <= after[1]["tempo"] < before[1]["tempo"]
    assert after[2] == before[2]
    assert adjusted["pause_adjustments"][0]["following_added_voice_ms"] > 0
    anchor = round(after[2]["actual_start_time"] * rate / 1000)
    assert np.array_equal(sf.read(old_dub, dtype="int16")[0][anchor:], sf.read(new_dub, dtype="int16")[0][anchor:])


def test_excess_pause_repair_does_not_delay_after_unfinished_mid_sentence(monkeypatch, tmp_path):
    """前一句停在未完结的半句处且原音频连贯时，二次停顿消减只能拉长语音，不得推迟续句撕裂前边界。"""
    tts = tmp_path / "tts"
    tts.mkdir()
    rate = 8000
    for index, duration in enumerate((1800, 1800, 1200), 1):
        sf.write(tts / f"{index:04d}.wav", _tone(duration, rate), rate)
    source = tmp_path / "source.mp4"
    source.touch()
    vocals = tmp_path / "vocals.wav"
    # 第 1→2 句间人声连续（90ms 极短空隙），第 2→3 句间有 500ms 停顿使第 2 句触发二次停顿修复。
    vocals_signal = np.concatenate([
        _tone(1800, rate), np.zeros(round(0.09 * rate), dtype=np.float32),
        _tone(3500, rate), np.zeros(round(0.50 * rate), dtype=np.float32),
        _tone(2000, rate),
    ])
    sf.write(vocals, vocals_signal, rate)
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 0, "end_time": 1850, "src": "shattering everyone which then", "dst": "击碎了所有敌人，而这又"},
        {"start_time": 1900, "end_time": 5400, "src": "also reset the cooldown of my stealth", "dst": "这也重置了我的潜行冷却。"},
        {"start_time": 5900, "end_time": 7500, "src": "Next sentence.", "dst": "下一句开始了。"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 8.0)

    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source, vocals_file=vocals)
    result = json.loads(timings.read_text(encoding="utf-8"))
    first, second, _ = result["translation"]

    assert result["anomalies"] == []
    assert any(adj["sentence"] == 2 and adj["delay_ms"] == 0 and adj["added_voice_ms"] > 0 for adj in result["pause_adjustments"])
    # 第 1→2 句必须保持紧贴衔接，不能被推迟出数百毫秒停顿。
    assert 0 <= second["actual_start_time"] - first["actual_end_time"] <= audio.BRIDGE_GAP_MS + 15


def test_mid_sentence_boundary_relaxes_vocal_pause_threshold_and_preserves_following_join(monkeypatch, tmp_path):
    """半句处略超 250ms 的人声气口应仍判为连贯，且前句已收尾时当前半句不抢跑拉宽后续半句空隙。"""
    tts = tmp_path / "tts"
    tts.mkdir()
    rate = 8000
    for index, duration in enumerate((1600, 2200, 1600), 1):
        sf.write(tts / f"{index:04d}.wav", _tone(duration, rate), rate)
    source = tmp_path / "source.mp4"
    source.touch()
    vocals = tmp_path / "vocals.wav"
    # 第 1→2 句间连续（完整句收尾），第 2→3 句间 310ms 气口（位于逗号/省略号半句处，<= 420ms）。
    vocals_signal = np.concatenate([
        _tone(2500, rate), _tone(2900, rate),
        np.zeros(round(0.31 * rate), dtype=np.float32),
        _tone(2200, rate),
    ])
    sf.write(vocals, vocals_signal, rate)
    draft = tmp_path / "translation.zh.json"
    rows = [
        {"start_time": 0, "end_time": 2500, "src": "repeat over and over again.", "dst": "一遍又一遍地重复同样的事。"},
        {"start_time": 2550, "end_time": 5400, "src": "once you try traps they just make.", "dst": "一旦试试陷阱，它们就特别……"},
        {"start_time": 5500, "end_time": 7500, "src": "sense there is no long stretch.", "dst": "合理，没有漫长的摸索过程。"},
    ]
    draft.write_text(json.dumps({"translation": rows}), encoding="utf-8")
    monkeypatch.setattr(audio, "probe_video_duration", lambda _: 8.0)

    _, timings = audio.merge_tts_audio(draft, tts, tmp_path, video_file=source, vocals_file=vocals)
    result = json.loads(timings.read_text(encoding="utf-8"))
    _, second, third = result["translation"]

    # 第 2→3 句应因 310ms <= 420ms 触发拉长 + 前移吸合，且第 2 句不抢跑，使半句衔接紧贴。
    assert audio.MIN_STRETCH_TEMPO <= second["tempo"] < 1.0
    assert third["actual_start_time"] < 5500
    assert 0 <= third["actual_start_time"] - second["actual_end_time"] <= audio.BRIDGE_GAP_MS + 35


def test_mid_sentence_break_detects_unpunctuated_zh_tail_despite_spurious_src_period():
    """原文被 ASR 误加伪句号、但中文译文无句末标点时，仍应判定为未完结半句。"""
    assert audio._is_mid_sentence_break({
        "src": "spark was changed so it can't be hitting over and over again in just.",
        "dst": "电球也以这种方式被改了，所以它不能",
    }) is True
    assert audio._is_mid_sentence_break({
        "src": "The same is true for spark.",
        "dst": "电球也是一样。",
    }) is False
