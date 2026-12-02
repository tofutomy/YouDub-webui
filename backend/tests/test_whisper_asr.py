from __future__ import annotations

import json
import sys

import pytest
from types import SimpleNamespace

from pydub import AudioSegment
from pydub.generators import Sine

from backend.app.adapters import ark_asr, whisper_asr
from backend.app.adapters.youtube_assets import CAPTION, CAPTION_INFO, Cue


def test_load_model_removes_corrupt_cache_and_retries(monkeypatch, tmp_path):
    calls = {"count": 0}
    model = object()
    cache_file = tmp_path / "tiny.pt"
    cache_file.write_bytes(b"bad")

    def load_model(name, device, download_root=None):
        calls["count"] += 1
        assert name == "tiny"
        assert device == "cpu"
        assert download_root == str(tmp_path)
        if calls["count"] == 1:
            raise RuntimeError("SHA256 checksum does not match")
        return model

    fake_whisper = SimpleNamespace(_MODELS={"tiny": "https://example.com/tiny.pt"}, load_model=load_model)
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    monkeypatch.setenv("WHISPER_MODEL", "tiny")
    monkeypatch.setenv("WHISPER_DOWNLOAD_ROOT", str(tmp_path))
    monkeypatch.setattr(whisper_asr, "_MODEL", None)
    monkeypatch.setattr(whisper_asr, "resolve_device", lambda component: SimpleNamespace(selected="cpu"))

    assert whisper_asr._load_model() is model
    assert calls["count"] == 2
    assert not cache_file.exists()


def test_recognize_speech_recovers_an_abandoned_whisper_window(monkeypatch, tmp_path):
    monkeypatch.setattr(ark_asr, "_vad_segments", lambda path: [])
    original = [
        {"seek": 0, "start": 1.0, "end": 5.4, "text": " First scene."},
        {"seek": 3000, "start": 30.0, "end": 32.0, "text": " Next window."},
    ]
    recovery = {
        "seek": 540, "start": 7.6, "end": 11.2, "text": " This is the introduction.",
        "avg_logprob": -0.2, "no_speech_prob": 0.05,
        "words": [{"word": w, "start": t, "end": t + 0.2}
                  for w, t in zip(("This", "is", "the", "introduction."), (7.6, 7.9, 8.1, 8.4))],
    }

    def transcribe(path, **args):
        if "clip_timestamps" not in args:
            return {"text": "First scene. Next window.", "segments": original}
        assert args["clip_timestamps"] == [5.4, 30.0]
        assert args["condition_on_previous_text"] is False
        return {"segments": [recovery, {**recovery, "start": 20, "end": 22, "avg_logprob": -1.4},
                             {**recovery, "start": 29.8, "end": 31.1}]}

    monkeypatch.setattr(whisper_asr, "_load_model", lambda: SimpleNamespace(transcribe=transcribe))
    audio = tmp_path / "test.wav"
    Sine(220).to_audio_segment(duration=33000, volume=-22).export(audio, format="wav")
    output = whisper_asr.recognize_speech(audio, tmp_path, language="en")
    payload = json.loads(output.read_text(encoding="utf-8"))

    raw = json.loads((output.parent / "asr.raw.whisper.json").read_text(encoding="utf-8"))
    assert raw == {"text": "First scene. Next window.", "segments": original}
    assert payload["result"]["text"] == "First scene. This is the introduction. Next window."
    assert [row["start_time"] for row in payload["result"]["utterances"]] == [1000, 7600, 30000]
    assert payload["result"]["utterances"][1]["words"][0]["start_time"] == 7600
    assert payload["whisper_gap_recovery"] == [{"start_time": 5400, "end_time": 30000, "added_segments": 1}]


def test_whisper_window_recovery_skips_silent_intervals():
    audio = AudioSegment.silent(duration=33000)
    segments = [
        {"seek": 0, "start": 1.0, "end": 5.4, "text": " First scene."},
        {"seek": 3000, "start": 30.0, "end": 32.0, "text": " Next scene."},
    ]
    # 没有声信号时，不应尝试模型调用。
    merged, report = whisper_asr._recover_window_gaps(SimpleNamespace(), None, audio, segments, "en")
    assert merged == segments
    assert report == []


def test_whisper_recovers_ten_second_gap_using_original_captions(monkeypatch, tmp_path):
    original = [
        {"seek": 0, "start": 0, "end": 2, "text": " Opening."},
        {"seek": 1000, "start": 12, "end": 14, "text": " Next."},
    ]
    supplemental = {
        "start": 3.5, "end": 5.5, "text": " Here is my introduction.",
        "avg_logprob": -0.2, "no_speech_prob": 0.05, "words": [
            {"word": word, "start": t, "end": t + 0.2}
            for word, t in zip(("Here", "is", "my", "introduction."), (3.5, 3.8, 4.0, 4.2))
        ],
    }

    def transcribe(path, **options):
        if "clip_timestamps" not in options:
            return {"text": "Opening. Next.", "segments": original}
        assert options["clip_timestamps"] == [2.0, 12.0]
        return {"segments": [supplemental]}

    monkeypatch.setattr(whisper_asr, "_load_model", lambda: SimpleNamespace(transcribe=transcribe))
    audio = tmp_path / "source.wav"
    Sine(220).to_audio_segment(duration=14000, volume=-22).export(audio, format="wav")
    (tmp_path / "metadata").mkdir()
    (tmp_path / CAPTION_INFO).write_text('{"kind":"automatic","language":"en"}', encoding="utf-8")
    (tmp_path / CAPTION).write_text(
        "WEBVTT\n\n00:00:03.500 --> 00:00:05.600\nHere is my introduction.\n", encoding="utf-8",
    )

    result = json.loads(whisper_asr.recognize_speech(audio, tmp_path, language="en").read_text(encoding="utf-8"))

    assert [x["start_time"] for x in result["result"]["utterances"]] == [0, 3500, 12000]
    assert result["whisper_gap_recovery"] == [{"start_time": 2000, "end_time": 12000, "added_segments": 1}]


def test_whisper_ignores_lingering_caption_and_music_in_gap():
    audio = Sine(220).to_audio_segment(duration=33000, volume=-22)
    segments = [
        {"seek": 0, "start": 0.4, "end": 7.2, "text": " Opening scene."},
        {"seek": 3000, "start": 30, "end": 33, "text": " Next scene."},
    ]
    cues = [Cue(1200, 29900, "Opening scene."), Cue(12000, 28000, "[Music]"), Cue(30200, 33000, "Next scene.")]

    merged, report = whisper_asr._recover_window_gaps(SimpleNamespace(), None, audio, segments, "en", cues=cues)

    assert merged == segments
    assert report == []


def _caption_recovery_fixture(tmp_path, monkeypatch, *, can_recover):
    from backend.app.adapters import parakeet_asr, whisper_caption_recovery

    words = "welcome everyone today we explain how the sanctuary map and its vault can improve the value of boss rushing while keeping every run fast".split()
    restored_start = 20.2
    tokens = [
        {"word": " " + word, "start": restored_start + i * 0.6 - 18.8,
         "end": restored_start + i * 0.6 - 18.8 + 0.25}
        for i, word in enumerate(words)
    ]
    restored = {"start": tokens[0]["start"], "end": tokens[-1]["end"],
                "text": " " + " ".join(words), "words": tokens}
    original = [
        {"start": 5.0, "end": 5.8, "text": " Thank you."},
        {"start": 22.0, "end": 23.0, "text": " Good evening."},
        {"start": 30.0, "end": 31.0, "text": " See you soon."},
        {"start": 44.0, "end": 45.0, "text": " Keep this intact."},
    ]

    def transcribe(audio, **options):
        if "clip_timestamps" in options:
            return {"segments": []}
        if isinstance(audio, str):
            assert options["condition_on_previous_text"] is True
            return {"segments": original}
        assert options["condition_on_previous_text"] is False
        assert len(audio) < 30 * 16000
        return {"segments": [restored] if can_recover else []}

    monkeypatch.setenv("WHISPER_MODEL", "large-v3-turbo")
    monkeypatch.setattr(whisper_asr, "_load_model", lambda: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(parakeet_asr, "_recognizer", object)
    monkeypatch.setattr(whisper_caption_recovery, "_parakeet", lambda recognizer, audio: [])
    audio = tmp_path / "source.wav"
    with Sine(220).to_audio_segment(duration=50000, volume=-22).export(audio, format="wav"):
        pass
    (tmp_path / "metadata").mkdir()
    (tmp_path / CAPTION_INFO).write_text('{"kind":"automatic","language":"en"}', encoding="utf-8")
    (tmp_path / CAPTION).write_text(
        "WEBVTT\n\n00:00:02.000 --> 00:00:04.990\n[music]\n\n00:00:05.000 --> 00:00:10.000\n[music]\n\n"
        f"00:00:20.000 --> 00:00:39.900\n{' '.join(words)}\n\n"
        "00:00:43.900 --> 00:00:45.100\nKeep this intact.\n", encoding="utf-8",
    )
    return audio, " ".join(words)


def test_whisper_replaces_mismatched_speech_and_removes_false_music_caption(tmp_path, monkeypatch):
    audio, text = _caption_recovery_fixture(tmp_path, monkeypatch, can_recover=True)
    output = whisper_asr.recognize_speech(audio, tmp_path, "en")
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["result"]["text"] == text + " Keep this intact."
    recovered, untouched = payload["result"]["utterances"]
    assert recovered["words"][0]["start_time"] == 20200
    assert untouched["start_time"] == 44000
    assert [(row["action"], row["reason"]) for row in payload["whisper_caption_recovery"]] == [
        ("replaced", "caption_mismatch"), ("removed", "music_caption"),
    ]


def test_whisper_holds_severe_unresolved_caption_mismatch(tmp_path, monkeypatch):
    audio, _ = _caption_recovery_fixture(tmp_path, monkeypatch, can_recover=False)
    with pytest.raises(RuntimeError, match=r"ASR 待复核：20.00–40.00 秒"):
        whisper_asr.recognize_speech(audio, tmp_path, "en")
    assert not (tmp_path / "metadata" / "asr.json").exists()
    report = json.loads((tmp_path / "metadata" / "whisper_caption_recovery.json").read_text(encoding="utf-8"))
    assert report[0]["action"] == "review_required"


def test_whisper_uses_voice_detection_without_captions(monkeypatch):
    monkeypatch.setattr(ark_asr, "_vad_segments", lambda path: [(4000, 6000), (9000, 21000)])
    audio = Sine(220).to_audio_segment(duration=30000, volume=-22)
    segments = [{"start": 1.0, "end": 7.5, "text": " Intro."},
                {"start": 25.0, "end": 27.0, "text": " Ending."}]
    assert whisper_asr._uncovered_voice("audio.wav", audio, segments, []) == [(9000, 21000)]


def test_whisper_speech_clip_timestamps_skips_long_silent_music_gaps():
    """超过 6 秒的纯无人声/静音段应被跳过，两侧保留 1 秒安全边；短停顿不断开。"""
    silent_12s = AudioSegment.silent(duration=12000)
    speech_8s = Sine(220).to_audio_segment(duration=8000, volume=-22)
    short_gap_3s = AudioSegment.silent(duration=3000)
    speech_6s = Sine(220).to_audio_segment(duration=6000, volume=-22)
    silent_10s = AudioSegment.silent(duration=10000)
    speech_5s = Sine(220).to_audio_segment(duration=5000, volume=-22)
    # 0-12s 静音, 12-20s 人声, 20-23s 短停顿(不切), 23-29s 人声, 29-39s 静音, 39-44s 人声
    audio = silent_12s + speech_8s + short_gap_3s + speech_6s + silent_10s + speech_5s

    clips = whisper_asr._speech_clip_timestamps(audio)
    assert clips is not None
    assert len(clips) == 4
    # 第一宏区间覆盖 12-29s（含两侧 1s 余量）
    assert 10.5 <= clips[0] <= 11.5
    assert 29.5 <= clips[1] <= 30.5
    # 第二宏区间覆盖 39-44s（含两侧 1s 余量）
    assert 37.5 <= clips[2] <= 38.5
    assert 43.5 <= clips[3] <= 44.0


def test_whisper_speech_clip_timestamps_returns_none_for_continuous_speech():
    """没有大段无人声空档时返回 None，保持原生整段解码。"""
    audio = (
        Sine(220).to_audio_segment(duration=10000, volume=-22)
        + AudioSegment.silent(duration=3000)
        + Sine(220).to_audio_segment(duration=10000, volume=-22)
    )
    assert whisper_asr._speech_clip_timestamps(audio) is None


def test_whisper_primary_transcribe_enables_anti_hallucination_options(monkeypatch, tmp_path):
    """主解码应开启防幻觉参数，并在存在大段静音时传入宏语音区间 clip_timestamps。"""
    captured = {}

    def transcribe(path, **kwargs):
        captured.update(kwargs)
        return {
            "text": "Hello world.",
            "segments": [{"seek": 0, "start": 12.2, "end": 14.0, "text": " Hello world."}],
        }

    monkeypatch.setattr(whisper_asr, "_load_model", lambda: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(ark_asr, "_vad_segments", lambda path: [])
    audio = AudioSegment.silent(duration=12000) + Sine(220).to_audio_segment(duration=6000, volume=-22)
    wav = tmp_path / "vocals.wav"
    audio.export(wav, format="wav")

    whisper_asr.recognize_speech(wav, tmp_path, language="en")
    assert captured["condition_on_previous_text"] is False
    assert captured["hallucination_silence_threshold"] == 2.0
    assert "clip_timestamps" in captured
    assert len(captured["clip_timestamps"]) == 2
    assert captured["clip_timestamps"][0] >= 10.5
