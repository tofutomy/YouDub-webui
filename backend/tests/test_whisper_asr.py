from __future__ import annotations

import json
import sys
from types import SimpleNamespace

from pydub import AudioSegment
from pydub.generators import Sine

from backend.app.adapters import whisper_asr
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
