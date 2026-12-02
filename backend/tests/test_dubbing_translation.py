from __future__ import annotations

import json

from pydub import AudioSegment
from pydub.generators import Sine

from backend.app.adapters.dubbing_translation import (
    dubbing_segment_dir, get_dubbing_translation, prepare_dubbing_translation,
)


def _row(src, dst, start, end, speaker="1"):
    return {
        "src": src, "dst": dst, "start_time": start, "end_time": end,
        "src_lang": "en", "dst_lang": "zh", "speaker": speaker,
    }


def _write_payload(path, rows):
    path.write_text(json.dumps({"translation": rows}, ensure_ascii=False), encoding="utf-8")


def test_dubbing_joins_incomplete_phrases_and_moves_following_clause(tmp_path):
    rows = [
        _row("that wasn't really", "那其实并不太……", 0, 1000),
        _row("enough to help", "足以帮我们。", 1000, 2000),
        _row("Warcry is strong. And we're also getting", "战吼很强。而且我们还会获得", 2000, 4000),
        _row("21% increased block chance. So having more block chance",
             "还有格挡几率提高 21%。所以，更多格挡几率", 4000, 6000),
        _row("is going to make this viable. Then more changes",
             "会让这面盾变得可用。接下来还有更多改动。", 6000, 8000),
    ]
    base = tmp_path / "translation.zh.json"
    _write_payload(base, rows)
    raw = {"result": {"utterances": [{"words": [
        {"text": token, "start_time": 6000 + i * 150}
        for i, token in enumerate("is going to make this viable. Then more changes".split())
    ]}]}}
    (tmp_path / "asr.json").write_text(json.dumps(raw), encoding="utf-8")
    vocals = tmp_path / "vocals.wav"
    Sine(220).to_audio_segment(duration=8000, volume=-20).export(vocals, format="wav")

    joined = prepare_dubbing_translation(base, vocals)
    assert get_dubbing_translation(base) == joined
    assert json.loads(base.read_text(encoding="utf-8"))["translation"] == rows
    payload = json.loads(joined.read_text(encoding="utf-8"))
    assert [(r["start_time"], r["end_time"], r["dst"]) for r in payload["translation"]] == [
        (0, 2000, "那其实并不足以帮我们。"),
        (2000, 6900, "战吼很强。此外，格挡几率提高 21%。所以，更多格挡几率会让这面盾变得可用。"),
        (6900, 8000, "接下来还有更多改动。"),
    ]
    assert payload["dubbing_joins"][1]["continued_in_row"] == 5
    old_cache = dubbing_segment_dir(tmp_path, joined, "tts")
    assert old_cache.parent == tmp_path / "segments" / "tts"

    rows[0]["dst"] = "那并不太……"
    _write_payload(base, rows)
    assert get_dubbing_translation(base) == base
    next_joined = prepare_dubbing_translation(base, vocals)
    assert dubbing_segment_dir(tmp_path, next_joined, "tts") != old_cache


def test_dubbing_keeps_boundaries_at_real_pause_or_speaker_change(tmp_path):
    base = tmp_path / "translation.zh.json"
    left = _row("that wasn't really", "那其实并不太……", 0, 1000)
    right = _row("enough to help", "足以帮我们。", 1000, 2000)
    _write_payload(base, [left, right])
    sound = Sine(220).to_audio_segment(duration=700, volume=-20)
    vocals = tmp_path / "vocals.wav"
    (sound + AudioSegment.silent(duration=600) + sound).export(vocals, format="wav")
    assert prepare_dubbing_translation(base, vocals) == base

    _write_payload(base, [left, {**right, "speaker": "2"}])
    Sine(220).to_audio_segment(duration=2000, volume=-20).export(vocals, format="wav")
    assert prepare_dubbing_translation(base, vocals) == base
