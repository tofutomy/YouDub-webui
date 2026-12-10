import json

import soundfile as sf

from backend.app.adapters._asr_resegment import apply_speaker_timeline
from backend.app.adapters.asr_sentence_fixer import fix_asr_sentences
from backend.app.adapters.audio import split_audio_by_translation
from backend.app.adapters.speaker_diarization import SpeakerTimeline, SpeakerTurn


def test_speaker_timeline_splits_word_aligned_turn_and_stops_short_merge(tmp_path):
    t = SpeakerTimeline((SpeakerTurn(0, 500, "spk-01"), SpeakerTurn(520, 1800, "spk-02")), {})
    combined = {
        "text": "Thanks. Thanks.", "start_time": 0, "end_time": 1050,
        "words": [
            {"text": "Thanks.", "start_time": 100, "end_time": 420},
            {"text": " Thanks.", "start_time": 550, "end_time": 920},
        ],
    }
    assert [r["speaker"] for r in apply_speaker_timeline([combined], "en", t)] == ["spk-01", "spk-02"]
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    source = metadata / "asr.json"
    source.write_text(json.dumps({"audio_info": {"duration": 2000}, "result": {"utterances": [combined]}}), encoding="utf-8")
    fixed = fix_asr_sentences(source, tmp_path, language="en", merge_short_sentences=True, speaker_timeline=t)
    rows = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]
    assert [(row["text"], row["speaker"]) for row in rows] == [("Thanks.", "spk-01"), ("Thanks.", "spk-02")]


def test_reference_padding_is_clamped_to_the_assigned_speaker(tmp_path):
    t = SpeakerTimeline((SpeakerTurn(0, 400, "spk-01"), SpeakerTurn(400, 1000, "spk-02")), {})
    source = tmp_path / "audio.wav"
    sf.write(source, [0.2] * 6400 + [-0.2] * 9600, 16000)
    translation = tmp_path / "translation.zh.json"
    translation.write_text(json.dumps({"translation": [
        {"start_time": 410, "end_time": 850, "speaker": "spk-02", "dst": "谢谢"},
    ]}), encoding="utf-8")
    clips = split_audio_by_translation(
        source, translation, tmp_path, enhance_dubbing_audio="off", speaker_timeline=t,
    )
    audio, _ = sf.read(clips / "0001.wav")
    assert audio.max() < 0


def test_word_closing_a_phrase_is_kept_when_speaker_change_is_slightly_early():
    timeline = SpeakerTimeline(
        (SpeakerTurn(0, 440, "spk-01"), SpeakerTurn(440, 1500, "spk-02")), {},
    )
    row = {
        "text": "Good for people. Okay.", "start_time": 0, "end_time": 1200,
        "words": [
            {"text": "Good", "start_time": 0, "end_time": 260},
            {"text": " for", "start_time": 260, "end_time": 425},
            {"text": " people.", "start_time": 425, "end_time": 790},
            {"text": " Okay.", "start_time": 885, "end_time": 1200},
        ],
    }
    assigned = apply_speaker_timeline([row], "en", timeline)
    assert [(part["text"], part["speaker"]) for part in assigned] == [
        ("Good for people.", "spk-01"), ("Okay.", "spk-02"),
    ]
