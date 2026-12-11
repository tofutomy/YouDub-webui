import json
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from backend.app.adapters._asr_resegment import apply_speaker_timeline
from backend.app.adapters.asr_sentence_fixer import fix_asr_sentences
from backend.app.adapters.audio import split_audio_by_translation
from backend.app.adapters.speaker_diarization import SpeakerTimeline, SpeakerTurn, _turns_from_clusters


def _three_word_utterance(texts):
    return {
        "text": " ".join(texts), "start_time": 100, "end_time": 1350,
        "words": [{"text": text, "start_time": start, "end_time": end} for text, start, end in
                  zip(texts, (100, 550, 1000), (480, 900, 1350))],
    }


def test_compatible_outlier_bridges_within_sentence_and_never_creates_speaker():
    turns = _turns_from_clusters(
        [(0, 200), (400, 1000), (850, 1450), (1300, 1900)],
        np.array([-1, 4, -1, 4]),
        np.array([[0.0, 1.0], [1.0, 0.0], [0.9, 0.1], [1.0, 0.0]]),
    )
    timeline = SpeakerTimeline(tuple(turns), {})
    assert [turn.speaker for turn in turns] == [None, "spk-01", None, "spk-01"]
    assert [turn.candidate for turn in turns] == [None, None, "spk-01", None]
    assert timeline.changes == []
    assert timeline.speaker_at(950, 1220) is None
    assert timeline.reference_bounds("spk-01", 500, 1800) == (500, 1800)

    timeline = SpeakerTimeline((
        SpeakerTurn(0, 500, "spk-01"), SpeakerTurn(500, 950, None, "spk-01"), SpeakerTurn(950, 1500, "spk-01"),
    ), {})
    row = _three_word_utterance(("automated", "Comet", "nuke."))
    assert apply_speaker_timeline([row], "en", timeline) == [{**row, "speaker": "spk-01"}]
    brief_pause = SimpleNamespace(pause_ms=lambda _left, _right: 500)
    assert apply_speaker_timeline([row], "en", timeline, pause_index=brief_pause) == [
        {**row, "speaker": "unknown-0"},
    ]

    reply = _three_word_utterance(("Ready?", "Yes.", "Continue."))
    assert [(r["text"], r["speaker"]) for r in apply_speaker_timeline([reply], "en", timeline)] == [
        ("Ready?", "spk-01"), ("Yes.", "unknown-0-1"), ("Continue.", "spk-01"),
    ]
    marked = apply_speaker_timeline([row], "en", timeline, turn_starts=[550])
    assert [(r["text"], r["speaker"]) for r in marked] == [
        ("automated", "spk-01"), ("Comet nuke.", "unknown-0-1"),
    ]
    same_voice = SpeakerTimeline((SpeakerTurn(0, 1500, "spk-01"),), {})
    caption_reply = apply_speaker_timeline([reply], "en", same_voice, turn_starts=[550])
    assert [(r["text"], r["speaker"]) for r in caption_reply] == [
        ("Ready?", "spk-01"), ("Yes. Continue.", "unknown-0-1"),
    ]


def test_confirmed_one_word_turn_and_unconfirmed_gap_between_speakers_keep_boundaries():
    row = _three_word_utterance(("For", "Yes.", "Sure."))
    timeline = SpeakerTimeline((
        SpeakerTurn(0, 500, "spk-01"), SpeakerTurn(500, 950, "spk-02"), SpeakerTurn(950, 1500, "spk-01"),
    ), {})
    assert [(r["text"], r["speaker"]) for r in apply_speaker_timeline([row], "en", timeline)] == [
        ("For", "spk-01"), ("Yes.", "spk-02"), ("Sure.", "spk-01"),
    ]

    turns = _turns_from_clusters(
        [(0, 500), (500, 950), (950, 1500)], np.array([0, -1, 2]),
        np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
    )
    timeline = SpeakerTimeline(tuple(turns), {})
    assert timeline.changes == [950]
    assert turns[1].candidate is None
    assert [(r["text"], r["speaker"]) for r in apply_speaker_timeline([row], "en", timeline)] == [
        ("For", "spk-01"), ("Yes.", "unknown-0-1"), ("Sure.", "spk-02"),
    ]


def test_acoustically_incompatible_outlier_stays_unknown_inside_a_single_source_sentence():
    turns = _turns_from_clusters(
        [(0, 500), (500, 950), (950, 1500)], np.array([0, -1, 0]),
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
    )
    timeline = SpeakerTimeline(tuple(turns), {})
    row = _three_word_utterance(("automated", "Comet", "nuke."))
    assert turns[1].candidate is None
    assert apply_speaker_timeline([row], "en", timeline) == [{**row, "speaker": "unknown-0"}]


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
