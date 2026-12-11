import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from backend.app import pipeline
from backend.app.adapters import speaker_diarization
from backend.app.adapters._asr_resegment import apply_speaker_timeline
from backend.app.adapters.asr_sentence_fixer import fix_asr_sentences
from backend.app.adapters.audio import split_audio_by_translation
from backend.app.adapters.speaker_diarization import (
    SpeakerTimeline,
    SpeakerTurn,
    _filter_silent_chunks,
    _refine_cluster_labels,
    _turns_from_clusters,
    _turns_from_nemotron_segments,
    is_speaker_diarization_enabled,
    normalize_speaker_diarization_mode,
    read_speaker_timeline,
)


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


def test_filter_silent_chunks_drops_near_silent_vad_bleed_but_keeps_quiet_speech():
    # 构造 16kHz 测试人声：第 1 段为极弱底噪，后 3 段为正常人声。
    audio = np.zeros(16_000 * 4, dtype=np.float32)
    audio[0:16_000] = 0.001
    audio[16_000:] = 0.06
    chunks = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000)]
    assert _filter_silent_chunks(audio, chunks) == [(1000, 2000), (2000, 3000), (3000, 4000)]

    # 整段录音本身整体音量很低时，按相对比例放宽，不能把正常轻声人声全部误删。
    quiet_audio = np.full(16_000 * 2, 0.004, dtype=np.float32)
    quiet_chunks = [(0, 1000), (1000, 2000)]
    assert _filter_silent_chunks(quiet_audio, quiet_chunks) == quiet_chunks


def test_refine_cluster_labels_recovers_long_single_speaker_hdbscan_outliers_and_keeps_foreign():
    # 模拟长单人视频中 HDBSCAN 把连续 4 块（超过 2250ms）正常人声标为 -1，另夹杂 1 块异声。
    chunks = [(i * 750, i * 750 + 1500) for i in range(7)]
    labels = np.array([0, -1, -1, -1, -1, -1, 0])
    vectors = np.array([
        [1.0, 0.0],
        [0.95, 0.31],  # cos ≈ 0.95 -> 回收
        [0.85, 0.52],  # cos ≈ 0.85 -> 回收
        [0.75, 0.66],  # cos ≈ 0.75 -> 回收
        [0.80, 0.60],  # cos ≈ 0.80 -> 回收
        [0.10, 0.99],  # cos ≈ 0.10 -> 保留为 -1（异声/杂音）
        [1.0, 0.0],
    ], dtype=np.float32)

    refined = _refine_cluster_labels(labels, vectors)
    assert refined.tolist() == [0, 0, 0, 0, 0, -1, 0]
    turns = _turns_from_clusters(chunks, refined, vectors)
    assert [turn.speaker for turn in turns] == ["spk-01", None, "spk-01"]
    assert turns[1].candidate is None


def test_refine_cluster_labels_requires_margin_for_multi_speaker_and_demotes_single_chunk_noise():
    # 20 块以上：主说话人 0（16 块）、真实副说话人 1（2 块）、1 块孤立噪点簇 2、1 块模糊 -1。
    labels = np.array([0] * 16 + [1, 1, 2, -1, -1])
    vectors = np.array(
        [[1.0, 0.0, 0.0]] * 16
        + [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        + [[0.0, 0.0, 1.0]]          # 孤立 1 块杂音簇 2 -> 降级为 -1 且不回收
        + [[0.72, 0.69, 0.0]]        # 两边相似度接近（差值 < 0.12）-> 保持 -1
        + [[0.96, 0.28, 0.0]],       # 明显接近说话人 0 -> 回收为 0
        dtype=np.float32,
    )

    refined = _refine_cluster_labels(labels, vectors)
    assert refined.tolist() == [0] * 16 + [1, 1, -1, -1, 0]


def test_read_speaker_timeline_remains_compatible_with_v1_and_v2_cache(tmp_path):
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    cache = metadata / "speaker_diarization.json"
    for version in (1, 2):
        cache.write_text(
            json.dumps({
                "version": version,
                "turns": [{"start": 0, "end": 1000, "speaker": "spk-01"}],
                "voices": {"spk-01": "male"},
            }),
            encoding="utf-8",
        )
        timeline = read_speaker_timeline(tmp_path)
        assert timeline is not None
        assert len(timeline.turns) == 1
        assert timeline.turns[0].speaker == "spk-01"


def test_normalize_speaker_diarization_mode_handles_legacy_booleans_and_engines():
    assert normalize_speaker_diarization_mode(None) == "off"
    assert normalize_speaker_diarization_mode(False) == "off"
    assert normalize_speaker_diarization_mode(0) == "off"
    assert normalize_speaker_diarization_mode("off") == "off"
    assert is_speaker_diarization_enabled("off") is False

    assert normalize_speaker_diarization_mode(True) == "campplus"
    assert normalize_speaker_diarization_mode(1) == "campplus"
    assert normalize_speaker_diarization_mode("campplus") == "campplus"
    assert is_speaker_diarization_enabled("campplus") is True

    assert normalize_speaker_diarization_mode("nemotron3") == "nemotron3"
    assert normalize_speaker_diarization_mode("Nemotron-3") == "nemotron3"
    assert normalize_speaker_diarization_mode(2) == "nemotron3"
    assert is_speaker_diarization_enabled("nemotron3") is True


def test_turns_from_nemotron_segments_orders_renumbers_and_merges_tiny_gaps():
    segments = [
        {"start": 1000, "end": 2500, "speaker": 3},
        {"start": 2530, "end": 3400, "speaker": 3},  # 间隔 30ms <= 40ms，合并
        {"start": 3500, "end": 3530, "speaker": 1},  # 时长 30ms < 50ms，丢弃
        {"start": 3600, "end": 4800, "speaker": 1},
        {"start": 5000, "end": 6200, "speaker": 3},
    ]
    turns = _turns_from_nemotron_segments(segments, duration_ms=6000)
    assert turns == [
        SpeakerTurn(1000, 3400, "spk-01"),
        SpeakerTurn(3600, 4800, "spk-02"),
        SpeakerTurn(5000, 6000, "spk-01"),
    ]


@pytest.fixture
def nemotron_task(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "nemotron_diar_worker.py").write_text(
        """
import json
import os
from pathlib import Path
import subprocess
import sys
import time

runtime, _, output = map(Path, sys.argv[1:])
if (runtime / "hang").is_file():
    worker = "import os, sys, time; from pathlib import Path; Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(15)"
    child = subprocess.Popen([sys.executable, "-c", worker, str(runtime / "child.pid")])
    (runtime / "worker.pid").write_text(str(os.getpid()))
    time.sleep(15)
output.write_text(json.dumps({"segments": [{"start": 100, "end": 900, "speaker": 0}]}))
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(speaker_diarization, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(speaker_diarization, "_runtime", lambda: tmp_path)
    monkeypatch.setattr(speaker_diarization, "_nemotron_runtime", lambda: tmp_path)
    monkeypatch.setattr(speaker_diarization, "_nemotron_paths", lambda _: (sys.executable, tmp_path))
    monkeypatch.setattr(speaker_diarization, "_NEMOTRON_POLL_SECONDS", 0.05)
    vocals = tmp_path / "vocals.wav"
    sf.write(vocals, np.zeros(16000), 16000)
    session = tmp_path / "task"
    session.mkdir()
    return vocals, session


def test_nemotron_worker_completes_and_saves_timeline(nemotron_task):
    vocals, session = nemotron_task
    result = speaker_diarization.get_speaker_timeline(vocals, session, mode="nemotron3")
    assert result.turns == (SpeakerTurn(100, 900, "spk-01"),)
    assert read_speaker_timeline(session) == result


@pytest.mark.parametrize("stop_requested", [True, False])
def test_nemotron_stop_and_timeout_end_process_tree(nemotron_task, monkeypatch, stop_requested):
    psutil = pytest.importorskip("psutil")
    vocals, session = nemotron_task
    (vocals.parent / "hang").touch()
    worker_pid = vocals.parent / "worker.pid"
    child_pid = vocals.parent / "child.pid"
    monkeypatch.setattr(speaker_diarization, "_NEMOTRON_MIN_TIMEOUT_SECONDS", 5.0 if stop_requested else 2.0)
    monkeypatch.setattr(pipeline, "get_source_for_task", lambda _: SimpleNamespace(asr_language="en"))
    monkeypatch.setattr(
        pipeline.worker, "is_stop_requested",
        lambda _: stop_requested and child_pid.is_file() and child_pid.stat().st_size > 0,
    )
    runner = pipeline.PipelineRunner("nemotron-test")
    monkeypatch.setattr(runner, "stage_message", lambda *_: None)
    runner.artifacts.session = session
    runner.artifacts.vocals_file = vocals
    runner.artifacts.asr_file = session / "asr.json"
    runner.artifacts.asr_file.write_text('{"result":{"utterances":[]}}', encoding="utf-8")

    error_type = pipeline.PipelineStopped if stop_requested else RuntimeError
    message = pipeline.STOPPED_MESSAGE if stop_requested else "Nemotron-3 分人推理超时"
    with pytest.raises(error_type, match=message):
        runner._asr_fix({"speaker_diarization": "nemotron3"})

    for marker in (worker_pid, child_pid):
        pid = int(marker.read_text(encoding="utf-8"))
        try:
            process = psutil.Process(pid)
            assert process.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            pass
    assert read_speaker_timeline(session) is None
