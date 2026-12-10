"""Tests for backend.app.adapters.ark_asr — VAD segmentation and text assembly."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import json
import pytest
import numpy as np
from pydub import AudioSegment

from backend.app.adapters.ark_asr import (
    _align_utterances,
    _build_bad_words_ids,
    _distribute_utterances,
    _split_text_to_sentences,
    _stitch_cross_chunk_utterances,
    _transcribe_chunk,
    _vad_segments,
)


# ---------------------------------------------------------------------------
# _vad_segments
# ---------------------------------------------------------------------------


class TestVadSegments:
    """Verify VAD segment parsing and splitting."""

    @patch("backend.app.adapters.ark_asr._load_vad_model")
    def test_empty_vad_result(self, mock_load: MagicMock) -> None:
        mock_vad = MagicMock()
        mock_vad.generate.return_value = []
        mock_load.return_value = mock_vad
        assert _vad_segments("test.wav") == []

    @patch("backend.app.adapters.ark_asr._load_vad_model")
    def test_basic_segments(self, mock_load: MagicMock) -> None:
        mock_vad = MagicMock()
        mock_vad.generate.return_value = [
            {"timestamp": [[0, 5000], [6000, 12000]]}
        ]
        mock_load.return_value = mock_vad
        result = _vad_segments("test.wav")
        assert result == [(0, 5000), (6000, 12000)]

    @patch("backend.app.adapters.ark_asr._load_vad_model")
    def test_split_long_segment(self, mock_load: MagicMock) -> None:
        """Segments > 30s should be split into ≤30s chunks."""
        mock_vad = MagicMock()
        mock_vad.generate.return_value = [
            {"timestamp": [[0, 70000]]}
        ]
        mock_load.return_value = mock_vad
        result = _vad_segments("test.wav")
        assert len(result) == 3
        assert result[0] == (0, 30000)
        assert result[1] == (30000, 60000)
        assert result[2] == (60000, 70000)

    @patch("backend.app.adapters.ark_asr._load_vad_model")
    def test_drop_short_segments(self, mock_load: MagicMock) -> None:
        """Segments < 200ms should be dropped as noise."""
        mock_vad = MagicMock()
        mock_vad.generate.return_value = [
            {"timestamp": [[0, 5000], [5100, 5200], [6000, 10000]]}
        ]
        mock_load.return_value = mock_vad
        result = _vad_segments("test.wav")
        assert result == [(0, 5000), (6000, 10000)]

    @patch("backend.app.adapters.ark_asr._load_vad_model")
    def test_invalid_timestamp_pairs(self, mock_load: MagicMock) -> None:
        """Malformed pairs should be skipped."""
        mock_vad = MagicMock()
        mock_vad.generate.return_value = [
            {"timestamp": [[5000, 1000], [6000, 12000], None]}
        ]
        mock_load.return_value = mock_vad
        result = _vad_segments("test.wav")
        assert result == [(6000, 12000)]


    @patch("backend.app.adapters.ark_asr._load_vad_model")
    def test_fsmn_value_coalesces_continuous_speech_before_next_pause(self, load):
        load.return_value.generate.return_value = [
            {"key": "vocals", "value": [[700, 3200], [3200, 6500], [6570, 8800], [10800, 12500]]},
        ]
        assert _vad_segments("test.wav", 13000) == [(700, 8800), (10800, 12500)]


    @patch("backend.app.adapters.ark_asr._load_vad_model")
    def test_long_span_does_not_leave_a_ten_millisecond_chunk(self, load):
        load.return_value.generate.return_value = [{"value": [[0, 30010]]}]
        assert _vad_segments("test.wav", 31000) == [(0, 29810), (29810, 30010)]


    @patch("backend.app.adapters.ark_asr._load_vad_model")
    def test_adjacent_thirty_second_spans_cut_at_quiet_audio(self, load):
        samples = np.full(60000, 1000, dtype="<i2")
        samples[29200:29500] = 0
        audio = AudioSegment(samples.tobytes(), frame_rate=1000, sample_width=2, channels=1)
        load.return_value.generate.return_value = [
            {"value": [[0, 30000], [30000, 60000]]},
        ]
        spans = _vad_segments("test.wav", 60000, audio=audio)
        assert 29260 <= spans[0][1] <= 29440
        assert spans[0][1] == spans[1][0]
        assert spans[-1][1] == 60000
        assert all(200 <= b - a <= 30000 for a, b in spans)

# ---------------------------------------------------------------------------
# _build_bad_words_ids
# ---------------------------------------------------------------------------


class TestBuildBadWordsIds:
    """Verify bad_words_ids construction from tokenizer special tokens."""

    def test_filters_special_tokens(self) -> None:
        tokenizer = MagicMock()
        tokenizer.eos_token_id = 2
        tokenizer.all_special_ids = [0, 1, 2, 3, 4]
        tokenizer.get_added_vocab.return_value = {
            "<|user|>": 10,
            "<|audio|>": 11,
        }
        result = _build_bad_words_ids(tokenizer)
        # EOS (2) should NOT be in bad_words_ids
        bad_ids = {ids[0] for ids in result}
        assert 2 not in bad_ids
        # Other special tokens should be filtered
        assert 0 in bad_ids
        assert 1 in bad_ids
        # Added vocab tokens should be filtered
        assert 10 in bad_ids
        assert 11 in bad_ids


# ---------------------------------------------------------------------------
# _transcribe_chunk
# ---------------------------------------------------------------------------


class TestTranscribeChunk:
    """Verify single-chunk transcription logic."""

    def test_returns_cleaned_text(self) -> None:
        model = MagicMock()
        processor = MagicMock()
        tokenizer = MagicMock()
        device = "cpu"
        dtype = None

        # Mock processor.apply_chat_template to return a mock dict
        mock_inputs = MagicMock()
        mock_inputs.to.return_value = mock_inputs
        mock_inputs.__contains__ = lambda self, k: k == "audios"
        mock_inputs.__getitem__ = lambda self, k: {"audios": MagicMock()}
        mock_inputs.__iter__ = lambda self: iter(["input_ids", "audios"])
        processor.apply_chat_template.return_value = mock_inputs

        # Mock tokenizer
        tokenizer.pad_token_id = 0
        tokenizer.eos_token_id = 2
        mock_output = MagicMock()
        mock_output.__getitem__ = lambda self, k: [100, 101]
        model.generate.return_value = mock_output
        mock_inputs.__getitem__ = lambda self, k: {"input_ids": MagicMock(shape=[0, 10]), "audios": MagicMock()}[k] if k in ("input_ids", "audios") else MagicMock()
        tokenizer.batch_decode.return_value = ["Hello world"]

        audio = np.zeros(16000, dtype=np.float32)
        result = _transcribe_chunk(
            audio, model, processor, tokenizer, [], device, dtype
        )
        assert result == "Hello world"

    def test_strips_prompt_echo(self) -> None:
        """The prompt echo should be stripped from the output."""
        model = MagicMock()
        processor = MagicMock()
        tokenizer = MagicMock()

        mock_inputs = MagicMock()
        mock_inputs.to.return_value = mock_inputs
        mock_inputs.__contains__ = lambda self, k: False
        mock_inputs.__getitem__ = lambda self, k: {"input_ids": MagicMock(shape=[0, 10])}[k]
        processor.apply_chat_template.return_value = mock_inputs

        tokenizer.pad_token_id = 0
        tokenizer.eos_token_id = 2
        model.generate.return_value = MagicMock(__getitem__=lambda s, k: [100, 101])
        tokenizer.batch_decode.return_value = [
            "Please transcribe this audio. Hello world"
        ]

        audio = np.zeros(16000, dtype=np.float32)
        result = _transcribe_chunk(
            audio, model, processor, tokenizer, [], "cpu", None
        )
        assert result == "Hello world"


# ---------------------------------------------------------------------------
# recognize_speech (integration mock)
# ---------------------------------------------------------------------------


class TestRecognizeSpeech:
    """Verify the full recognize_speech pipeline with mocked components."""

    @pytest.fixture(autouse=True)
    def _skip_real_aligner(self):
        with patch("backend.app.adapters.ark_asr._load_forced_aligner", return_value=None):
            yield

    @patch("backend.app.adapters.ark_asr._vad_segments")
    @patch("backend.app.adapters.ark_asr._load_model")
    @patch("backend.app.adapters.ark_asr._transcribe_chunk")
    @patch("backend.app.adapters.ark_asr._extract_segment")
    @patch("backend.app.adapters.ark_asr._build_bad_words_ids")
    @patch("backend.app.adapters.ark_asr.AudioSegment")
    def test_basic_pipeline(
        self,
        mock_audio_seg: MagicMock,
        mock_bad_words: MagicMock,
        mock_extract: MagicMock,
        mock_transcribe: MagicMock,
        mock_load: MagicMock,
        mock_vad: MagicMock,
        tmp_path: Path,
    ) -> None:
        from backend.app.adapters.ark_asr import recognize_speech

        # Setup mocks
        mock_vad.return_value = [(0, 5000), (6000, 10000)]
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([MagicMock(dtype=None)])
        mock_load.return_value = (mock_model, MagicMock(), MagicMock())
        mock_bad_words.return_value = []
        mock_extract.return_value = np.zeros(16000, dtype=np.float32)
        mock_transcribe.side_effect = ["Hello world.", "Goodbye world."]

        # Mock AudioSegment for duration
        mock_audio = MagicMock()
        mock_audio.__len__ = MagicMock(return_value=10000)
        mock_audio_seg.from_file.return_value = mock_audio

        # Create session dir
        session = tmp_path / "session"
        session.mkdir()
        vocals = tmp_path / "vocals.wav"
        vocals.touch()

        result = recognize_speech(vocals, session, "en")
        assert result.exists()

        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["audio_info"]["duration"] == 10000
        assert len(data["result"]["utterances"]) == 2
        assert data["result"]["utterances"][0]["text"] == "Hello world."
        assert data["result"]["utterances"][0]["start_time"] == 0
        assert data["result"]["utterances"][0]["end_time"] == 5000
        assert data["result"]["utterances"][1]["text"] == "Goodbye world."
        assert data["result"]["utterances"][1]["start_time"] == 6000
        assert data["result"]["utterances"][1]["end_time"] == 10000
        assert data["result"]["text"] == "Hello world. Goodbye world."

    @patch("backend.app.adapters.ark_asr._vad_segments")
    @patch("backend.app.adapters.ark_asr._load_model")
    @patch("backend.app.adapters.ark_asr._transcribe_chunk")
    @patch("backend.app.adapters.ark_asr._extract_segment")
    @patch("backend.app.adapters.ark_asr._build_bad_words_ids")
    @patch("backend.app.adapters.ark_asr.AudioSegment")
    def test_no_vad_segments_falls_back_to_full_audio(
        self,
        mock_audio_seg: MagicMock,
        mock_bad_words: MagicMock,
        mock_extract: MagicMock,
        mock_transcribe: MagicMock,
        mock_load: MagicMock,
        mock_vad: MagicMock,
        tmp_path: Path,
    ) -> None:
        """When VAD returns no segments, use the full audio as one chunk."""
        from backend.app.adapters.ark_asr import recognize_speech

        mock_vad.return_value = []
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([MagicMock(dtype=None)])
        mock_load.return_value = (mock_model, MagicMock(), MagicMock())
        mock_bad_words.return_value = []
        mock_extract.return_value = np.zeros(16000, dtype=np.float32)
        mock_transcribe.return_value = "Full audio text."

        mock_audio = MagicMock()
        mock_audio.__len__ = MagicMock(return_value=15000)
        mock_audio_seg.from_file.return_value = mock_audio

        session = tmp_path / "session"
        session.mkdir()
        vocals = tmp_path / "vocals.wav"
        vocals.touch()

        result = recognize_speech(vocals, session, "en")
        data = json.loads(result.read_text(encoding="utf-8"))
        assert len(data["result"]["utterances"]) == 1
        assert data["result"]["utterances"][0]["start_time"] == 0
        assert data["result"]["utterances"][0]["end_time"] == 15000


# ---------------------------------------------------------------------------
# _split_text_to_sentences
# ---------------------------------------------------------------------------


class TestSplitTextToSentences:
    """Verify sentence splitting by punctuation."""

    def test_empty_text(self) -> None:
        assert _split_text_to_sentences("") == []

    def test_single_sentence_no_punct(self) -> None:
        result = _split_text_to_sentences("hello world")
        assert result == ["hello world"]

    def test_two_english_sentences(self) -> None:
        result = _split_text_to_sentences("Hello world. Goodbye world.")
        assert result == ["Hello world.", "Goodbye world."]

    def test_multiple_punctuation_types(self) -> None:
        result = _split_text_to_sentences("Really? Yes! Of course.")
        assert result == ["Really?", "Yes!", "Of course."]

    def test_chinese_sentences(self) -> None:
        result = _split_text_to_sentences("你好世界。再见世界。")
        assert result == ["你好世界。", "再见世界。"]

    def test_mixed_language(self) -> None:
        result = _split_text_to_sentences("Hello你好。Bye再见.")
        assert len(result) == 2

    def test_trailing_no_punct(self) -> None:
        result = _split_text_to_sentences("First sentence. Last part")
        assert result == ["First sentence.", "Last part"]

    def test_preserves_single_sentence(self) -> None:
        """If only one sentence (even with punct), return as single item."""
        result = _split_text_to_sentences("One sentence only.")
        # One sentence with punct → still 1 item since split needs >1
        assert len(result) == 1
        assert result[0] == "One sentence only."


# ---------------------------------------------------------------------------
# _distribute_utterances
# ---------------------------------------------------------------------------


def test_ark_and_sentence_fixer_keep_a_fourteen_second_english_clause(tmp_path):
    import json

    from backend.app.adapters import ark_asr
    from backend.app.adapters.asr_sentence_fixer import fix_asr_sentences

    text = "but i mainly focused on testing some of these archetypes and how they seem to be doing in the upcoming release of the game."
    words = [
        {"text": word.rstrip("."), "start_time": i * 600, "end_time": (i + 1) * 600}
        for i, word in enumerate(text.split())
    ]
    mapped = ark_asr._map_words_to_text(words, text)
    rows = ark_asr._resegment_mapped_sentence(text, 0, len(text), mapped, "en")
    assert [row["text"] for row in rows] == [text]
    assert 13000 < rows[0]["end_time"] <= 15000

    metadata = tmp_path / "metadata"
    metadata.mkdir()
    source = metadata / "asr.json"
    rows[0]["words"] = ark_asr._strip_internal_word_fields(rows[0]["words"])
    source.write_text(json.dumps({"result": {"text": text, "utterances": rows}}), encoding="utf-8")
    fixed = fix_asr_sentences(source, tmp_path, asr_model="arkasr:test")
    result = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]
    assert [row["text"] for row in result] == [text]


class TestDistributeUtterances:
    """Verify timestamp distribution across split sentences."""

    def test_single_sentence_passthrough(self) -> None:
        result = _distribute_utterances("hello world", 0, 5000)
        assert len(result) == 1
        assert result[0]["text"] == "hello world"
        assert result[0]["start_time"] == 0
        assert result[0]["end_time"] == 5000
        assert result[0]["words"] == []

    def test_two_sentences_proportional(self) -> None:
        # "Hi." (3 chars) + "Hello world." (12 chars) = 15 chars
        result = _distribute_utterances("Hi. Hello world.", 0, 1500)
        assert len(result) == 2
        assert result[0]["text"] == "Hi."
        assert result[0]["start_time"] == 0
        # ~3/15 = 20% of 1500ms = 300ms
        assert result[0]["end_time"] == 300
        assert result[1]["text"] == "Hello world."
        assert result[1]["start_time"] == 300
        assert result[1]["end_time"] == 1500

    def test_three_sentences_cover_full_range(self) -> None:
        result = _distribute_utterances("A. B. C.", 1000, 4000)
        assert len(result) == 3
        assert result[0]["start_time"] == 1000
        assert result[-1]["end_time"] == 4000
        # 时间戳连续
        for i in range(len(result) - 1):
            assert result[i]["end_time"] == result[i + 1]["start_time"]

    def test_chinese_sentences(self) -> None:
        result = _distribute_utterances("你好。世界。", 0, 10000)
        assert len(result) == 2
        assert result[0]["text"] == "你好。"
        assert result[1]["text"] == "世界。"
        assert result[-1]["end_time"] == 10000


def test_word_alignment_moves_continuation_to_real_speech_time():
    aligner = MagicMock()
    aligner.align.return_value = [SimpleNamespace(items=[
        SimpleNamespace(text=text, start_time=a, end_time=b)
        for text, a, b in [("if", 9.2, 9.4), ("you", 9.4, 9.6), ("just", 9.6, 9.8),
                            ("pick", 9.8, 10.1), ("up", 10.1, 10.3), ("anything", 10.3, 10.7)]
    ])]
    audio = np.zeros(12 * 16000, dtype=np.float32)
    rows = _align_utterances(aligner, audio, "If you just pick up anything.", 140000, 152000, "en")
    assert [(u["text"], u["start_time"], u["end_time"]) for u in rows] == [
        ("If you just pick up anything.", 149200, 150700),
    ]


@patch("backend.app.adapters.ark_asr._load_vad_model")
def test_quiet_cut_finds_wider_silence_up_to_five_seconds_before_limit(load):
    """截断前 3.5 秒处的静音谷底也能被扩大后的找刀口窗口命中。"""
    samples = np.full(60000, 1000, dtype="<i2")
    samples[26300:26800] = 0
    audio = AudioSegment(samples.tobytes(), frame_rate=1000, sample_width=2, channels=1)
    load.return_value.generate.return_value = [
        {"value": [[0, 30000], [30000, 60000]]},
    ]
    spans = _vad_segments("test.wav", 60000, audio=audio)
    assert 26350 <= spans[0][1] <= 26750
    assert spans[0][1] == spans[1][0]


def test_align_splits_at_pause_and_shifts_conjunction_to_next_sentence():
    """停顿出现在连词后且两侧足够长时，切点前移至连词之前，且避开冠词后的短犹豫停顿。"""
    text = (
        "Your destructive link always breaks whenever it happens so "
        "mana siphoner is a belt problem for every aura bot."
    )
    # 构造词级时间：左段约 3.4s，"so" 后停顿 800ms，右段约 4.6s（其中 "a" 后停顿 960ms 应避开不拆）
    tokens = [
        ("your", 0.0, 0.4), ("destructive", 0.4, 0.9), ("link", 0.9, 1.3),
        ("always", 1.3, 1.7), ("breaks", 1.7, 2.2), ("whenever", 2.2, 2.7),
        ("it", 2.7, 2.9), ("happens", 2.9, 3.4),
        ("so", 3.45, 3.7),
        ("mana", 4.5, 4.9), ("siphoner", 4.9, 5.4), ("is", 5.4, 5.6),
        ("a", 5.6, 5.75),
        ("belt", 6.71, 7.1), ("problem", 7.1, 7.5), ("for", 7.5, 7.7),
        ("every", 7.7, 8.1), ("aura", 8.1, 8.4), ("bot", 8.4, 8.8),
    ]
    aligner = MagicMock()
    aligner.align.return_value = [SimpleNamespace(items=[
        SimpleNamespace(text=w, start_time=s, end_time=e) for w, s, e in tokens
    ])]
    audio = np.zeros(10 * 16000, dtype=np.float32)
    rows = _align_utterances(aligner, audio, text, 10000, 20000, "en")
    assert [r["text"] for r in rows] == [
        "Your destructive link always breaks whenever it happens",
        "so mana siphoner is a belt problem for every aura bot.",
    ]
    assert rows[0]["end_time"] == 13400
    assert rows[1]["start_time"] == 13450


def test_align_does_not_over_split_short_clauses_for_voice_clone_stability():
    """两侧不足 3 秒的普通停顿不应强行切碎，保障逐句声音克隆参考音频足够稳定。"""
    text = "First short clause here and second short clause there."
    tokens = [
        ("first", 0.0, 0.4), ("short", 0.4, 0.8), ("clause", 0.8, 1.3), ("here", 1.3, 1.8),
        # 中间停顿 700ms，但左右各不到 2 秒，不应切碎
        ("and", 2.5, 2.8), ("second", 2.8, 3.2), ("short", 3.2, 3.6), ("clause", 3.6, 4.0), ("there", 4.0, 4.4),
    ]
    aligner = MagicMock()
    aligner.align.return_value = [SimpleNamespace(items=[
        SimpleNamespace(text=w, start_time=s, end_time=e) for w, s, e in tokens
    ])]
    audio = np.zeros(6 * 16000, dtype=np.float32)
    rows = _align_utterances(aligner, audio, text, 0, 6000, "en")
    assert len(rows) == 1
    assert rows[0]["text"] == text


def test_align_splits_long_unpunctuated_speech_at_clause_boundaries():
    """无标点超长连读句应按语义边界和相对停顿拆分为多段，并兼顾单句长度不切过碎。"""
    text = (
        "This footage looks completely different than earlier gameplay "
        "and then we see the campaign damage looking wild "
        "but I really think this build is already one shotting bosses "
        "because the support gem duplicates every strike"
    )
    raw_words = text.split()
    items = []
    cursor = 0.0
    for idx, word in enumerate(raw_words):
        # 在分句边界处给一点真实口播小气口（300ms），总长约 16s
        if word.lower() in {"and", "but", "because"}:
            cursor += 0.30
        items.append(SimpleNamespace(text=word.lower(), start_time=cursor, end_time=cursor + 0.42))
        cursor += 0.45

    aligner = MagicMock()
    aligner.align.return_value = [SimpleNamespace(items=items)]
    audio = np.zeros(int((cursor + 1) * 16000), dtype=np.float32)
    rows = _align_utterances(aligner, audio, text, 0, int((cursor + 1) * 1000), "en")

    assert len(rows) >= 2
    assert "".join("".join(r["text"].split()) for r in rows) == "".join(text.split())
    assert all(3000 <= r["end_time"] - r["start_time"] <= 11000 for r in rows)
    for prev, cur in zip(rows, rows[1:]):
        assert prev["end_time"] <= cur["start_time"]


def test_align_handles_case_mismatch_and_minor_boundary_overlap():
    """对齐器返回全小写词且句界轻微重叠时，不应整块退回比例估算。"""
    text = "First sentence here. Next sentence starts."
    items = [
        SimpleNamespace(text="first", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="sentence", start_time=0.5, end_time=1.0),
        SimpleNamespace(text="here", start_time=1.0, end_time=1.52),
        # 轻微重叠 20ms
        SimpleNamespace(text="next", start_time=1.50, end_time=1.9),
        SimpleNamespace(text="sentence", start_time=1.9, end_time=2.4),
        SimpleNamespace(text="starts", start_time=2.4, end_time=2.9),
    ]
    aligner = MagicMock()
    aligner.align.return_value = [SimpleNamespace(items=items)]
    audio = np.zeros(4 * 16000, dtype=np.float32)
    rows = _align_utterances(aligner, audio, text, 1000, 5000, "en")

    assert [r["text"] for r in rows] == ["First sentence here.", "Next sentence starts."]
    assert rows[0]["end_time"] == 2520
    assert rows[1]["start_time"] == 2520


def test_stitch_cross_chunk_repairs_dangling_preposition_cut():
    """跨块处以悬空连词加孤立句号截断时，应去掉孤立句号并缝合为自然语句。"""
    chunk_a = [{
        "text": "More skills are not shown here because.",
        "start_time": 1000,
        "end_time": 3400,
        "words": [
            {"text": "more", "start_time": 1000, "end_time": 1300},
            {"text": "skills", "start_time": 1300, "end_time": 1700},
            {"text": "are", "start_time": 1700, "end_time": 1900},
            {"text": "not", "start_time": 1900, "end_time": 2200},
            {"text": "shown", "start_time": 2200, "end_time": 2600},
            {"text": "here", "start_time": 2600, "end_time": 2900},
            {"text": "because", "start_time": 2900, "end_time": 3400},
        ],
    }]
    chunk_b = [{
        "text": "they are still in testing.",
        "start_time": 3550,
        "end_time": 5200,
        "words": [
            {"text": "they", "start_time": 3550, "end_time": 3800},
            {"text": "are", "start_time": 3800, "end_time": 4000},
            {"text": "still", "start_time": 4000, "end_time": 4300},
            {"text": "in", "start_time": 4300, "end_time": 4500},
            {"text": "testing", "start_time": 4500, "end_time": 5200},
        ],
    }]
    stitched = _stitch_cross_chunk_utterances([chunk_a, chunk_b], "en")
    assert len(stitched) == 1
    assert stitched[0]["text"] == "More skills are not shown here because they are still in testing."
    assert stitched[0]["start_time"] == 1000
    assert stitched[0]["end_time"] == 5200


def test_stitch_cross_chunk_repairs_dangling_verb_aux_and_modal_adverb_periods():
    """跨块处以轻动词/系动词/情态+副词加伪句号且后接小写词时，应去掉伪句号并缝合；完整句不误合。"""
    def _mk(text: str, start: int, step: int = 250) -> list[dict[str, Any]]:
        tokens = [t.strip(".,!?") for t in text.split() if t.strip(".,!?")]
        words = []
        cur = start
        for tok in tokens:
            words.append({"text": tok.lower(), "start_time": cur, "end_time": cur + step})
            cur += step
        return [{"text": text, "start_time": start, "end_time": cur, "words": words}]

    # 1. "they just make." | "sense there's..." -> 合并并剥离伪句号
    c1 = _mk("once you try traps they just make.", 1000)
    c2 = _mk("sense there's no long stretch.", c1[0]["end_time"] + 100)
    stitched_make = _stitch_cross_chunk_utterances([c1, c2], "en")
    assert len(stitched_make) == 1
    assert stitched_make[0]["text"] == "once you try traps they just make sense there's no long stretch."

    # 2. "then you can instantly." | "create your blood stance." -> 合并并剥离伪句号
    c3 = _mk("then you can instantly.", 1000)
    c4 = _mk("create your blood stance.", c3[0]["end_time"] + 80)
    stitched_adv = _stitch_cross_chunk_utterances([c3, c4], "en")
    assert len(stitched_adv) == 1
    assert stitched_adv[0]["text"] == "then you can instantly create your blood stance."

    # 3. 完整句 "wasting my time." | "the shadow clicked." -> 保持两句不误合
    c5 = _mk("I felt like I was wasting my time.", 1000)
    c6 = _mk("the shadow instantly clicked.", c5[0]["end_time"] + 80)
    kept = _stitch_cross_chunk_utterances([c5, c6], "en")
    assert [u["text"] for u in kept] == [
        "I felt like I was wasting my time.",
        "the shadow instantly clicked.",
    ]


def test_align_prefers_participle_clause_over_sticky_preposition():
    """超长无标点句宁愿在 3.2s 处的分词从句（allowing）切开，也不应在介词 to 前拦腰切断。"""
    text = (
        "which then also reset the cooldown of my stealth allowing me to jump "
        "to the next mob pack with my stealth to repeat the same thing over and over again."
    )
    tokens = [
        ("which", 0.0, 0.2), ("then", 0.2, 0.6), ("also", 0.6, 1.0), ("reset", 1.0, 1.6),
        ("the", 1.6, 1.7), ("cooldown", 1.7, 2.3), ("of", 2.4, 2.6), ("my", 2.6, 2.7),
        ("stealth", 2.7, 3.2),
        # stealth -> allowing 之间 320ms 气口，jump -> to 之间也是 320ms 气口
        ("allowing", 3.52, 4.08), ("me", 4.08, 4.4), ("to", 4.4, 4.5), ("jump", 4.5, 4.9),
        ("to", 5.22, 5.4), ("the", 5.4, 5.55), ("next", 5.55, 6.0), ("mob", 6.0, 6.3),
        ("pack", 6.3, 6.55), ("with", 6.85, 7.1), ("my", 7.1, 7.3), ("stealth", 7.3, 7.8),
        ("to", 8.0, 8.1), ("repeat", 8.1, 8.6), ("the", 8.6, 8.8), ("same", 8.8, 9.2),
        ("thing", 9.2, 9.5), ("over", 9.55, 9.95), ("and", 9.95, 10.1), ("over", 10.1, 10.45),
        ("again", 10.45, 10.8),
    ]
    aligner = MagicMock()
    # 将同一语音节奏延展到 15 秒以上，仍然覆盖长句切点排序。
    aligner.align.return_value = [SimpleNamespace(items=[
        SimpleNamespace(text=w, start_time=s * 1.5, end_time=e * 1.5) for w, s, e in tokens
    ])]
    audio = np.zeros(18 * 16000, dtype=np.float32)
    rows = _align_utterances(aligner, audio, text, 0, 18000, "en")
    assert [r["text"] for r in rows] == [
        "which then also reset the cooldown of my stealth",
        "allowing me to jump to the next mob pack with my stealth to repeat the same thing over and over again.",
    ]


def test_stitch_cross_chunk_repairs_capitalized_continuation_for_dangling_tails():
    """下一 VAD 块被 ARK 独立大写时，对必然悬空尾词、情态+副词与系动词+分词也应剥离伪句号并缝合。"""
    def _mk(text: str, start: int, step: int = 220) -> list[dict[str, Any]]:
        tokens = [t.strip(".,!?") for t in text.split() if t.strip(".,!?")]
        words = []
        cur = start
        for tok in tokens:
            words.append({"text": tok, "start_time": cur, "end_time": cur + step})
            cur += step
        return [{"text": text, "start_time": start, "end_time": cur, "words": words}]

    # 1. "...in just." | "The span..." -> 必然悬空尾词 "just" 不受下块首字母大写阻断
    c1 = _mk("spark was changed so it can't hit over and over in just.", 1000)
    c2 = _mk("The span of point six six seconds.", c1[0]["end_time"] + 150)
    stitched_just = _stitch_cross_chunk_utterances([c1, c2], "en")
    assert len(stitched_just) == 1
    assert stitched_just[0]["text"] == "spark was changed so it can't hit over and over in just The span of point six six seconds."

    # 2. "...can't be." | "Done while moving." -> 系动词 + 大写分词
    c3 = _mk("mace skills can't be.", 1000)
    c4 = _mk("Done while moving.", c3[0]["end_time"] + 100)
    stitched_participle = _stitch_cross_chunk_utterances([c3, c4], "en")
    assert len(stitched_participle) == 1
    assert stitched_participle[0]["text"] == "mace skills can't be Done while moving."

    # 3. "...will just randomly." | "Create puppets." -> 情态+副词 + 大写动词
    c5 = _mk("now it will just randomly.", 1000)
    c6 = _mk("Create puppets of your character.", c5[0]["end_time"] + 100)
    stitched_adv = _stitch_cross_chunk_utterances([c5, c6], "en")
    assert len(stitched_adv) == 1
    assert stitched_adv[0]["text"] == "now it will just randomly Create puppets of your character."

    # 4. 390ms 极短换气间隔（<= 450ms）也应缝合
    c7 = _mk("i've been begging g g g to just.", 1000)
    c8 = _mk("destroy the game balance.", c7[0]["end_time"] + 390)
    stitched_gap = _stitch_cross_chunk_utterances([c7, c8], "en")
    assert len(stitched_gap) == 1
    assert stitched_gap[0]["text"] == "i've been begging g g g to just destroy the game balance."

    # 5. 完整句 "...how it is." | "The next thing..." -> 不误合
    c9 = _mk("That is just how it is.", 1000)
    c10 = _mk("The next thing is wild.", c9[0]["end_time"] + 120)
    kept = _stitch_cross_chunk_utterances([c9, c10], "en")
    assert [u["text"] for u in kept] == ["That is just how it is.", "The next thing is wild."]
