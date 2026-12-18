from __future__ import annotations

import json

import pytest

from backend.app.adapters import asr_sentence_fixer


def _utt(text: str, start: int, end: int) -> dict:
    return {"text": text, "start_time": start, "end_time": end}


def _write_asr(tmp_path, utterances: list, duration: int = 10000, text: str = "") -> tuple:
    session = tmp_path / "session"
    (session / "metadata").mkdir(parents=True)
    asr_file = session / "metadata" / "asr.json"
    payload = {
        "audio_info": {"duration": duration},
        "result": {"text": text, "utterances": utterances},
    }
    asr_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return asr_file, session


def test_fix_asr_sentences_passes_through_utterances(tmp_path):
    utts = [_utt("Hello world.", 100, 1200), _utt("How are you?", 1500, 2800)]
    asr_file, session = _write_asr(tmp_path, utts)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=50, end_pad=100)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert [u["text"] for u in out] == ["Hello world.", "How are you?"]


def test_optional_short_merge_preserves_marked_turns_and_speaker_labels(tmp_path):
    utterances = [
        _utt("Opening.", 100, 700),
        _utt("First though.", 800, 1300),
        _utt("The same person continues.", 1300, 3200),
        {**_utt("New speaker.", 3300, 3800), "additions": {"speaker": "SPK2"}},
        {**_utt("Still speaking.", 3900, 4700), "additions": {"speaker": "SPK2"}},
        {**_utt("After a pause.", 5300, 6200), "additions": {"speaker": "SPK2"}},
    ]
    raw, session = _write_asr(tmp_path, utterances)
    metadata = session / "metadata"
    (metadata / "source.en.info.json").write_text('{"kind":"automatic"}', encoding="utf-8")
    (metadata / "source.en.vtt").write_text(
        "WEBVTT\n\n00:00:00.800 --> 00:00:02.000\n \n&gt;&gt; First though.\n", encoding="utf-8",
    )

    default_path = asr_sentence_fixer.fix_asr_sentences(raw, session, start_pad=0, end_pad=0)
    assert json.loads(default_path.read_text(encoding="utf-8"))["result"]["utterances"] == utterances
    default_path.unlink()
    merged_path = asr_sentence_fixer.fix_asr_sentences(
        raw, session, start_pad=0, end_pad=0, merge_short_sentences=True,
    )
    merged = json.loads(merged_path.read_text(encoding="utf-8"))["result"]["utterances"]

    assert merged == [
        utterances[0],
        _utt("First though. The same person continues.", 800, 3200),
        {**utterances[3], "text": "New speaker. Still speaking.", "end_time": 4700},
        utterances[-1],
    ]


def test_short_merge_caps_total_time():
    first = _utt("Long sample.", 100, 7900)
    second = _utt("Short.", 7900, 8300)
    assert asr_sentence_fixer._merge_short_segments([first, second], "en", []) == [first, second]


def test_fix_asr_sentences_drops_empty_text(tmp_path):
    utts = [_utt("Hello.", 0, 500), _utt("   ", 600, 800), _utt("World.", 900, 1500)]
    asr_file, session = _write_asr(tmp_path, utts)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert [u["text"] for u in out] == ["Hello.", "World."]


def test_fix_asr_sentences_applies_padding_within_gap(tmp_path):
    utts = [_utt("a", 1000, 2000), _utt("b", 3000, 4000)]
    asr_file, session = _write_asr(tmp_path, utts, duration=5000)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=100, end_pad=300)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert out[0]["start_time"] == 900
    assert out[0]["end_time"] == 2300
    assert out[1]["start_time"] == 2900
    assert out[1]["end_time"] == 4300


def test_fix_asr_sentences_clamps_to_duration(tmp_path):
    utts = [_utt("only", 100, 4900)]
    asr_file, session = _write_asr(tmp_path, utts, duration=5000)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=200, end_pad=500)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert out[0]["start_time"] == 0  # 100 - 200 -> clamp 0
    assert out[0]["end_time"] == 5000


def test_fix_asr_sentences_raises_when_empty(tmp_path):
    asr_file, session = _write_asr(tmp_path, [_utt("  ", 0, 100)])

    with pytest.raises(RuntimeError):
        asr_sentence_fixer.fix_asr_sentences(asr_file, session)


def test_fix_asr_sentences_reuses_cache(tmp_path):
    utts = [_utt("hi", 0, 500)]
    asr_file, session = _write_asr(tmp_path, utts)

    first = asr_sentence_fixer.fix_asr_sentences(asr_file, session)
    first.write_text('{"already": true}', encoding="utf-8")
    second = asr_sentence_fixer.fix_asr_sentences(asr_file, session)

    assert json.loads(second.read_text(encoding="utf-8")) == {"already": True}


# ---------------------------------------------------------------------------
# _dedup_repeated
# ---------------------------------------------------------------------------

def test_dedup_merges_consecutive_same_short_text():
    utts = [
        _utt("2", 1000, 1100),
        _utt("2", 1120, 1200),
        _utt("2", 1220, 1300),
        _utt("2", 1350, 1400),
        _utt("hello", 2000, 2500),
    ]
    result = asr_sentence_fixer._dedup_repeated(utts)
    assert len(result) == 2
    assert result[0]["text"] == "2"
    assert result[0]["start_time"] == 1000
    assert result[0]["end_time"] == 1400
    assert result[1]["text"] == "hello"


def test_dedup_respects_max_gap():
    utts = [
        _utt("2", 1000, 1100),
        _utt("2", 5000, 5100),  # gap = 3900 > 1000
    ]
    result = asr_sentence_fixer._dedup_repeated(utts)
    assert len(result) == 2
    assert result[0]["start_time"] == 1000
    assert result[0]["end_time"] == 1100
    assert result[1]["start_time"] == 5000


def test_dedup_ignores_long_text():
    utts = [
        _utt("おやすみなさい", 1000, 1700),
        _utt("おやすみなさい", 1750, 2400),
        _utt("おやすみなさい", 2450, 3100),
    ]
    result = asr_sentence_fixer._dedup_repeated(utts)
    assert len(result) == 3  # 6 chars > 4, no merge


def test_dedup_caps_duration_at_4000ms():
    # All within gap ≤ 1000ms → merged into one group, end_time capped
    utts = [
        _utt("2", 1000, 1100),
        _utt("2", 1500, 1600),
        _utt("2", 2000, 2100),
        _utt("2", 2500, 2600),
        _utt("2", 3000, 3100),
        _utt("2", 3500, 3600),
        _utt("2", 4000, 4100),
        _utt("2", 4500, 4600),
        _utt("2", 5000, 5100),  # gap=400, extend → cap = 1000+4000 = 5000
        _utt("2", 5500, 5600),  # gap=500, still merged, end stays 5000
    ]
    result = asr_sentence_fixer._dedup_repeated(utts)
    assert len(result) == 1
    assert result[0]["start_time"] == 1000
    assert result[0]["end_time"] == 5000  # capped at start + 4000


def test_dedup_preserves_order_and_different_texts():
    utts = [
        _utt("1", 100, 200),
        _utt("1", 250, 300),
        _utt("2", 400, 500),
        _utt("2", 520, 600),
        _utt("2", 650, 700),
        _utt("3", 800, 900),
    ]
    result = asr_sentence_fixer._dedup_repeated(utts)
    assert len(result) == 3
    assert [u["text"] for u in result] == ["1", "2", "3"]
    assert result[1]["start_time"] == 400
    assert result[1]["end_time"] == 700


def test_dedup_empty_input():
    assert asr_sentence_fixer._dedup_repeated([]) == []


def test_dedup_single_utterance():
    utts = [_utt("2", 100, 200)]
    result = asr_sentence_fixer._dedup_repeated(utts)
    assert len(result) == 1
    assert result[0]["text"] == "2"


def test_dedup_writes_log(tmp_path):
    log_path = tmp_path / "dedup_log.json"
    utts = [
        _utt("2", 1000, 1100),
        _utt("2", 1150, 1200),
        _utt("ok", 2000, 2500),
    ]
    asr_sentence_fixer._dedup_repeated(utts, log_path=log_path)
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["dedup_removed_count"] == 1
    assert log["dedup_kept_count"] == 2


def test_fix_asr_sentences_dedup_with_filter_fillers(tmp_path):
    """Integration: filter_fillers triggers both filler removal and dedup."""
    utts = [
        _utt("嗯", 100, 200),       # filler → removed by filter
        _utt("2", 1000, 1100),       # short repeated → merged by dedup
        _utt("2", 1120, 1200),
        _utt("2", 1250, 1300),
        _utt("hello world", 2000, 3000),
    ]
    asr_file, session = _write_asr(tmp_path, utts, duration=5000)
    fixed = asr_sentence_fixer.fix_asr_sentences(
        asr_file, session, filter_fillers=True, start_pad=0, end_pad=0,
    )
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]
    assert len(out) == 2
    assert out[0]["text"] == "2"
    assert out[0]["end_time"] == 1300  # merged
    assert out[1]["text"] == "hello world"


# ---------------------------------------------------------------------------
# 词级时间戳句界重组（_asr_resegment）
# ---------------------------------------------------------------------------

def _whisper_words(tokens: list[str], start: int, step: int = 250) -> list[dict]:
    """构造带 Whisper 前导空格风格的词级时间戳列表。"""
    result = []
    cursor = start
    for token in tokens:
        result.append({"text": token, "start_time": cursor, "end_time": cursor + step})
        cursor += step
    return result


def test_resegment_fixes_whisper_mid_sentence_splits_and_preserves_decimals(tmp_path):
    """Whisper 在句中硬切且段内已有句号时，应按词级时间戳重组为完整句子并保护小数与域名。"""
    w1 = _whisper_words([" This", " is", " patch", " 1", ".0", " on", " Maxroll", ".GG", " and", " it", " is", " going"], 0, 400)
    w2 = _whisper_words([" to", " change", " everything.", " Now", " we", " start"], w1[-1]["end_time"], 400)
    w3 = _whisper_words([" with", " Mr.", " Smith", " vs.", " bosses."], w2[-1]["end_time"], 400)

    utts = [
        {"text": "This is patch 1.0 on Maxroll.GG and it is going", "start_time": w1[0]["start_time"], "end_time": w1[-1]["end_time"], "words": w1},
        {"text": "to change everything. Now we start", "start_time": w2[0]["start_time"], "end_time": w2[-1]["end_time"], "words": w2},
        {"text": "with Mr. Smith vs. bosses.", "start_time": w3[0]["start_time"], "end_time": w3[-1]["end_time"], "words": w3},
    ]
    asr_file, session = _write_asr(tmp_path, utts, duration=15000)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=0, end_pad=0)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert [u["text"] for u in out] == [
        "This is patch 1.0 on Maxroll.GG and it is going to change everything.",
        "Now we start with Mr. Smith vs. bosses.",
    ]
    assert out[0]["start_time"] == w1[0]["start_time"]
    assert out[0]["end_time"] == w2[2]["end_time"]
    assert out[1]["start_time"] == w2[3]["start_time"]
    assert out[1]["end_time"] == w3[-1]["end_time"]


def test_resegment_unpunctuated_stream_uses_vocal_pause_and_avoids_dangling_tail(tmp_path):
    """无标点超长连续语流应优先在人声静音与自然从句边界切分，避免悬空尾词。"""
    import numpy as np
    import soundfile as sf

    # 构造 16 秒无标点英文语流，在 7.2s~7.8s（"clusters" 与 "and" 之间）放入 600ms 真实静音
    part1 = [" Now", " they", " are", " moving", " jewel", " sockets", " from", " travel", " nodes", " into", " the", " passive", " clusters"]
    part2 = [" and", " that", " way", " you", " can", " path", " through", " the", " tree", " without", " wasting", " extra", " points", " every", " time"]
    w1 = _whisper_words(part1, 0, 550)          # 0 .. 7150ms
    w2 = _whisper_words(part2, 7750, 550)       # 7750 .. 16000ms
    all_words = w1 + w2

    # 刻意按 Whisper 风格每 5 秒切在介词/冠词正中间
    seg_a, seg_b, seg_c = all_words[:10], all_words[10:20], all_words[20:]
    utts = [
        {"text": "".join(w["text"] for w in seg).strip(), "start_time": seg[0]["start_time"], "end_time": seg[-1]["end_time"], "words": seg}
        for seg in (seg_a, seg_b, seg_c)
    ]
    asr_file, session = _write_asr(tmp_path, utts, duration=16500)

    # 写入配套人声轨：除 7.15s~7.75s 静音外全程有稳定人声信号
    sr = 16000
    t = np.arange(int(16.5 * sr), dtype=np.float32) / sr
    signal = 0.2 * np.sin(2 * np.pi * 220 * t)
    signal[int(7.15 * sr):int(7.75 * sr)] = 0.0
    media_dir = session / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    sf.write(media_dir / "audio_vocals.wav", signal, sr)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=0, end_pad=0)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert [u["text"] for u in out] == [
        "Now they are moving jewel sockets from travel nodes into the passive clusters",
        "and that way you can path through the tree without wasting extra points every time",
    ]


def test_resegment_respects_speaker_change_large_gap_and_turn_boundary(tmp_path):
    """不同说话人、大静音间隔或边界处的换人标记（>>）不应跨界合并。"""
    w1 = _whisper_words([" Speaker", " one", " starts", " a", " long", " thought", " without"], 0, 400)
    w2 = _whisper_words([" ending", " here"], 3000, 400)
    w3 = _whisper_words([" Speaker", " two", " replies", " right", " away."], 3900, 400)
    w4 = _whisper_words([" After", " a", " long", " break."], 8000, 400)

    utts = [
        {"text": "Speaker one starts a long thought without", "start_time": 0, "end_time": 2800, "speaker": "A", "words": w1},
        {"text": "ending here", "start_time": 3000, "end_time": 3800, "speaker": "A", "words": w2},
        {"text": "Speaker two replies right away.", "start_time": 3900, "end_time": 5900, "speaker": "B", "words": w3},
        {"text": "After a long break.", "start_time": 8000, "end_time": 9600, "speaker": "B", "words": w4},
    ]
    asr_file, session = _write_asr(tmp_path, utts, duration=10000)
    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=0, end_pad=0)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert [u["text"] for u in out] == [
        "Speaker one starts a long thought without ending here",
        "Speaker two replies right away.",
        "After a long break.",
    ]
    assert [u["speaker"] for u in out] == ["A", "B", "B"]


def test_resegment_restores_forced_aligner_punctuation_and_skips_mismatched_words(tmp_path):
    """强制对齐词表缺少标点时应无损投影原文标点再重组；仅在词表与原文真正失配时安全跳过。"""
    utts = [
        {
            "text": "Hello, world",
            "start_time": 0,
            "end_time": 2000,
            "words": [
                {"text": "Hello", "start_time": 0, "end_time": 900},
                {"text": "world", "start_time": 1000, "end_time": 2000},
            ],
        },
        {
            "text": "next part.",
            "start_time": 2100,
            "end_time": 4000,
            "words": [
                {"text": "next", "start_time": 2100, "end_time": 3000},
                {"text": "part", "start_time": 3100, "end_time": 4000},
            ],
        },
    ]
    asr_file, session = _write_asr(tmp_path / "punct", utts, duration=5000)
    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=0, end_pad=0)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]
    assert [u["text"] for u in out] == ["Hello, world next part."]

    # 词表真正缺失或与原文不匹配时仍安全透传，不丢失文本
    broken = [
        {
            "text": "Hello, world",
            "start_time": 0,
            "end_time": 2000,
            "words": [{"text": "Hello", "start_time": 0, "end_time": 900}],
        },
        {
            "text": "next part.",
            "start_time": 2100,
            "end_time": 4000,
            "words": [{"text": "other", "start_time": 2100, "end_time": 4000}],
        },
    ]
    asr_file2, session2 = _write_asr(tmp_path / "mismatch", broken, duration=5000)
    fixed2 = asr_sentence_fixer.fix_asr_sentences(asr_file2, session2, start_pad=0, end_pad=0)
    out2 = json.loads(fixed2.read_text(encoding="utf-8"))["result"]["utterances"]
    assert [u["text"] for u in out2] == ["Hello, world", "next part."]


def test_resegment_then_merge_short_sentences(tmp_path):
    """先按句末标点重切出完整短句，再由 merge_short_sentences 合并相邻短完整句。"""
    w1 = _whisper_words([" The", " site", " is", " free.", " You"], 0, 300)
    w2 = _whisper_words([" never", " pay", " anything.", " It", " has", " no", " ads."], 1500, 300)
    utts = [
        {"text": "The site is free. You", "start_time": 0, "end_time": 1500, "words": w1},
        {"text": "never pay anything. It has no ads.", "start_time": 1500, "end_time": 3600, "words": w2},
    ]
    asr_file, session = _write_asr(tmp_path, utts, duration=4000)
    fixed = asr_sentence_fixer.fix_asr_sentences(
        asr_file, session, start_pad=0, end_pad=0, merge_short_sentences=True,
    )
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    # 重切后三句（1.2s / 1.2s / 1.2s）均短于 2s 且总长 3.6s <= 8s，最终合为一段完整多句
    assert len(out) == 1
    assert out[0]["text"] == "The site is free. You never pay anything. It has no ads."
    assert (out[0]["start_time"], out[0]["end_time"]) == (0, 3600)


def test_resegment_avoids_dangling_which_then_and_coordinate_and_split(tmp_path):
    """无标点长句重组时不应把 which then 留在前句末尾，也不应优先劈开 freezing and shattering 并列词组。"""
    tokens_a = [
        "after", "i", "then", "left", "stealth", "the", "traps", "erupted", "in", "the",
        "order", "i", "put", "them", "down", "instantly", "freezing", "and", "shattering", "everyone",
    ]
    tokens_b = [
        "which", "then", "also", "reset", "the", "cooldown", "of", "my", "stealth", "allowing", "me", "to", "jump",
    ]
    words_a = _whisper_words(tokens_a, 0, 330)
    # everyone -> which 之间给 180ms 轻微气口，总长约 11.4s 触发重组拆分
    words_b = _whisper_words(tokens_b, words_a[-1]["end_time"] + 180, 360)
    utts = [
        {"text": " ".join(tokens_a), "start_time": words_a[0]["start_time"], "end_time": words_a[-1]["end_time"], "words": words_a},
        {"text": " ".join(tokens_b), "start_time": words_b[0]["start_time"], "end_time": words_b[-1]["end_time"], "words": words_b},
    ]
    asr_file, session = _write_asr(tmp_path, utts, duration=12000)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=0, end_pad=0)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert [u["text"] for u in out] == [
        " ".join(tokens_a),
        " ".join(tokens_b),
    ]


def test_resegment_repairs_spurious_chunk_period_before_lowercase_continuation(tmp_path):
    """已有 asr.json 中跨块伪句号（如 they just make. | sense ...）在 asr_fix 阶段也能自动剥离并接回完整短语。"""
    tokens_a = ["once", "you", "get", "your", "hands", "on", "the", "shadow", "and", "try", "traps", "they", "just", "make"]
    tokens_b = ["sense", "there's", "no", "long", "stretch", "of", "figuring", "things", "out"]
    words_a = _whisper_words(tokens_a, 0, 290)
    words_b = _whisper_words(tokens_b, words_a[-1]["end_time"] + 100, 320)
    utts = [
        {
            "text": " ".join(tokens_a) + ".",
            "start_time": words_a[0]["start_time"],
            "end_time": words_a[-1]["end_time"],
            "words": words_a,
        },
        {
            "text": " ".join(tokens_b),
            "start_time": words_b[0]["start_time"],
            "end_time": words_b[-1]["end_time"],
            "words": words_b,
        },
    ]
    asr_file, session = _write_asr(tmp_path, utts, duration=8000)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=0, end_pad=0)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert len(out) == 1
    assert "they just make sense there's no long stretch" in out[0]["text"]


def test_resegment_repairs_forced_aligner_spurious_period_and_splits_at_real_pause(tmp_path):
    """强制对齐词表无标点且下块首字母大写时（如 in just. | The span...），asr_fix 应缝合并按真实停顿重切。"""
    tokens_a = ["spark", "was", "changed", "in", "this", "manner", "as", "well", "so", "it", "can't", "be", "hitting", "a", "monster", "over", "and", "over", "again", "in", "just"]
    tokens_b1 = ["The", "span", "of", "point", "six", "six", "seconds"]
    tokens_b2 = ["all", "of", "these", "things", "if", "you", "look", "at", "the", "top", "end", "if", "you", "look", "at", "the", "taming", "ring"]
    words_a = _whisper_words(tokens_a, 1000, 380)
    words_b1 = _whisper_words(tokens_b1, words_a[-1]["end_time"] + 150, 360)
    # "seconds" -> "all" 之间放 520ms 真实停顿
    words_b2 = _whisper_words(tokens_b2, words_b1[-1]["end_time"] + 520, 360)
    tokens_b = tokens_b1 + tokens_b2
    words_b = words_b1 + words_b2
    utts = [
        {
            "text": " ".join(tokens_a) + ".",
            "start_time": words_a[0]["start_time"],
            "end_time": words_a[-1]["end_time"],
            "words": words_a,
        },
        {
            "text": " ".join(tokens_b) + ".",
            "start_time": words_b[0]["start_time"],
            "end_time": words_b[-1]["end_time"],
            "words": words_b,
        },
    ]
    asr_file, session = _write_asr(tmp_path, utts, duration=25000)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=0, end_pad=0, asr_model="arkasr:test")
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert [u["text"] for u in out] == [
        " ".join(tokens_a) + " " + " ".join(tokens_b1),
        " ".join(tokens_b2) + ".",
    ]


def test_resegment_preserves_period_after_pronoun_determiner_before_new_sentence(tmp_path):
    """以 this/that/each 等可作代词收尾的完整句，下句首字母大写时不应被误判为伪句号并合并。"""
    tokens_a = ["It's", "just", "like", "this", "little", "stab,", "and", "you", "really", "don't", "want", "to", "miss", "this."]
    tokens_b = ["So,", "Ancestral", "Call", "gives", "some", "clones", "that", "help", "you", "stab", "as", "well."]
    words_a = _whisper_words(tokens_a, 1000, 180)
    words_b = _whisper_words(tokens_b, words_a[-1]["end_time"] + 50, 220)
    utts = [
        {"text": " ".join(tokens_a), "start_time": words_a[0]["start_time"], "end_time": words_a[-1]["end_time"], "words": words_a},
        {"text": " ".join(tokens_b), "start_time": words_b[0]["start_time"], "end_time": words_b[-1]["end_time"], "words": words_b},
    ]
    asr_file, session = _write_asr(tmp_path, utts, duration=10000)

    fixed = asr_sentence_fixer.fix_asr_sentences(asr_file, session, start_pad=0, end_pad=0)
    out = json.loads(fixed.read_text(encoding="utf-8"))["result"]["utterances"]

    assert [u["text"] for u in out] == [
        " ".join(tokens_a),
        " ".join(tokens_b),
    ]

    # 下句首词为小写时（如 "I like this." | "sword very much."），仍应剥离伪句号并接回
    tokens_c = ["I", "really", "like", "this."]
    tokens_d = ["sword", "for", "bossing."]
    words_c = _whisper_words(tokens_c, 0, 200)
    words_d = _whisper_words(tokens_d, words_c[-1]["end_time"] + 80, 220)
    asr_file2, session2 = _write_asr(
        tmp_path / "lower_case",
        [
            {"text": " ".join(tokens_c), "start_time": words_c[0]["start_time"], "end_time": words_c[-1]["end_time"], "words": words_c},
            {"text": " ".join(tokens_d), "start_time": words_d[0]["start_time"], "end_time": words_d[-1]["end_time"], "words": words_d},
        ],
        duration=5000,
    )
    fixed2 = asr_sentence_fixer.fix_asr_sentences(asr_file2, session2, start_pad=0, end_pad=0)
    out2 = json.loads(fixed2.read_text(encoding="utf-8"))["result"]["utterances"]
    assert [u["text"] for u in out2] == ["I really like this sword for bossing."]
