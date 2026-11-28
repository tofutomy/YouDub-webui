"""ASR 数字边界与新适配器时间戳的回归检查。"""

import json

import pytest

from backend.app.adapters import ark_asr, funasr_asr, granite_asr, moss_audio_asr, parakeet_asr, qwen3_asr
from backend.app.adapters.asr_sentence_fixer import fix_asr_sentences
from backend.app.task_config_schema import ASR_MODEL_OPTIONS


@pytest.mark.parametrize("split", [ark_asr._split_text_to_sentences, moss_audio_asr._split_text_to_sentences,
                                   funasr_asr._split_text_to_sentences])
def test_text_split_protects_decimal_but_keeps_real_sentence_end(split):
    assert split("2.5 k gold? I picked map 2. 5 more remain.") == [
        "2.5 k gold?", "I picked map 2.", "5 more remain.",
    ]


def test_funasr_keeps_decimal_from_raw_text_and_preserves_token_times():
    tokens = ["2", ".", "5", "k", "gold", "?", "next", "."]
    stamps = [[244770 + 200 * i, 244880 + 200 * i] for i in range(len(tokens))]
    result = {"text": "<|en|>2.5 k gold? next.", "words": tokens, "timestamp": stamps}
    output = funasr_asr._convert_standard_result(result, 250000)
    assert [u["text"] for u in output] == ["2.5 k gold?", "next."]
    assert [w["text"] for w in output[0]["words"]] == tokens[:6]
    assert (output[0]["start_time"], output[0]["end_time"]) == (stamps[0][0], stamps[5][1])

    result["text"] = "2. 5 k gold? next."
    output = funasr_asr._convert_standard_result(result, 250000)
    assert [u["text"] for u in output] == ["2.", "5 k gold?", "next."]


def test_moss_rejoins_marked_numeric_fragments_with_a_unit():
    raw = "[14.55]2.[14.81][14.83]5k gold.[16.15][17.01]Is it good?"
    rows = moss_audio_asr._distribute_with_time_markers(raw, 229840, 259840)
    assert [row["text"] for row in rows] == ["2.5k gold.", "Is it good?"]
    assert (rows[0]["start_time"], rows[0]["end_time"]) == (244390, 246850)

    unrelated = "[0.0]Use map 2.[0.81][0.83]5k gold."
    assert [u["text"] for u in moss_audio_asr._distribute_with_time_markers(unrelated, 0, 2000)] == [
        "Use map 2.", "5k gold.",
    ]


def test_asr_fix_repairs_saved_decimal_when_original_proves_it(tmp_path):
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    source = metadata / "asr.json"
    original = {"text": "<|en|>2.5 k gold? Okay.", "utterances": [
        {"text": "2.", "start_time": 0, "end_time": 420},
        {"text": "5 k gold?", "start_time": 450, "end_time": 1280},
        {"text": "Okay.", "start_time": 1500, "end_time": 2100},
    ]}
    source.write_text(json.dumps({"audio_info": {"duration": 2200}, "result": original}), encoding="utf-8")
    output = fix_asr_sentences(source, tmp_path)
    actual = json.loads(output.read_text(encoding="utf-8"))
    assert [u["text"] for u in actual["result"]["utterances"]] == ["2.5 k gold?", "Okay."]
    assert len(json.loads(source.read_text(encoding="utf-8"))["result"]["utterances"]) == 3


def test_parakeet_uses_native_tokens_to_keep_decimal_and_shift_timestamps():
    words = parakeet_asr._word_times(
        [" gold", " ", "2", ".", "5", "k"], [0, 0.1, 0.2, 0.3, 0.4, 0.5], [0.1] * 6, 1000, 1600,
    )
    assert [w["text"] for w in words] == ["gold", "2.5k"]
    assert (words[1]["start_time"], words[1]["end_time"]) == (1200, 1600)


def test_granite_cli_batch_keeps_chunk_ids_and_silence():
    raw = "request_id=0000\ntext_output=2.5k gold.\nrequest_id=0001\ntext_output=<|nospeech|>\n"
    assert granite_asr._batch_transcripts(raw) == {"0000": "2.5k gold.", "0001": ""}
    assert granite_asr._sample_words(
        [{"word": "gold.", "start_sample": 16000, "end_sample": 24000}], 1500,
    ) == [{"text": "gold.", "start_time": 1000, "end_time": 1500}]


def test_native_models_appear_in_dynamic_asr_options():
    ids = {option["value"] for option in ASR_MODEL_OPTIONS}
    assert ids.issuperset({parakeet_asr.MODEL_ID, *granite_asr.MODELS})


def test_qwen_protection_rules_skip_decimal_inside_a_timed_word():
    words = [{"text": "word"} for _ in range(40)] + [{"text": "2.5k"}, {"text": "gold."}]
    assert qwen3_asr._split_words_at_punctuation(words) == [words, []]


def test_granite_can_keep_source_punctuation_when_qwen_pause_splitting_would_lose_it():
    words = [
        {"text": "Gold", "start_time": 0, "end_time": 500},
        {"text": "25", "start_time": 2300, "end_time": 2700},
    ]
    timed = qwen3_asr._group_words_to_utterances(words, "Gold 2.5.", apply_protection=False)
    assert [(u["text"], u["start_time"], u["end_time"]) for u in timed] == [("Gold 2.5.", 0, 2700)]
