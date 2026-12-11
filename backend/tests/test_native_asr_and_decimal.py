"""ASR 数字边界与新适配器时间戳的回归检查。"""

import json
from pathlib import Path

import pytest

from backend.app.adapters import ark_asr, cohere_asr, funasr_asr, granite_asr, moss_audio_asr, parakeet_asr, qwen3_asr
from backend.app.adapters._native_asr_audio import timed_sentences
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
    assert ids.issuperset({parakeet_asr.MODEL_ID, *granite_asr.MODELS, *cohere_asr.MODELS})


def test_cohere_sample_words_and_cjk_join():
    # 验证 16kHz 采样点转毫秒，以及中文/日文分词拼接不插入多余空格。
    words = cohere_asr._sample_words(
        [
            {"word": "2.5k", "start_sample": 16000, "end_sample": 24000},
            {"word": "gold.", "start_sample": 24000, "end_sample": 32000},
        ],
        3000,
    )
    assert words == [
        {"text": "2.5k", "start_time": 1000, "end_time": 1500},
        {"text": "gold.", "start_time": 1500, "end_time": 2000},
    ]
    zh_words = [
        {"text": "暗黑", "start_time": 0, "end_time": 400},
        {"text": "4", "start_time": 400, "end_time": 600},
        {"text": "新赛季。", "start_time": 600, "end_time": 1200},
    ]
    zh_utts = timed_sentences(zh_words, "暗黑4新赛季。", language="zh")
    assert [u["text"] for u in zh_utts] == ["暗黑4新赛季。"]


def test_cohere_runtime_prefers_cuda_then_vulkan_then_cpu(monkeypatch, tmp_path):
    monkeypatch.setattr(cohere_asr, "MODEL_ROOT", tmp_path)
    monkeypatch.delenv("COHERE_ASR_BINARY", raising=False)
    monkeypatch.delenv("COHERE_ASR_BACKEND", raising=False)
    monkeypatch.setenv("DEVICE", "cuda")

    exe = "audiocpp_cli.exe" if cohere_asr.os.name == "nt" else "audiocpp_cli"
    for folder in ("audiocpp", "audiocpp-vulkan", "audiocpp-cuda"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / exe).write_text("", encoding="utf-8")

    binary, backend = cohere_asr._runtime()
    assert backend == "cuda"
    assert "audiocpp-cuda" in binary

    monkeypatch.setenv("COHERE_ASR_BACKEND", "vulkan")
    binary, backend = cohere_asr._runtime()
    assert backend == "vulkan"
    assert "audiocpp-vulkan" in binary

    monkeypatch.delenv("COHERE_ASR_BACKEND", raising=False)
    monkeypatch.setenv("DEVICE", "cpu")
    binary, backend = cohere_asr._runtime()
    assert backend == "cpu"
    assert backend == "cpu" and "audiocpp-cuda" not in binary and "audiocpp-vulkan" not in binary


@pytest.mark.parametrize("missing_timing", [False, True])
def test_cohere_recognize_speech_writes_asr_and_raw(monkeypatch, tmp_path, missing_timing):
    import numpy as np

    # 准备假运行时与假权重文件，隔离真实子进程调用。
    model_dir = tmp_path / "models"
    weights = model_dir / "Cohere-Transcribe-2-GGUF" / "cohere-transcribe-2.0-q8_0.gguf"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"gguf")

    monkeypatch.setenv("COHERE_ASR_BINARY", str(tmp_path / "audiocpp_cli.exe"))
    monkeypatch.setenv("COHERE_ASR_BACKEND", "cuda")
    monkeypatch.setenv("COHERE_ASR_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("COHERE_ASR_TRANSCRIPT_MODE", "clean")
    monkeypatch.setattr(cohere_asr, "load_pcm", lambda _path: np.zeros(32000, dtype="<i2"))

    captured_args: list[str] = []

    def fake_invoke(args: list[str], duration_ms: int) -> str:
        captured_args.extend(args)
        words_out = Path(args[args.index("--words-out") + 1])
        words_out.write_text(
            json.dumps([
                {"word": "2.5k", "start_sample": 1600, "end_sample": 12800},
                {"word": "gold.", "start_sample": 12800, "end_sample": 24000},
            ]),
            encoding="utf-8",
        )
        text = "2.5k gold. This sentence has no timing." if missing_timing else "2.5k gold."
        return f"family=cohere_asr2\ntext_output={text}\n"

    monkeypatch.setattr(cohere_asr, "_invoke", fake_invoke)

    session = tmp_path / "session"
    if missing_timing:
        with pytest.raises(RuntimeError, match="转录与词级时间戳不一致"):
            cohere_asr.recognize_speech(
                tmp_path / "vocals.wav", session, language="en", model_id="cohere:transcribe-2.0",
            )
        assert not (session / "metadata" / "asr.json").exists()
        raw = json.loads((session / "metadata" / "asr.raw.cohere.json").read_text(encoding="utf-8"))
        assert raw["text"] == "2.5k gold. This sentence has no timing."
        assert raw["timestamps"] == "incomplete"
        return

    output = cohere_asr.recognize_speech(
        tmp_path / "vocals.wav", session, language="en", model_id="cohere:transcribe-2.0",
    )
    assert output == session / "metadata" / "asr.json"
    assert "--family" in captured_args and "cohere_asr2" in captured_args
    assert "transcript_mode=clean" in captured_args

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["audio_info"]["duration"] == 2000
    assert [u["text"] for u in payload["result"]["utterances"]] == ["2.5k gold."]
    assert payload["result"]["utterances"][0]["words"][0] == {"text": "2.5k", "start_time": 100, "end_time": 800}

    raw = json.loads((session / "metadata" / "asr.raw.cohere.json").read_text(encoding="utf-8"))
    assert raw["model"] == "cohere:transcribe-2.0"
    assert raw["timestamps"] == "native"
    assert raw["transcript_mode"] == "clean"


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
