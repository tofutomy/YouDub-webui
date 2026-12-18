import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from backend.app.adapters._source_tts_voice import source_voice_references
from backend.app.adapters.breeze_tts import (
    BREEZE_TTS_MODE,
    _PERCENT,
    _percent_to_speech,
    get_breeze_output_dir,
    normalize_breeze_emotion_engine,
)
from backend.app.adapters.indextts import INDEXTTS_MODE, INDEXTTS_SOURCE_MODE
from backend.app.pipeline import _task_diarization_mode

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from breeze_emotion_engines import (
    build_bude_instruction,
    parse_bude_v12_caption,
    parse_midasheng_caption,
    sanitize_breeze_instruction,
)
from breeze_tts_worker import MANDARIN_INSTRUCTION, _resolve_emotion_instruction


def test_source_voice_references_stay_with_the_confirmed_speaker(tmp_path):
    rows = [
        {"speaker": "spk-01", "src": "Speaker one's short line."},
        {"speaker": "spk-02", "src": "Speaker two's reference."},
        {"speaker": "spk-01", "src": "Speaker one's reference."},
        {"speaker": "unknown-01", "src": "Unconfirmed speaker."},
        {"speaker": "unknown-01", "src": "Another unconfirmed clip."},
    ]
    for index, seconds in enumerate([1, 5, 5, 1, 4], 1):
        sf.write(tmp_path / f"{index:04d}.wav", np.zeros(seconds * 16000), 16000)
    refs = source_voice_references(rows, tmp_path, per_speaker=True, require_transcript=True)
    assert [refs[i][0].name for i in sorted(refs)] == [
        "0003.wav", "0002.wav", "0003.wav", "0004.wav", "0005.wav",
    ]
    assert refs[1][1] == rows[2]["src"]


def test_source_voice_references_avoids_abnormally_quiet_or_clipping_clips(tmp_path):
    """固定音色参考在理想时长窗内应避开异常轻声、削波和大片静音切片。"""
    sr = 16000
    rows = [
        {"speaker": "spk-01", "src": "Very quiet outlier closest to 5.2s."},
        {"speaker": "spk-01", "src": "Healthy clip near 5.2s."},
        {"speaker": "spk-01", "src": "Another normal loudness clip."},
        {"speaker": "spk-01", "src": "Clipping outlier right at 5.2s."},
        {"speaker": "spk-01", "src": "Mostly silent clip right at 5.2s."},
    ]

    def _tone(seconds: float, amp: float) -> np.ndarray:
        t = np.linspace(0, seconds, int(seconds * sr), endpoint=False, dtype=np.float32)
        return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    # 1 号最接近 5.2s（5.24s），但比同人中位数低约 9 dB（模拟 0171.wav 踩坑场景）
    sf.write(tmp_path / "0001.wav", _tone(5.24, 0.015), sr)
    # 2 号 5.14s，响度处于正常中位区间，应被选中
    sf.write(tmp_path / "0002.wav", _tone(5.14, 0.045), sr)
    # 3 号 4.80s，正常响度用于稳住中位数
    sf.write(tmp_path / "0003.wav", _tone(4.80, 0.042), sr)
    # 4 号恰好 5.20s，但存在削波（peak >= 0.99），应避开
    sf.write(tmp_path / "0004.wav", np.clip(_tone(5.20, 1.2), -1.0, 1.0), sr)
    # 5 号恰好 5.20s，但前 70% 为静音，应避开
    sparse = np.zeros(int(5.20 * sr), dtype=np.float32)
    sparse[int(3.8 * sr):] = _tone(1.4, 0.045)
    sf.write(tmp_path / "0005.wav", sparse, sr)

    refs = source_voice_references(rows, tmp_path, per_speaker=True, require_transcript=True)
    assert all(ref_path.name == "0002.wav" for ref_path, _ in refs.values())
    assert refs[1][1] == rows[1]["src"]


def test_source_voice_references_prefers_only_healthy_unjoined_long_sentences(tmp_path):
    rows = [
        {"speaker": "spk-01", "src": "A short reference."},
        {"speaker": "spk-01", "src": "A complete long reference.”"},
        {"speaker": "spk-01", "src": "A joined reference.", "dubbing_joined": True},
        {"speaker": "spk-01", "src": "An unfinished reference..."},
        {"speaker": "spk-01", "src": "A clipped reference."},
        {"speaker": "spk-02", "src": "A short reference for the second speaker."},
        {"speaker": "spk-02", "src": "A very quiet long reference."},
        {"speaker": "spk-02", "src": "A clean reference beyond the preferred duration."},
    ]
    sr = 16000
    durations = (5.2, 9.52, 9.5, 9.5, 9.5, 5.2, 9.5, 11.52)
    amplitudes = (0.1, 0.1, 0.1, 0.1, 1.0, 0.1, 0.025, 0.1)
    for index, (duration, amplitude) in enumerate(zip(durations, amplitudes, strict=True), 1):
        sf.write(tmp_path / f"{index:04d}.wav", np.full(round(duration * sr), amplitude), sr)

    default = source_voice_references(rows, tmp_path, per_speaker=True, require_transcript=True)
    preferred = source_voice_references(
        rows, tmp_path, per_speaker=True, require_transcript=True, prefer_long_reference=True,
    )
    assert [default[i][0].name for i in range(1, 9)] == ["0001.wav"] * 5 + ["0006.wav"] * 3
    assert [preferred[i][0].name for i in range(1, 9)] == ["0002.wav"] * 5 + ["0006.wav"] * 3
    assert preferred[1][1] == rows[1]["src"]


def test_source_modes_default_to_diarization_without_changing_preset_mode():
    assert _task_diarization_mode({"tts_mode": INDEXTTS_MODE, "speaker_diarization": "off"}) == "off"
    for mode in (INDEXTTS_SOURCE_MODE, BREEZE_TTS_MODE):
        assert _task_diarization_mode({"tts_mode": mode}) == "campplus"
        assert _task_diarization_mode({"tts_mode": mode, "speaker_diarization": "nemotron3"}) == "nemotron3"


def test_breeze_reads_percentages_in_chinese_text():
    assert _PERCENT.sub(_percent_to_speech, "我原本100%想选，12.5%也行") == "我原本百分之百想选，百分之十二点五也行"


def test_breeze_emotion_engine_normalization_and_cache_check(tmp_path):
    assert normalize_breeze_emotion_engine(None) == "bude_whisper"
    assert normalize_breeze_emotion_engine("") == "bude_whisper"
    assert normalize_breeze_emotion_engine("BUDE_WHISPER") == "bude_whisper"
    assert normalize_breeze_emotion_engine("bude_whisper_v12", strict=True) == "bude_whisper_v12"
    assert normalize_breeze_emotion_engine("midashenglm", strict=True) == "midashenglm"
    assert normalize_breeze_emotion_engine("qwen25_omni", strict=True) == "qwen25_omni"
    with pytest.raises(ValueError):
        normalize_breeze_emotion_engine("unknown_engine", strict=True)

    meta = tmp_path / "metadata" / "tts.breeze.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    # 兼容旧版缺少 emotion_engine 字段的记录（默认视为 emotion2vec）
    meta.write_text(json.dumps({"directory": "breeze-0123456789abcdef0123", "mode": BREEZE_TTS_MODE}), encoding="utf-8")
    assert get_breeze_output_dir(tmp_path, mode=BREEZE_TTS_MODE, emotion_engine="emotion2vec").name == "breeze-0123456789abcdef0123"
    with pytest.raises(ValueError, match="情绪识别引擎"):
        get_breeze_output_dir(tmp_path, mode=BREEZE_TTS_MODE, emotion_engine="bude_whisper")


def test_bude_instruction_builder_and_llm_sanitizer():
    strong = build_bude_instruction({"Elation": 3.2, "Surprise": 2.7, "Arousal": 2.8, "Age": 3.9})
    assert strong["label"] == "Elation"
    assert "Age" not in strong["scores"]
    assert "强烈" in strong["instruction"] and "兴奋愉悦" in strong["instruction"] and "惊讶意外" in strong["instruction"]

    neutral = build_bude_instruction({"Amusement": 0.6, "Anger": 0.4})
    assert neutral["label"] == "neutral"
    assert neutral["reason"] == "neutral_fallback"

    cleaned = sanitize_breeze_instruction("配音指令：“请用略带吐槽且节奏轻快的语气说这句话。”\n原因：语速较快。")
    assert cleaned == "请用略带吐槽且节奏轻快的语气说这句话。"
    assert sanitize_breeze_instruction("no chinese here") == "请用中性的语气说这句话。"

    assert _resolve_emotion_instruction({"label": "happy"}) == "请用高兴的语气说这句话。" + MANDARIN_INSTRUCTION
    assert _resolve_emotion_instruction({"instruction": "请用轻蔑吐槽的语气说这句话"}) == "请用轻蔑吐槽的语气说这句话。" + MANDARIN_INSTRUCTION

    v12 = parse_bude_v12_caption(
        "The speaker's voice is a deep male baritone with no anger.\n\n"
        "Initially, the speaker conveys strong elation and moderate interest. "
        "The delivery is fast-paced, with a high, dynamic pitch range. "
        "As the recording progresses, the emotional tone shifts to strong pride."
    )
    assert v12["label"] == "elation"
    assert "明显兴奋热情" in v12["instruction"] and "语速较快" in v12["instruction"] and "自信笃定" in v12["instruction"]
    assert "强烈" not in v12["instruction"]

    # 长距离否定不应误提取出被否定的兴奋/热情情绪
    mi_neg = parse_midasheng_caption(
        "The speaker's emotion is one of disappointment and frustration, as indicated by the slightly low pitch. "
        "The tone is flat and lacks the usual inflection that would suggest excitement or enthusiasm."
    )
    assert mi_neg["label"] == "disappointment"
    assert "兴奋" not in mi_neg["instruction"] and "失望惋惜" in mi_neg["instruction"]

    mi = parse_midasheng_caption(
        "The speaker exhibits a disgusted emotion, with a sharp and cutting tone. "
        "Her speaking style is direct and forceful, with a moderate pace."
    )
    assert mi["label"] == "disgust"
    assert "厌恶嫌弃" in mi["instruction"] and "尖锐犀利" in mi["instruction"]

    mi_auth = parse_midasheng_caption(
        "The speaker exhibits a calm and composed emotion. The speaking style is formal and authoritative."
    )
    assert mi_auth["label"] == "authoritative"
    assert "沉稳威严" in mi_auth["instruction"]
