"""公共情绪识别组件与 VoxCPM2 / Drama-3 / Fun-CosyVoice3 情绪模式单元测试。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from backend.app.adapters import _emotion_recognition as emo_mod
from backend.app.adapters import cosyvoice3_tts, drama3_tts, voxcpm
from backend.app.pipeline import _task_diarization_mode

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from breeze_emotion_engines import build_bude_instruction


def test_emotion_formatters_adapt_to_each_tts_engine():
    """验证公共情绪适配函数为 VoxCPM2 / Drama-3 / Fun-CosyVoice3 生成对应语法且中性句不污染前缀。"""
    angry = {
        "engine": "bude_whisper",
        "label": "Anger",
        "instruction": "请用明显愤怒不满、语气鲜明有张力的语气说这句话。",
        "reason": "detected",
    }
    neutral = {
        "engine": "emotion2vec",
        "label": "neutral",
        "instruction": "请用中性的语气说这句话。",
        "reason": "neutral_fallback",
    }

    assert emo_mod.format_emotion_for_voxcpm(angry) == "(明显愤怒不满、语气鲜明有张力)"
    assert emo_mod.format_emotion_for_voxcpm(neutral) == ""

    assert emo_mod.format_emotion_for_drama3(angry) == "[明显愤怒不满、语气鲜明有张力]"
    assert emo_mod.format_emotion_for_drama3(neutral) == ""

    assert emo_mod.format_emotion_for_cosyvoice3(angry) == (
        "You are a helpful assistant. 请用明显愤怒不满、语气鲜明有张力的语气说这句话。<|endofprompt|>"
    )
    assert emo_mod.format_emotion_for_cosyvoice3(neutral) == (
        "You are a helpful assistant. 请用自然平稳的语气说这句话。<|endofprompt|>"
    )


def test_bude_instruction_bipolar_style_heads_and_relative_pitch():
    """验证启用双极风格头后，克制低沉句能自动纠偏且说话人音高相对基线不会乱标。"""
    # 低沉克制负效价句（类似沙哑自白）：Expressive 低 + Valence 负 + 悲伤/失望集群 -> 自动压低放缓
    restrained = build_bude_instruction(
        {
            "Impatience and Irritability": 2.79,
            "Anger": 2.16,
            "Disappointment": 1.63,
            "Sadness": 1.56,
            "Monotone vs. Expressive": 2.06,
            "Warm vs. Cold": -1.25,
            "High-Pitched vs. Low-Pitched": 2.79,
            "Arousal": 2.67,
            "Valence": -1.50,
        },
        speaker_pitch_median=2.70,
    )
    assert "克制压低" in restrained["instruction"]
    assert "语速稍慢" in restrained["instruction"]
    assert "失望惋惜" in restrained["instruction"]
    assert "语速偏快" not in restrained["instruction"]

    # 强烈情绪句 + 同说话人音高无明显偏移 -> 措辞收敛自然，且风格附加项最多保留 2 项
    intense = build_bude_instruction(
        {
            "Anger": 3.36,
            "Impatience and Irritability": 3.14,
            "Monotone vs. Expressive": 3.45,
            "Submissive vs. Dominant": 2.45,
            "Warm vs. Cold": -1.5,
            "High-Pitched vs. Low-Pitched": 2.85,
            "Arousal": 3.46,
            "Valence": 0.69,
        },
        speaker_pitch_median=2.80,
    )
    assert intense["instruction"].startswith("请用愤怒")
    assert "强烈的愤怒" not in intense["instruction"]
    assert "情绪饱满有力" in intense["instruction"]
    assert "声线偏低沉" not in intense["instruction"]
    # 主情绪 + 最多 2 个风格修饰 -> 逗号分隔总段数不超过 3 段
    assert len(emo_mod.strip_instruction_shell(intense["instruction"]).split("，")) <= 3


def test_new_emotion_modes_auto_enable_campplus_diarization():
    """新增的三种固定原声音色 + 自动情绪模式未设分人时应自动启用 CAM++。"""
    for mode in (voxcpm.VOXCPM_EMOTION_MODE, drama3_tts.DRAMA3_EMOTION_MODE, cosyvoice3_tts.COSYVOICE3_EMOTION_MODE):
        assert _task_diarization_mode({"tts_mode": mode}) == "campplus"
        assert _task_diarization_mode({"tts_mode": mode, "speaker_diarization": "off"}) == "campplus"
        assert _task_diarization_mode({"tts_mode": mode, "speaker_diarization": "nemotron3"}) == "nemotron3"


def test_detect_utterance_emotions_reuses_session_cache_across_tts(tmp_path, monkeypatch):
    """公共情绪识别组件应在同 session 内按指纹缓存，切换 TTS 引擎无需重复识别。"""
    model_dir = tmp_path / "runtime" / "emotion2vec-plus-base"
    model_dir.mkdir(parents=True)
    for name in ("model.pt", "config.yaml", "configuration.json", "tokens.txt"):
        (model_dir / name).write_text("stub", encoding="utf-8")

    wav = tmp_path / "0001.wav"
    sf.write(wav, np.ones(16000, dtype=np.float32) * 0.1, 16000)
    jobs = [{"index": 1, "text": "你好世界", "src": "Hello world", "speaker_key": "spk-01", "emotion_audio": str(wav)}]

    call_count = 0

    def fake_subproc(python, runner, manifest, runtime, log, **kwargs):
        nonlocal call_count
        call_count += 1
        req = json.loads(manifest.read_text(encoding="utf-8"))
        out = Path(req["output"])
        out.write_text(
            json.dumps({"1": {"engine": "emotion2vec", "label": "happy", "instruction": "请用高兴的语气说这句话。", "reason": "detected"}}),
            encoding="utf-8",
        )

    monkeypatch.setattr(emo_mod, "_run_emotion_subprocess", fake_subproc)
    first = emo_mod.detect_utterance_emotions(tmp_path / "session", jobs, engine="emotion2vec", runtime=tmp_path / "runtime")
    second = emo_mod.detect_utterance_emotions(tmp_path / "session", jobs, engine="emotion2vec", runtime=tmp_path / "runtime")
    assert first == second
    assert first["1"]["label"] == "happy"
    assert call_count == 1
    assert (tmp_path / "session" / "metadata" / "tts_emotions.json").is_file()


def _prepare_session_fixture(tmp_path: Path):
    """构造最小两句测试会话（含 translation.zh.json 与原声切片）。"""
    session = tmp_path / "session"
    vocals = session / "segments" / "vocals"
    vocals.mkdir(parents=True)
    rows = [
        {"src": "Line one reference.", "dst": "第一句台词。", "speaker": "spk-01"},
        {"src": "Line two angry!", "dst": "第二句很生气！", "speaker": "spk-01"},
    ]
    for i, sec in enumerate((5.2, 9.52), 1):
        sf.write(vocals / f"{i:04d}.wav", np.ones(round(sec * 16000), dtype=np.float32) * 0.1, 16000)
    trans = session / "metadata" / "translation.zh.json"
    trans.parent.mkdir(parents=True, exist_ok=True)
    trans.write_text(json.dumps({"translation": rows}, ensure_ascii=False), encoding="utf-8")
    return session, vocals, trans


def test_drama3_cosyvoice3_and_voxcpm_emotion_adapters(tmp_path, monkeypatch):
    """端到端模拟验证 Drama-3 / Fun-CosyVoice3 / VoxCPM2 情绪模式适配器及缓存校验。"""
    session, vocals, trans = _prepare_session_fixture(tmp_path)
    fake_emotions = {
        "1": {"engine": "bude_whisper", "label": "neutral", "instruction": "请用中性的语气说这句话。", "reason": "neutral_fallback"},
        "2": {"engine": "bude_whisper", "label": "Anger", "instruction": "请用明显愤怒不满的语气说这句话。", "reason": "detected"},
    }

    # 1. Drama-3 适配器
    cli = tmp_path / "audiocpp_cli.exe"
    model = tmp_path / "drama3.gguf"
    cli.write_bytes(b"cli")
    model.write_bytes(b"gguf")
    monkeypatch.setenv("DRAMA3_CLI_PATH", str(cli))
    monkeypatch.setenv("DRAMA3_MODEL_PATH", str(model))
    monkeypatch.setattr(drama3_tts, "detect_utterance_emotions", Mock(return_value=fake_emotions))

    captured_drama_reqs: list[dict] = []

    def fake_drama_batch(_cli, _model, reqs, raw_dir, _log, **kwargs):
        captured_drama_reqs.extend(reqs)
        raw_dir.mkdir(parents=True, exist_ok=True)
        for req in reqs:
            sf.write(raw_dir / f"{req['id']}.wav", np.ones(4410, dtype=np.float32) * 0.1, 44100)

    monkeypatch.setattr(drama3_tts, "_run_audiocpp_batch", fake_drama_batch)
    d_out = drama3_tts.generate_tts(
        trans, vocals, session, target_language="zh", speaker_diarization=True, emotion_engine="bude_whisper"
    )
    assert len(captured_drama_reqs) == 2
    # 第一句中性无标签，第二句沿用情绪指令，默认都用原来的 5.2 秒参考。
    assert captured_drama_reqs[0]["text"] == "<|speaker:0|>第一句台词。"
    assert captured_drama_reqs[1]["text"] == "<|speaker:0|>[明显愤怒不满]第二句很生气！"
    assert {Path(req["voice_ref"]).name for req in captured_drama_reqs} == {"0001.wav"}
    assert drama3_tts.get_drama3_output_dir(session, emotion_engine="bude_whisper", long_reference=False) == d_out
    with pytest.raises(ValueError, match="参考句设置已更改"):
        drama3_tts.get_drama3_output_dir(session, long_reference=True)
    with pytest.raises(ValueError, match="情绪识别引擎已更改"):
        drama3_tts.get_drama3_output_dir(session, emotion_engine="emotion2vec")

    old_retry = d_out.parent / ("drama3-" + "0" * 20)
    other_engine = d_out.parent / ("breeze-" + "1" * 20)
    other_directory = d_out.parent / "drama3-manual-preview"
    for directory in (old_retry, other_engine, other_directory):
        directory.mkdir()
        (directory / "keep.wav").write_bytes(b"sample")

    monkeypatch.setattr(drama3_tts, "_run_audiocpp_batch", Mock(side_effect=RuntimeError("batch failed")))
    with pytest.raises(RuntimeError, match="batch failed"):
        drama3_tts.generate_tts(
            trans, vocals, session, target_language="zh", speaker_diarization=True, long_reference=True,
        )
    assert drama3_tts.get_drama3_output_dir(session, long_reference=False) == d_out
    assert (d_out / "0001.wav").is_file()
    assert old_retry.is_dir()

    monkeypatch.setattr(drama3_tts, "_run_audiocpp_batch", fake_drama_batch)
    captured_drama_reqs.clear()
    long_out = drama3_tts.generate_tts(
        trans, vocals, session, target_language="zh", speaker_diarization=True,
        emotion_engine="bude_whisper", long_reference=True,
    )
    assert long_out != d_out
    assert {Path(req["voice_ref"]).name for req in captured_drama_reqs} == {"0002.wav"}
    assert {req["reference_text"] for req in captured_drama_reqs} == {"Line two angry!"}
    assert [req["text"] for req in captured_drama_reqs] == [
        "<|speaker:0|>第一句台词。", "<|speaker:0|>[明显愤怒不满]第二句很生气！",
    ]
    assert drama3_tts.get_drama3_output_dir(session, long_reference=True) == long_out
    assert (long_out / "0001.wav").is_file()
    assert not d_out.exists()
    assert not old_retry.exists()
    assert (other_engine / "keep.wav").is_file()
    assert (other_directory / "keep.wav").is_file()

    # 2. Fun-CosyVoice3 适配器
    cosy_repo = tmp_path / "CosyVoice"
    (cosy_repo / "cosyvoice").mkdir(parents=True)
    cosy_py = tmp_path / "cosy_python.exe"
    cosy_py.write_bytes(b"py")
    cosy_model = tmp_path / "CosyModel"
    cosy_model.mkdir(parents=True)
    (cosy_model / "cosyvoice3.yaml").write_text("stub: true", encoding="utf-8")
    monkeypatch.setenv("COSYVOICE3_REPO_DIR", str(cosy_repo))
    monkeypatch.setenv("COSYVOICE3_PYTHON", str(cosy_py))
    monkeypatch.setenv("COSYVOICE3_MODEL_DIR", str(cosy_model))
    monkeypatch.setattr(cosyvoice3_tts, "detect_utterance_emotions", Mock(return_value=fake_emotions))

    captured_cosy_jobs: list[dict] = []

    def fake_cosy_worker(_py, _runner, manifest, _repo, expected, **kwargs):
        req = json.loads(manifest.read_text(encoding="utf-8"))
        captured_cosy_jobs.extend(req["jobs"])
        for path in expected:
            sf.write(path, np.ones(2400, dtype=np.float32) * 0.1, 24000)

    monkeypatch.setattr(cosyvoice3_tts, "_run_cosyvoice3_worker", fake_cosy_worker)
    c_out = cosyvoice3_tts.generate_tts(
        trans, vocals, session, target_language="zh", speaker_diarization=True, emotion_engine="bude_whisper"
    )
    assert captured_cosy_jobs[0]["instruct"].endswith("<|endofprompt|>")
    assert "明显愤怒不满" in captured_cosy_jobs[1]["instruct"]
    assert cosyvoice3_tts.get_cosyvoice3_output_dir(session, emotion_engine="bude_whisper") == c_out
    with pytest.raises(ValueError, match="情绪识别引擎已更改"):
        cosyvoice3_tts.get_cosyvoice3_output_dir(session, emotion_engine="emotion2vec")

    # 3. VoxCPM2 自动情绪模式适配器
    monkeypatch.setattr(emo_mod, "detect_utterance_emotions", Mock(return_value=fake_emotions))
    vox_calls: list[dict] = []

    class FakeVoxModel:
        class tts_model:
            sample_rate = 48000

        def generate(self, **kwargs):
            vox_calls.append(kwargs)
            return np.ones(4800, dtype=np.float32) * 0.1

    monkeypatch.setattr(voxcpm, "_load_model", lambda: FakeVoxModel())
    v_out = voxcpm.generate_tts(
        trans,
        vocals,
        session,
        tts_mode=voxcpm.VOXCPM_EMOTION_MODE,
        target_language="zh",
        speaker_diarization=True,
        emotion_engine="bude_whisper",
    )
    assert vox_calls[0]["text"] == "第一句台词。"
    assert vox_calls[1]["text"] == "(明显愤怒不满)第二句很生气！"
    assert Path(vox_calls[1]["reference_wav_path"]).name == "0001.wav"
    assert voxcpm.get_voxcpm_emotion_output_dir(session, emotion_engine="bude_whisper") == v_out
    with pytest.raises(ValueError, match="情绪识别引擎已更改"):
        voxcpm.get_voxcpm_emotion_output_dir(session, emotion_engine="emotion2vec")


def test_bude_low_arousal_neutral_and_triumph_wording():
    """验证低唤醒中性回退对 Drama-3/VoxCPM2 不加低沉前缀，且 Triumph 映射为自信振奋。"""
    low_neutral = build_bude_instruction({"Amusement": 0.4, "Arousal": 0.9})
    assert low_neutral["label"] == "neutral"
    assert low_neutral["instruction"] == "请用平静自然的语气说这句话。"
    assert emo_mod.format_emotion_for_drama3(low_neutral) == ""
    assert emo_mod.format_emotion_for_voxcpm(low_neutral) == ""

    # Triumph / Interest / Anger 等自带高程度词的情绪按低/中/高三档分级，避免低档过火
    triumph_low = build_bude_instruction({"Triumph": 1.8, "Arousal": 2.0})
    assert "略带振奋" in triumph_low["instruction"]
    assert "得意" not in triumph_low["instruction"]
    triumph_high = build_bude_instruction({"Triumph": 3.1, "Arousal": 2.6})
    assert "自信振奋" in triumph_high["instruction"]

    interest_low = build_bude_instruction({"Interest": 1.9, "Arousal": 1.8, "Monotone vs. Expressive": 2.2})
    assert "略带兴致" in interest_low["instruction"]
    assert "勃勃" not in interest_low["instruction"]
    interest_border = build_bude_instruction({"Interest": 2.21, "Arousal": 2.18, "Monotone vs. Expressive": 2.0})
    assert "略带兴致" in interest_border["instruction"]
    interest_restrained = build_bude_instruction({"Interest": 2.57, "Arousal": 1.63, "Monotone vs. Expressive": 1.90})
    assert "略带兴致" in interest_restrained["instruction"]
    interest_mid = build_bude_instruction({"Interest": 2.6, "Arousal": 2.5, "Monotone vs. Expressive": 2.3})
    assert "带着兴致" in interest_mid["instruction"]
    interest_high = build_bude_instruction({"Interest": 3.1, "Arousal": 2.8, "Monotone vs. Expressive": 2.9})
    assert "兴致勃勃" in interest_high["instruction"]
    assert "强烈的兴致勃勃" not in interest_high["instruction"]

    anger_low = build_bude_instruction({"Anger": 1.7, "Arousal": 1.8, "Monotone vs. Expressive": 2.0})
    assert "略带不满" in anger_low["instruction"]
    anger_mid = build_bude_instruction({"Anger": 2.25, "Arousal": 2.2, "Monotone vs. Expressive": 1.9})
    assert "带着不满" in anger_mid["instruction"]

    impatience_low = build_bude_instruction({"Impatience and Irritability": 1.45, "Arousal": 2.1, "Monotone vs. Expressive": 1.72})
    assert "略带焦躁" in impatience_low["instruction"]
    assert "不耐烦" not in impatience_low["instruction"]
    impatience_high = build_bude_instruction({"Impatience and Irritability": 3.1, "Arousal": 2.8, "Monotone vs. Expressive": 2.8})
    assert "焦躁不耐烦" in impatience_high["instruction"]

    # 中等唤醒 + 高表达张力（如博主调侃重读）：主情绪中档用“带着期待”+“语气生动、重音分明”，不触发高能喊叫
    lively = build_bude_instruction(
        {
            "Hope Enthusiasm Optimism": 2.42,
            "Monotone vs. Expressive": 3.25,
            "Arousal": 2.49,
            "Valence": 1.58,
        }
    )
    assert "带着期待" in lively["instruction"]
    assert "热情和期待" not in lively["instruction"]
    assert "充满" not in lively["instruction"]
    assert "语气生动、重音分明" in lively["instruction"]
    assert "情绪起伏明显" not in lively["instruction"]

    # Hope Enthusiasm Optimism 高档仍保留“热情和期待”，作为次情绪时也保持“夹杂一丝热情和期待”
    hope_high = build_bude_instruction({"Hope Enthusiasm Optimism": 3.1, "Arousal": 2.6, "Monotone vs. Expressive": 2.8})
    assert "热情和期待" in hope_high["instruction"]
    hope_secondary = build_bude_instruction(
        {"Interest": 2.6, "Hope Enthusiasm Optimism": 2.08, "Arousal": 2.5, "Monotone vs. Expressive": 2.3}
    )
    assert "带着兴致、夹杂一丝热情和期待" in hope_secondary["instruction"]


def test_speaker_soft_rms_leveling_preserves_dynamics_without_clipping(tmp_path):
    """验证同说话人软响度收敛可柔化极端音量断崖，同时保留相对强弱且绝不削波。"""
    from backend.app.adapters.audio import _compute_speaker_soft_gains

    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    wave = np.sin(2 * np.pi * 220 * t)
    # 同说话人 4 句：中位数约 0.25，第 1 句偏轻（0.08，约 -10 dB），第 4 句偏响（0.40）
    amps = [0.08, 0.24, 0.26, 0.40]
    rows = []
    files = []
    spans = []
    for idx, amp in enumerate(amps, 1):
        p = tmp_path / f"{idx:04d}.wav"
        sf.write(p, (wave * amp).astype(np.float32), sr)
        rows.append({"speaker": "spk-01", "dst": f"句{idx}"})
        files.append(p)
        spans.append((0, len(wave), sr))

    gains = _compute_speaker_soft_gains(rows, files, spans)
    # 死区内（第 2、3 句）保持 1.0 不动
    assert gains[1] == 1.0 and gains[2] == 1.0
    # 偏轻句适度提拉但不超过 +4 dB（约 1.585x），且仍比正常句更轻以保留戏剧动态
    assert 1.2 < gains[0] <= 10.0 ** (4.0 / 20.0) + 1e-6
    assert amps[0] * gains[0] < amps[1] * gains[1]
    # 偏响句略微收敛但仍高于正常句
    assert gains[3] < 1.0
    assert amps[3] * gains[3] > amps[2] * gains[2]
    # 峰值受安全上限保护
    for amp, g in zip(amps, gains, strict=True):
        assert amp * g <= 0.945

