"""Qwen3-TTS 适配器与路由逻辑单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.app.adapters import qwen3_tts


def _write_wav(path: Path, duration_s: float, sr: int = 24000) -> None:
    """生成测试用 WAV 文件。"""
    samples = np.full(int(sr * duration_s), 0.1, dtype=np.float32)
    sf.write(path, samples, sr)


def test_is_qwen3_tts_mode_and_language_mapping():
    """验证 TTS 模式路由判定和目标语言映射规则。"""
    assert qwen3_tts.is_qwen3_tts_mode("qwen3_xvec") is True
    assert qwen3_tts.is_qwen3_tts_mode("qwen3_icl") is True
    assert qwen3_tts.is_qwen3_tts_mode("controllable_clone") is False
    assert qwen3_tts.is_qwen3_tts_mode("hifi_clone") is False
    assert qwen3_tts.is_qwen3_tts_mode(None) is False
    assert qwen3_tts.is_qwen3_tts_mode("") is False

    assert qwen3_tts._resolve_language("zh") == "Chinese"
    assert qwen3_tts._resolve_language("en") == "English"
    assert qwen3_tts._resolve_language("ja") == "Japanese"
    assert qwen3_tts._resolve_language("th") == "Auto"
    assert qwen3_tts._resolve_language(None) == "Auto"


def test_model_path_prefers_env_and_existing_cache(monkeypatch, tmp_path):
    """验证权重定位优先读取环境变量，其次复用本地 ModelScope 缓存目录。"""
    custom_dir = tmp_path / "custom_qwen3"
    custom_dir.mkdir()
    monkeypatch.setenv("QWEN3_TTS_MODEL_DIR", str(custom_dir))
    assert qwen3_tts._model_path() == custom_dir

    monkeypatch.delenv("QWEN3_TTS_MODEL_DIR", raising=False)
    monkeypatch.setattr(qwen3_tts, "MODEL_CACHE_DIR", tmp_path)
    cached_dir = tmp_path / "models" / "Qwen" / "Qwen3-TTS-12Hz-1.7B-Base"
    cached_dir.mkdir(parents=True)
    (cached_dir / "config.json").write_text("{}", encoding="utf-8")
    assert qwen3_tts._model_path() == cached_dir


def test_generate_tts_qwen3_xvec_and_fallback_prompt_cache(monkeypatch, tmp_path):
    """验证 qwen3_xvec 纯声纹模式、短切片兜底提示缓存及空译文兜底。"""
    session = tmp_path / "session"
    vocals_dir = session / "segments" / "vocals"
    vocals_dir.mkdir(parents=True)
    # 第 1 句够长，第 2 句太短应回退到第 1 句并复用声纹提示
    _write_wav(vocals_dir / "0001.wav", 1.8)
    _write_wav(vocals_dir / "0002.wav", 0.3)
    _write_wav(vocals_dir / "0003.wav", 1.8)

    translation_file = tmp_path / "translation.zh.json"
    translation_file.write_text(
        json.dumps(
            {
                "translation": [
                    {"src": "Hello world", "dst": "你好世界", "dst_lang": "zh", "speaker": "A"},
                    {"src": "Yeah", "dst": "是的", "dst_lang": "zh", "speaker": "A"},
                    {"src": "", "dst": "   ", "dst_lang": "zh"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    calls: list[dict] = []
    prompt_calls: list[dict] = []

    class FakeModel:
        def create_voice_clone_prompt(self, **kwargs):
            prompt_calls.append(kwargs)
            return ["cached_prompt"]

        def generate_voice_clone(self, **kwargs):
            calls.append(kwargs)
            return [np.zeros(2400, dtype=np.float32)], 24000

    monkeypatch.setattr(qwen3_tts, "_load_model", lambda: FakeModel())

    out_dir = qwen3_tts.generate_tts(
        translation_file,
        vocals_dir,
        session,
        tts_mode="qwen3_xvec",
        target_language="zh",
    )

    assert (out_dir / "0001.wav").is_file()
    assert (out_dir / "0002.wav").is_file()
    assert (out_dir / "0003.wav").is_file()
    # 第 1 句使用本句参考音频 + x_vector_only_mode=True
    assert calls[0]["x_vector_only_mode"] is True
    assert calls[0]["language"] == "Chinese"
    assert calls[0]["non_streaming_mode"] is True
    assert calls[0]["ref_audio"].endswith("0001.wav")
    # 第 2 句太短，走缓存后的兜底 prompt
    assert len(prompt_calls) == 1
    assert prompt_calls[0]["x_vector_only_mode"] is True
    assert calls[1]["voice_clone_prompt"] == ["cached_prompt"]
    # 第 3 句空译文不调用模型，直接输出短静音
    assert len(calls) == 2


def test_generate_tts_qwen3_icl_falls_back_when_ref_or_src_missing(monkeypatch, tmp_path):
    """验证 qwen3_icl 在本句参考和原文齐全时走 ICL，否则自动降级避免错配。"""
    session = tmp_path / "session"
    vocals_dir = session / "segments" / "vocals"
    vocals_dir.mkdir(parents=True)
    _write_wav(vocals_dir / "0001.wav", 2.0)
    _write_wav(vocals_dir / "0002.wav", 0.4)
    _write_wav(vocals_dir / "0003.wav", 2.0)

    translation_file = tmp_path / "translation.zh.json"
    translation_file.write_text(
        json.dumps(
            {
                "translation": [
                    {"src": "First line", "dst": "第一句", "speaker": "A"},
                    {"src": "Short line", "dst": "短句", "speaker": "A"},
                    {"src": "", "dst": "缺原文句"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    calls: list[dict] = []

    class FakeModel:
        def create_voice_clone_prompt(self, **kwargs):
            return ["fallback_xvec_prompt"]

        def generate_voice_clone(self, **kwargs):
            calls.append(kwargs)
            return [np.zeros(2400, dtype=np.float32)], 24000

    monkeypatch.setattr(qwen3_tts, "_load_model", lambda: FakeModel())

    qwen3_tts.generate_tts(
        translation_file,
        vocals_dir,
        session,
        tts_mode="qwen3_icl",
        target_language="zh",
    )

    assert len(calls) == 3
    # 第 1 句：满足 ICL 条件
    assert calls[0]["x_vector_only_mode"] is False
    assert calls[0]["ref_text"] == "First line"
    # 第 2 句：音频过短触发兜底，不能带错配的 src，回退到兜底 x-vector prompt
    assert calls[1]["voice_clone_prompt"] == ["fallback_xvec_prompt"]
    assert "ref_text" not in calls[1]
    # 第 3 句：原文为空，降级为纯声纹模式
    assert calls[2]["x_vector_only_mode"] is True
    assert calls[2]["ref_audio"].endswith("0003.wav")


def test_pipeline_tts_routes_qwen3_and_releases_model(monkeypatch, tmp_path):
    """验证 PipelineRunner._tts 在 qwen3_* 模式下路由到 qwen3_tts 并在结束时释放显存。"""
    from backend.app.pipeline import PipelineRunner

    session = tmp_path / "session"
    tts_dir = session / "segments" / "tts"
    tts_dir.mkdir(parents=True)
    _write_wav(tts_dir / "0001.wav", 1.0)
    vocals_dir = session / "segments" / "vocals"
    vocals_dir.mkdir(parents=True)
    translation_file = session / "metadata" / "translation.zh.json"
    translation_file.parent.mkdir(parents=True)
    translation_file.write_text('{"translation": []}', encoding="utf-8")

    invoked: dict = {}
    released = {"called": False}

    def fake_generate(trans, voc, sess, *, tts_mode=None, target_language=None, text_normalize=False, short_ref_window=True, progress_callback=None):
        invoked["tts_mode"] = tts_mode
        invoked["target_language"] = target_language
        invoked["text_normalize"] = text_normalize
        return tts_dir

    def fake_release():
        released["called"] = True

    monkeypatch.setattr(qwen3_tts, "generate_tts", fake_generate)
    monkeypatch.setattr(qwen3_tts, "release_model", fake_release)

    runner = PipelineRunner("test-qwen3-tts")
    runner.artifacts.session = session
    runner.artifacts.translation_file = translation_file
    runner.artifacts.vocals_dir = vocals_dir
    monkeypatch.setattr(runner, "stage_message", lambda stage, msg: None)

    runner._tts({"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "asr_language": "en", "target_language": "zh", "tts_mode": "qwen3_xvec"})
    assert invoked == {"tts_mode": "qwen3_xvec", "target_language": "zh", "text_normalize": False}
    assert released["called"] is True

