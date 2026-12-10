"""TTS 词条口语化前置规范化单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from backend.app.adapters import indextts, qwen3_tts, voxcpm
from backend.app.adapters._tts_text_normalize import (
    normalize_tts_text,
    prepare_tts_text,
    strip_tts_parentheticals,
)


def test_normalize_tts_text_handles_game_affix_symbols_and_preserves_safe_cases():
    """验证游戏词条常见符号转为中文口语，且不误伤评分、区间、版本号与链接。"""
    # 核心：词条前置加号 +1 / +2 / +15% / 全角＋
    assert normalize_tts_text("所有技能+1，法术技能+2。", target_language="zh") == "所有技能加1，法术技能加2。"
    assert normalize_tts_text("+1 所有火焰技能（+15% 伤害）", target_language="zh") == "加1 所有火焰技能（加15% 伤害）"
    assert normalize_tts_text("词条 + 1 或 ＋2，+1/+2 都能触发", target_language="zh") == "词条 加1 或 加2，加1/加2 都能触发"
    assert normalize_tts_text("HP+50，1+1 等于 2", target_language="zh") == "HP加50，1加1 等于 2"
    assert normalize_tts_text("+1", target_language="zh") == "加1"

    # 不误伤后置加号、编程语言与科学计数法
    assert normalize_tts_text("C++、S+ 评分、100+ 伤害、100+ 200 级、1e+5", target_language="zh") == (
        "C++、S+ 评分、100+ 伤害、100+ 200 级、1e+5"
    )

    # 词条紧贴负号转「减」，不误伤区间、日期、代号与列表分隔符
    assert normalize_tts_text("敌人抗性-20%，（-5 魔力消耗），冷却 -2 秒，-1/-2", target_language="zh") == (
        "敌人抗性减20%，（减5 魔力消耗），冷却 减2 秒，减1/减2"
    )
    assert normalize_tts_text("10-20 点、10 - 20%、10%-20%、PoE-2、GPT-4、2026-12-09、1e-5", target_language="zh") == (
        "10-20 点、10 - 20%、10%-20%、PoE-2、GPT-4、2026-12-09、1e-5"
    )
    assert normalize_tts_text("核心思路 - 1. 先堆护甲", target_language="zh") == "核心思路 - 1. 先堆护甲"

    # 区间波浪号与 Unicode 乘号
    assert normalize_tts_text("造成 10~20 点或 15%～30% 伤害，好耶~", target_language="zh") == (
        "造成 10到20 点或 15%到30% 伤害，好耶~"
    )
    assert normalize_tts_text("伤害×2，2×暴击，3×4，x86 DirectX 12", target_language="zh") == (
        "伤害乘2，2倍暴击，3乘4，x86 DirectX 12"
    )

    # 保护 URL 与非中文目标语言
    assert normalize_tts_text("参考 https://example.com/?v=+1&d=-2 的 +1 词条", target_language="zh") == (
        "参考 https://example.com/?v=+1&d=-2 的 加1 词条"
    )
    assert normalize_tts_text("+1 to all skills, -10% res", target_language="en") == "+1 to all skills, -10% res"


def test_voxcpm_generate_tts_applies_text_normalize_without_mutating_subtitles(monkeypatch, tmp_path):
    """验证 VoxCPM 仅在开启 text_normalize 时改写配音输入，不改原句 prompt 与译文文件。"""
    sr = 16000
    session = tmp_path / "session"
    vocals_dir = session / "segments" / "vocals"
    vocals_dir.mkdir(parents=True)
    sf.write(vocals_dir / "0001.wav", np.zeros(sr * 2, dtype=np.float32), sr)

    raw_payload = {
        "translation": [
            {
                "src": "Get +1 to all skills and -10% mana cost.",
                "dst": "获得所有技能+1，且魔力消耗-10%。",
                "dst_lang": "zh",
                "start_time": 0,
                "end_time": 2000,
                "speaker": "1",
            }
        ]
    }
    translation_file = tmp_path / "translation.zh.json"
    raw_text = json.dumps(raw_payload, ensure_ascii=False)
    translation_file.write_text(raw_text, encoding="utf-8")

    calls: list[dict] = []

    class FakeVoxCPM:
        tts_model = SimpleNamespace(sample_rate=sr)

        def generate(self, **kwargs):
            calls.append(kwargs)
            return np.zeros(sr // 2, dtype=np.float32)

    monkeypatch.setattr(voxcpm, "_load_model", lambda: FakeVoxCPM())

    # 默认关闭：原样传入 +1 / -10%
    out_dir = voxcpm.generate_tts(
        translation_file, vocals_dir, session, tts_mode="hifi_clone", short_ref_window=False,
    )
    assert calls[0]["text"] == "获得所有技能+1，且魔力消耗-10%。"
    assert calls[0]["prompt_text"] == "Get +1 to all skills and -10% mana cost."

    # 开启前置规范化：配音输入转为口语，但原文 prompt 和落盘译文（字幕源）保持原样
    calls.clear()
    (out_dir / "0001.wav").unlink()
    voxcpm.generate_tts(
        translation_file,
        vocals_dir,
        session,
        tts_mode="hifi_clone",
        short_ref_window=False,
        text_normalize=True,
        target_language="zh",
    )
    assert calls[0]["text"] == "获得所有技能加1，且魔力消耗减10%。"
    assert calls[0]["prompt_text"] == "Get +1 to all skills and -10% mana cost."
    assert translation_file.read_text(encoding="utf-8") == raw_text


def test_qwen3_and_indextts_honor_text_normalize_option(monkeypatch, tmp_path):
    """验证 Qwen3-TTS 与 IndexTTS 2.5 均遵循 text_normalize 开关。"""
    sr = 16000
    session = tmp_path / "session"
    vocals_dir = session / "segments" / "vocals"
    vocals_dir.mkdir(parents=True)
    sf.write(vocals_dir / "0001.wav", np.full(sr * 2, 0.1, dtype=np.float32), sr)

    translation_file = tmp_path / "translation.zh.json"
    translation_file.write_text(
        json.dumps(
            {
                "translation": [
                    {
                        "src": "+2 to minion skills",
                        "dst": "召唤物技能+2",
                        "dst_lang": "zh",
                        "start_time": 0,
                        "end_time": 2000,
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    qwen_calls: list[dict] = []

    class FakeQwen3:
        def generate_voice_clone(self, **kwargs):
            qwen_calls.append(kwargs)
            return [np.zeros(sr // 2, dtype=np.float32)], sr

    monkeypatch.setattr(qwen3_tts, "_load_model", lambda: FakeQwen3())
    qwen3_tts.generate_tts(
        translation_file, vocals_dir, session, tts_mode="qwen3_xvec", target_language="zh", text_normalize=True,
    )
    assert qwen_calls[0]["text"] == "召唤物技能加2"

    # IndexTTS：验证请求清单中的文本已规范化，且关闭/开启各自隔离缓存目录
    runtime = tmp_path / "indextts_runtime"
    for relative in ("Scripts/python.exe", "bin/python"):
        exe = runtime / "engine" / ".venv" / relative
        exe.parent.mkdir(parents=True)
        exe.touch()
    weights = runtime / "checkpoints"
    weights.mkdir()
    for name in ("config.yaml", "gpt.pth"):
        (weights / name).touch()
    sf.write(runtime / "speaker.wav", np.full(320, 0.1, dtype=np.float32), sr)
    monkeypatch.setenv("INDEXTTS_RUNTIME_DIR", str(runtime))
    monkeypatch.delenv("INDEXTTS_SPEAKER_WAV", raising=False)

    manifests: list[dict] = []

    def fake_run(python, engine, manifest, rt, total, progress_callback, check_cancelled):
        req = json.loads(manifest.read_text(encoding="utf-8"))
        manifests.append(req)
        for job in req["jobs"]:
            sf.write(Path(job["output"]), np.full(160, 0.1, dtype=np.float32), sr)

    monkeypatch.setattr(indextts, "_run_inference", fake_run)
    dir_off = indextts.generate_tts(translation_file, vocals_dir, session, target_language="zh", text_normalize=False)
    dir_on = indextts.generate_tts(translation_file, vocals_dir, session, target_language="zh", text_normalize=True)
    assert dir_off != dir_on
    assert manifests[0]["jobs"][0]["text"] == "召唤物技能+2"
    assert manifests[1]["jobs"][0]["text"] == "召唤物技能加2"


def test_strip_tts_parentheticals_and_prepare_tts_text():
    """验证提交配音前自动去掉中英文/嵌套括号备注，整理多余空白与标点，且保留正常文本。"""
    assert strip_tts_parentheticals("我希望 Grinding Gear Games（GGG）继续加油。") == "我希望 Grinding Gear Games继续加油。"
    assert strip_tts_parentheticals("我希望 Grinding Gear Games (GGG) 继续加油。") == "我希望 Grinding Gear Games 继续加油。"
    assert strip_tts_parentheticals("技能（包括火焰（持续）伤害）生效。") == "技能生效。"
    assert strip_tts_parentheticals("前半句，（译注：略），后半句。") == "前半句，后半句。"
    assert strip_tts_parentheticals("Hello (note), world (test)!") == "Hello, world!"
    # 整句仅含括号备注或剥离后只剩孤立标点时返回空串，由 TTS 输出极短静音
    assert strip_tts_parentheticals("（观众笑声）") == ""
    assert strip_tts_parentheticals("（笑声）。") == ""
    assert strip_tts_parentheticals("普通句子没有括号。") == "普通句子没有括号。"

    # prepare_tts_text 无论是否开启 text_normalize 都会去掉括号备注；开启时继续做词条口语化
    assert prepare_tts_text("所有技能+1（不含光环）", target_language="zh", text_normalize=False) == "所有技能+1"
    assert prepare_tts_text("所有技能+1（不含光环）", target_language="zh", text_normalize=True) == "所有技能加1"


def test_all_tts_adapters_strip_parentheticals_without_mutating_subtitles(monkeypatch, tmp_path):
    """验证 VoxCPM / Qwen3-TTS / IndexTTS 均在送入配音前剥离括号备注，且不改原字幕文件。"""
    sr = 16000
    session = tmp_path / "session"
    vocals_dir = session / "segments" / "vocals"
    vocals_dir.mkdir(parents=True)
    sf.write(vocals_dir / "0001.wav", np.full(sr * 2, 0.1, dtype=np.float32), sr)
    sf.write(vocals_dir / "0002.wav", np.full(sr * 2, 0.1, dtype=np.float32), sr)

    raw_payload = {
        "translation": [
            {
                "src": "I love Grinding Gear Games.",
                "dst": "我很喜欢 Grinding Gear Games（GGG）这次的改动。",
                "dst_lang": "zh",
                "start_time": 0,
                "end_time": 2000,
                "speaker": "1",
            },
            {
                "src": "(laughter)",
                "dst": "（笑声）",
                "dst_lang": "zh",
                "start_time": 2000,
                "end_time": 3000,
                "speaker": "1",
            },
        ]
    }
    translation_file = tmp_path / "translation.zh.json"
    raw_text = json.dumps(raw_payload, ensure_ascii=False)
    translation_file.write_text(raw_text, encoding="utf-8")

    # 1. VoxCPM：第 1 句去括号，第 2 句全括号输出静音不调用模型
    vox_calls: list[dict] = []

    class FakeVoxCPM:
        tts_model = SimpleNamespace(sample_rate=sr)

        def generate(self, **kwargs):
            vox_calls.append(kwargs)
            return np.zeros(sr // 2, dtype=np.float32)

    monkeypatch.setattr(voxcpm, "_load_model", lambda: FakeVoxCPM())
    vox_dir = voxcpm.generate_tts(
        translation_file, vocals_dir, session / "vox", tts_mode="controllable_clone", short_ref_window=False,
    )
    assert len(vox_calls) == 1
    assert vox_calls[0]["text"] == "我很喜欢 Grinding Gear Games这次的改动。"
    assert (vox_dir / "0002.wav").is_file()

    # 2. Qwen3-TTS
    qwen_calls: list[dict] = []

    class FakeQwen3:
        def generate_voice_clone(self, **kwargs):
            qwen_calls.append(kwargs)
            return [np.zeros(sr // 2, dtype=np.float32)], sr

    monkeypatch.setattr(qwen3_tts, "_load_model", lambda: FakeQwen3())
    qwen_dir = qwen3_tts.generate_tts(
        translation_file, vocals_dir, session / "qwen", tts_mode="qwen3_xvec", target_language="zh",
    )
    assert len(qwen_calls) == 1
    assert qwen_calls[0]["text"] == "我很喜欢 Grinding Gear Games这次的改动。"
    assert (qwen_dir / "0002.wav").is_file()

    # 3. IndexTTS
    runtime = tmp_path / "indextts_runtime"
    for relative in ("Scripts/python.exe", "bin/python"):
        exe = runtime / "engine" / ".venv" / relative
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.touch()
    weights = runtime / "checkpoints"
    weights.mkdir(exist_ok=True)
    for name in ("config.yaml", "gpt.pth"):
        (weights / name).touch()
    sf.write(runtime / "speaker.wav", np.full(320, 0.1, dtype=np.float32), sr)
    monkeypatch.setenv("INDEXTTS_RUNTIME_DIR", str(runtime))
    monkeypatch.delenv("INDEXTTS_SPEAKER_WAV", raising=False)

    manifests: list[dict] = []

    def fake_run(python, engine, manifest, rt, total, progress_callback, check_cancelled):
        req = json.loads(manifest.read_text(encoding="utf-8"))
        manifests.append(req)
        for job in req["jobs"]:
            sf.write(Path(job["output"]), np.full(160, 0.1, dtype=np.float32), sr)

    monkeypatch.setattr(indextts, "_run_inference", fake_run)
    indextts.generate_tts(translation_file, vocals_dir, session / "index", target_language="zh")
    assert manifests[0]["jobs"][0]["text"] == "我很喜欢 Grinding Gear Games这次的改动。"
    assert manifests[0]["jobs"][1]["text"] == ""
    assert manifests[0]["jobs"][1]["emotion_audio"] is None

    # 原译文文件（字幕来源）保持原样，括号备注不丢失
    assert translation_file.read_text(encoding="utf-8") == raw_text
