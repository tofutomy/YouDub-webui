"""短句参考音频扩窗与同人边界保护单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from backend.app.adapters import voxcpm
from backend.app.adapters._tts_reference import ReferenceWindowResolver


def _voice_tone(duration_s: float, sr: int = 16000, freq: float = 150.0, amp: float = 0.2) -> np.ndarray:
    """生成带谐波的拟人声波形，确保 MFCC 与 F0 特征稳定可测。"""
    t = np.arange(int(round(duration_s * sr)), dtype=np.float32) / sr
    wave = (
        0.65 * np.sin(2 * np.pi * freq * t)
        + 0.25 * np.sin(2 * np.pi * freq * 2.0 * t)
        + 0.10 * np.sin(2 * np.pi * freq * 3.0 * t)
    )
    return (amp * wave).astype(np.float32)


def test_short_reference_expands_with_adjacent_same_speaker_and_keeps_current_at_tail(tmp_path):
    """短句（有效语音不足 3.2s）应拼入紧邻同人前句并把本句放在末尾；长句不扩窗。"""
    sr = 16000
    session = tmp_path / "session"
    vocals_dir = session / "segments" / "vocals"
    vocals_dir.mkdir(parents=True)

    # 第 1 句长 4.0s（低幅值 0.12），第 2 句短 1.6s（高幅值 0.35 便于验证本句位于末尾），第 3 句长 4.0s
    sf.write(vocals_dir / "0001.wav", _voice_tone(4.0, sr, freq=150.0, amp=0.12), sr)
    sf.write(vocals_dir / "0002.wav", _voice_tone(1.6, sr, freq=155.0, amp=0.35), sr)
    sf.write(vocals_dir / "0003.wav", _voice_tone(4.0, sr, freq=150.0, amp=0.15), sr)

    items = [
        {"start_time": 0, "end_time": 4000, "speaker": "A", "dst": "第一句"},
        {"start_time": 4100, "end_time": 5700, "speaker": "A", "dst": "短的第二句"},
        {"start_time": 5800, "end_time": 9800, "speaker": "A", "dst": "第三句"},
    ]

    with ReferenceWindowResolver(
        items, vocals_dir, session, enabled=True, min_reference_ms=1200,
    ) as resolver:
        ref1, unmodified1 = resolver.resolve(1)
        ref2, unmodified2 = resolver.resolve(2)
        ref3, unmodified3 = resolver.resolve(3)

        # 第 1、3 句有效语音均 >= 3.2s，不扩窗
        assert unmodified1 is True and ref1 == vocals_dir / "0001.wav"
        assert unmodified3 is True and ref3 == vocals_dir / "0003.wav"

        # 第 2 句应扩窗到约 5.5s，且末尾段（高幅值 0.35）属于本句以保留本句情绪
        assert unmodified2 is False
        assert ref2 != vocals_dir / "0002.wav"
        merged, merged_sr = sf.read(ref2, dtype="float32")
        assert merged_sr == sr
        assert 5.0 <= len(merged) / sr <= 5.8
        head_rms = float(np.sqrt(np.mean(merged[:sr] ** 2)))
        tail_rms = float(np.sqrt(np.mean(merged[-sr:] ** 2)))
        assert tail_rms > head_rms * 2.0


def test_short_reference_window_blocks_speaker_change_turn_marker_gap_and_pitch_jump(tmp_path):
    """不同 speaker 标签、YouTube 换人标记（>>）、长静音与明显不同音高均不得跨界拼接。"""
    sr = 16000
    session = tmp_path / "session"
    vocals_dir = session / "segments" / "vocals"
    metadata_dir = session / "metadata"
    vocals_dir.mkdir(parents=True)
    metadata_dir.mkdir(parents=True)

    # 写入 YouTube 换人标记：落在第 3→4 句边界（9100ms）附近
    (metadata_dir / "source.en.info.json").write_text('{"kind":"automatic"}', encoding="utf-8")
    (metadata_dir / "source.en.vtt").write_text(
        "WEBVTT\n\n00:00:09.100 --> 00:00:10.500\n \n&gt;&gt; Speaker switched.\n",
        encoding="utf-8",
    )

    sf.write(vocals_dir / "0001.wav", _voice_tone(4.0, sr, freq=140.0), sr)
    sf.write(vocals_dir / "0002.wav", _voice_tone(1.6, sr, freq=145.0), sr)  # speaker 不同
    sf.write(vocals_dir / "0003.wav", _voice_tone(4.0, sr, freq=145.0), sr)  # 与第 2 句隔长静音 3s
    sf.write(vocals_dir / "0004.wav", _voice_tone(1.6, sr, freq=145.0), sr)  # 与第 3 句隔 >>，与第 5 句隔音高跳变
    sf.write(vocals_dir / "0005.wav", _voice_tone(4.0, sr, freq=290.0), sr)  # 女声/明显不同基频 290Hz

    items = [
        {"start_time": 0, "end_time": 4000, "speaker": "A"},
        {"start_time": 4100, "end_time": 5700, "speaker": "B"},
        {"start_time": 9000, "end_time": 13000, "speaker": "B"},
        {"start_time": 9100, "end_time": 10700, "speaker": "B"},
        {"start_time": 10800, "end_time": 14800, "speaker": "B"},
    ]

    with ReferenceWindowResolver(
        items, vocals_dir, session, enabled=True, min_reference_ms=1200,
    ) as resolver:
        # 第 2 句：前句 speaker 不同，后句间隔 3300ms > 1500ms -> 不应扩窗
        ref2, unmodified2 = resolver.resolve(2)
        assert unmodified2 is True
        assert ref2 == vocals_dir / "0002.wav"

        # 第 4 句：前句隔 >> 换人标记，后句基频 290Hz vs 145Hz（比例 2.0 > 1.55）-> 不应扩窗
        ref4, unmodified4 = resolver.resolve(4)
        assert unmodified4 is True
        assert ref4 == vocals_dir / "0004.wav"


def test_voxcpm_generate_tts_respects_short_ref_window_toggle_and_hifi_prompt_alignment(monkeypatch, tmp_path):
    """验证 VoxCPM 开关行为：开启时短句扩窗且 Hi-Fi 保持 prompt 为本句；关闭时原样传本句参考。"""
    sr = 16000
    session = tmp_path / "session"
    vocals_dir = session / "segments" / "vocals"
    vocals_dir.mkdir(parents=True)

    sf.write(vocals_dir / "0001.wav", _voice_tone(4.0, sr, freq=150.0), sr)
    sf.write(vocals_dir / "0002.wav", _voice_tone(1.6, sr, freq=155.0), sr)

    translation_file = tmp_path / "translation.zh.json"
    translation_file.write_text(
        json.dumps(
            {
                "translation": [
                    {"src": "First long sentence.", "dst": "第一句长句。", "start_time": 0, "end_time": 4000, "speaker": "A"},
                    {"src": "Short line.", "dst": "短句。", "start_time": 4100, "end_time": 5700, "speaker": "A"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    calls: list[dict] = []

    class FakeVoxCPM:
        tts_model = SimpleNamespace(sample_rate=sr)

        def generate(self, **kwargs):
            ref_dur = sf.info(kwargs["reference_wav_path"]).duration
            calls.append({**kwargs, "_ref_dur": ref_dur})
            return np.zeros(sr // 2, dtype=np.float32)

    monkeypatch.setattr(voxcpm, "_load_model", lambda: FakeVoxCPM())

    # 1. 默认开启 + Hi-Fi：第 2 句 reference_wav_path 应扩窗（>4s），而 prompt_wav_path 保持原 0002.wav 匹配原文
    out_on = voxcpm.generate_tts(
        translation_file, vocals_dir, session, tts_mode="hifi_clone", short_ref_window=True,
    )
    assert (out_on / "0002.wav").is_file()
    assert calls[1]["prompt_wav_path"] == str(vocals_dir / "0002.wav")
    assert calls[1]["prompt_text"] == "Short line."
    assert calls[1]["reference_wav_path"] != str(vocals_dir / "0002.wav")
    assert calls[1]["_ref_dur"] > 4.5

    # 2. 关闭开关：第 2 句原样使用 0002.wav，不扩窗
    calls.clear()
    for wav in out_on.glob("*.wav"):
        wav.unlink()
    voxcpm.generate_tts(
        translation_file, vocals_dir, session, tts_mode="controllable_clone", short_ref_window=False,
    )
    assert calls[1]["reference_wav_path"] == str(vocals_dir / "0002.wav")
    assert calls[1]["_ref_dur"] < 2.0


def test_short_reference_never_borrows_another_speaker_or_unconfirmed_default(tmp_path):
    for number, duration in enumerate((4.0, 0.75, 0.8, 3.0), 1):
        sf.write(tmp_path / f"{number:04d}.wav", _voice_tone(duration), 16000)
    rows = [{"speaker": speaker} for speaker in ("spk-01", "spk-02", "spk-03", "spk-02")]

    with ReferenceWindowResolver(rows, tmp_path, None, enabled=False) as resolver:
        assert resolver.resolve(2) == (tmp_path / "0002.wav", True)
        with pytest.raises(ValueError, match="第 2 句"):
            (tmp_path / "0002.wav").rename(tmp_path / "removed.wav")
            resolver.resolve(2)
    (tmp_path / "removed.wav").rename(tmp_path / "0002.wav")
    with ReferenceWindowResolver(rows, tmp_path, None, enabled=True) as resolver:
        assert resolver.resolve(2) == (tmp_path / "0004.wav", False)
        assert resolver.resolve(3) == (tmp_path / "0003.wav", True)

    for row in rows:
        row["speaker"] = "1"
    with ReferenceWindowResolver(rows, tmp_path, None, enabled=True) as resolver:
        assert resolver.resolve(2) == (tmp_path / "0002.wav", True)
