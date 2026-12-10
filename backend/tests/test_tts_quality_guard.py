"""TTS 音色一致性体检与渐进自动重抽单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from backend.app.adapters import voxcpm
from backend.app.adapters._tts_quality_guard import (
    ClipMetrics,
    SpeakerVerifier,
    build_group_baselines,
    detect_timbre_outliers,
    guard_and_retry_tts,
)


def _tone(duration_s: float, sr: int = 16000, freq: float = 140.0, amp: float = 0.25) -> np.ndarray:
    """生成带谐波的拟人声波形，确保快速 F0 与 RMS 特征稳定。"""
    t = np.arange(int(round(duration_s * sr)), dtype=np.float32) / sr
    wave = (
        0.65 * np.sin(2 * np.pi * freq * t)
        + 0.25 * np.sin(2 * np.pi * freq * 2.0 * t)
        + 0.10 * np.sin(2 * np.pi * freq * 3.0 * t)
    )
    return (amp * wave).astype(np.float32)


def _unit(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / (float(np.linalg.norm(arr)) + 1e-8)


class _StubVerifier(SpeakerVerifier):
    """可控特征桩：跳过真实 CAM++ 权重，按文件或波形振幅精确返回声纹向量与声学指标。"""

    def __init__(self, file_map: dict[Path, ClipMetrics], wave_fn=None) -> None:
        super().__init__(enable_campplus=False)
        self._file_map = {p.resolve(): m for p, m in file_map.items()}
        self._wave_fn = wave_fn

    @property
    def has_campplus(self) -> bool:
        return True

    def extract_file(self, path: Path) -> ClipMetrics | None:
        return self._file_map.get(path.resolve())

    def extract_wave(self, wav: np.ndarray, sr: int) -> ClipMetrics | None:
        if self._wave_fn is not None:
            return self._wave_fn(wav, sr)
        return super().extract_wave(wav, sr)


def test_detects_random_drift_and_extreme_pitch_distortion_while_preserving_excited_normal(tmp_path):
    """验证能同时检出纯抽风句（#4）和跨语种失真句（#5），且不误杀原声激动但音色正常的句（#6）。"""
    # 构造 7 句同说话人样本：#1~#3 正常，#4 纯抽风，#5 跨语种失真（#36 模型），#6 正常激动（#37 模型），#7 边缘短句（#75 模型）
    items = [{"speaker": "spk-01", "dst": f"第{i}句"} for i in range(1, 8)]
    e_norm = _unit([1.0, 0.0, 0.0, 0.0])
    e_voc = _unit([0.80, 0.60, 0.0, 0.0])  # 与 e_norm 跨语种余弦 = 0.80
    m_norm = _unit([1.0, 0.2, 0.0])

    tts_metrics = {
        1: ClipMetrics(emb=_unit([0.99, 0.14, 0.0, 0.0]), mfcc=m_norm, rms=0.041, f0=135.0, voiced_ms=2500, duration_ms=3000),
        2: ClipMetrics(emb=_unit([0.99, 0.10, 0.0, 0.0]), mfcc=m_norm, rms=0.040, f0=138.0, voiced_ms=2600, duration_ms=3100),
        3: ClipMetrics(emb=_unit([0.99, 0.12, 0.0, 0.0]), mfcc=m_norm, rms=0.042, f0=132.0, voiced_ms=2800, duration_ms=3200),
        # #4 纯采样抽风（类似 Talkative Tri #18）
        4: ClipMetrics(emb=_unit([0.58, 0.0, 0.81, 0.0]), mfcc=_unit([0.75, 0.66, 0.0]), rms=0.014, f0=225.0, voiced_ms=2400, duration_ms=3000),
        # #5 极端高音诱发跨语种失真（类似 Talkative Tri #36：camp_tts≈0.74 但 camp_own 暴跌且 mfcc=0.89 / f0 偏高）
        5: ClipMetrics(emb=_unit([0.74, -0.40, 0.54, 0.0]), mfcc=_unit([0.89, 0.45, 0.0]), rms=0.040, f0=210.0, voiced_ms=2200, duration_ms=2800),
        # #6 正常激动句（类似 Talkative Tri #37：原声与 TTS 都 180Hz，但声纹与跨语种相似度均高）
        6: ClipMetrics(emb=_unit([0.97, 0.20, 0.10, 0.0]), mfcc=m_norm, rms=0.041, f0=182.0, voiced_ms=2400, duration_ms=2900),
        # #7 边缘句（类似 Talkative Tri #75：跨语种偏低但主声纹 0.82 且 mfcc/rms/f0 全正常，不应重抽）
        7: ClipMetrics(emb=_unit([0.82, -0.57, 0.0, 0.0]), mfcc=m_norm, rms=0.041, f0=125.0, voiced_ms=1800, duration_ms=2200),
    }
    voc_metrics = {
        1: ClipMetrics(emb=e_voc, mfcc=m_norm, rms=0.040, f0=130.0, voiced_ms=3200, duration_ms=3600),
        2: ClipMetrics(emb=e_voc, mfcc=m_norm, rms=0.040, f0=132.0, voiced_ms=3500, duration_ms=3900),
        3: ClipMetrics(emb=e_voc, mfcc=m_norm, rms=0.040, f0=128.0, voiced_ms=3400, duration_ms=3800),
        4: ClipMetrics(emb=e_voc, mfcc=m_norm, rms=0.040, f0=126.0, voiced_ms=3300, duration_ms=3700),
        5: ClipMetrics(emb=e_voc, mfcc=m_norm, rms=0.045, f0=210.0, voiced_ms=2900, duration_ms=3300),
        6: ClipMetrics(emb=e_voc, mfcc=m_norm, rms=0.045, f0=178.0, voiced_ms=3100, duration_ms=3500),
        7: ClipMetrics(emb=e_voc, mfcc=m_norm, rms=0.040, f0=126.0, voiced_ms=2600, duration_ms=3000),
    }

    baselines, idx_to_group = build_group_baselines(items, tts_metrics, voc_metrics, None)
    outliers = detect_timbre_outliers(items, tts_metrics, voc_metrics, baselines, idx_to_group)
    flagged = {o.index for o in outliers}

    assert 4 in flagged
    assert 5 in flagged
    assert 6 not in flagged
    assert 7 not in flagged
    assert 1 not in flagged and 2 not in flagged and 3 not in flagged


def test_progressive_retry_early_stops_on_own_ref_and_escalates_to_anchor_when_needed(tmp_path):
    """验证两级渐进重抽：#5 仅用原参考第 1 次即达标早停；#6 第 1 次仍偏离时第 2 次自动拼常态锚点并拉回。"""
    sr = 16000
    vocals_dir = tmp_path / "vocals"
    tts_dir = tmp_path / "tts"
    vocals_dir.mkdir()
    tts_dir.mkdir()

    items = [{"speaker": "spk-01", "dst": f"句子 {i}"} for i in range(1, 7)]
    for i in range(1, 7):
        sf.write(vocals_dir / f"{i:04d}.wav", _tone(3.5, sr, freq=130.0 if i != 6 else 210.0), sr)
        sf.write(tts_dir / f"{i:04d}.wav", _tone(2.5, sr, freq=135.0), sr)

    e_norm = _unit([1.0, 0.0, 0.0, 0.0])
    e_voc = _unit([0.85, 0.52, 0.0, 0.0])
    m_norm = _unit([1.0, 0.2, 0.0])

    file_map: dict[Path, ClipMetrics] = {}
    for i in (1, 2, 3, 4):
        file_map[tts_dir / f"{i:04d}.wav"] = ClipMetrics(e_norm, m_norm, 0.040, 135.0, 2400, 2500)
        file_map[vocals_dir / f"{i:04d}.wav"] = ClipMetrics(e_voc, m_norm, 0.040, 130.0, 3400, 3500)
    # #5：原参考抽风；#6：原声极高音导致跨语种失真（方向与 #5 正交避免假均值聚合）
    file_map[tts_dir / "0005.wav"] = ClipMetrics(_unit([0.55, 0.0, 0.83, 0.0]), _unit([0.78, 0.62, 0.0]), 0.015, 225.0, 2200, 2500)
    file_map[vocals_dir / "0005.wav"] = ClipMetrics(e_voc, m_norm, 0.040, 128.0, 3300, 3500)
    file_map[tts_dir / "0006.wav"] = ClipMetrics(_unit([0.74, -0.45, 0.0, 0.50]), _unit([0.89, 0.45, 0.0]), 0.040, 210.0, 2200, 2500)
    file_map[vocals_dir / "0006.wav"] = ClipMetrics(e_voc, m_norm, 0.045, 210.0, 3000, 3500)

    calls: list[tuple[int, str, int, float]] = []

    def synth_candidate(idx: int, ref_path: Path, attempt: int, cfg_delta: float):
        calls.append((idx, ref_path.name, attempt, cfg_delta))
        # 用不同振幅编码模拟候选质量：0.9=极佳，0.2=仍偏离
        if idx == 5 and attempt == 1:
            return _tone(2.2, sr, freq=136.0, amp=0.9), sr
        if idx == 6 and attempt == 1:
            return _tone(2.2, sr, freq=210.0, amp=0.2), sr
        if idx == 6 and attempt == 2:
            # 确认第 2 次自动升级为锚点拼接参考（时长显著长于单句 3.5s）
            assert ref_path.name.startswith("anchored_")
            assert sf.info(ref_path).duration > 5.0
            return _tone(2.2, sr, freq=175.0, amp=0.9), sr
        return _tone(2.2, sr, freq=135.0, amp=0.9), sr

    def wave_eval(wav: np.ndarray, sample_rate: int) -> ClipMetrics:
        if float(np.max(np.abs(wav))) > 0.5:
            return ClipMetrics(_unit([0.98, 0.18, 0.0, 0.0]), m_norm, 0.041, 140.0, 2100, 2200)
        return ClipMetrics(_unit([0.72, -0.42, 0.0, 0.55]), _unit([0.88, 0.47, 0.0]), 0.040, 210.0, 2100, 2200)

    verifier = _StubVerifier(file_map, wave_fn=wave_eval)
    report_path = tmp_path / "metadata" / "tts_quality_guard.json"
    summary = guard_and_retry_tts(
        items,
        vocals_dir,
        tts_dir,
        tmp_path,
        resolve_reference=lambda i: (vocals_dir / f"{i:04d}.wav", True),
        synthesize_candidate=synth_candidate,
        verifier=verifier,
        max_retries=3,
        report_path=report_path,
    )

    assert summary.detected_count == 2
    assert summary.repaired_count == 2
    assert report_path.is_file()

    rec_by_idx = {r.index: r for r in summary.records}
    # #5 第 1 次用原参考即早停，不启用锚点
    assert rec_by_idx[5].attempts == 1
    assert rec_by_idx[5].used_anchor is False
    # #6 第 1 次失败，第 2 次自动启用常态锚点并早停
    assert rec_by_idx[6].attempts == 2
    assert rec_by_idx[6].used_anchor is True
    assert rec_by_idx[6].after_camp_tts > rec_by_idx[6].before_camp_tts


def test_unconfirmed_multi_speaker_second_person_not_falsely_flagged(tmp_path):
    """未开启分人时，若某句原声本身远离全片原声质心（另一说话人），不应误判为音色漂移。"""
    items = [{"speaker": "1", "dst": f"第{i}句"} for i in range(1, 6)]
    e_a = _unit([1.0, 0.0, 0.0, 0.0])
    e_b = _unit([0.0, 0.0, 1.0, 0.0])
    m_a = _unit([1.0, 0.1, 0.0])
    m_b = _unit([0.1, 1.0, 0.0])

    tts_metrics = {
        1: ClipMetrics(e_a, m_a, 0.040, 130.0, 2500, 3000),
        2: ClipMetrics(e_a, m_a, 0.040, 132.0, 2500, 3000),
        3: ClipMetrics(e_a, m_a, 0.040, 128.0, 2500, 3000),
        4: ClipMetrics(e_a, m_a, 0.040, 131.0, 2500, 3000),
        # 第 5 句是另一位女声说话人：其 TTS 与自身原声匹配度高（0.90），只是远离 A 的质心
        5: ClipMetrics(_unit([0.0, 0.1, 0.99, 0.0]), m_b, 0.042, 230.0, 2500, 3000),
    }
    voc_metrics = {
        1: ClipMetrics(e_a, m_a, 0.040, 128.0, 3000, 3400),
        2: ClipMetrics(e_a, m_a, 0.040, 130.0, 3000, 3400),
        3: ClipMetrics(e_a, m_a, 0.040, 126.0, 3000, 3400),
        4: ClipMetrics(e_a, m_a, 0.040, 129.0, 3000, 3400),
        5: ClipMetrics(e_b, m_b, 0.042, 225.0, 3000, 3400),
    }

    baselines, idx_to_group = build_group_baselines(items, tts_metrics, voc_metrics, None)
    outliers = detect_timbre_outliers(items, tts_metrics, voc_metrics, baselines, idx_to_group)
    assert outliers == []


def test_voxcpm_generate_tts_triggers_timbre_guard_and_writes_report(monkeypatch, tmp_path):
    """验证 VoxCPM2 主流程在生成 >=4 句时自动触发音色质检，并写出质检报告文件。"""
    sr = 16000
    session = tmp_path / "session"
    vocals_dir = session / "segments" / "vocals"
    vocals_dir.mkdir(parents=True)
    for i in range(1, 5):
        sf.write(vocals_dir / f"{i:04d}.wav", _tone(3.5, sr, freq=140.0), sr)

    translation_file = tmp_path / "translation.zh.json"
    translation_file.write_text(
        json.dumps(
            {
                "translation": [
                    {"src": f"Sentence {i}.", "dst": f"第{i}句。", "start_time": i * 4000, "end_time": i * 4000 + 3500, "speaker": "spk-01"}
                    for i in range(1, 5)
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    class FakeVoxCPM:
        tts_model = SimpleNamespace(sample_rate=sr)

        def generate(self, **kwargs):
            return _tone(2.0, sr, freq=140.0)

    monkeypatch.setattr(voxcpm, "_load_model", lambda: FakeVoxCPM())
    # 确保单测在纯 CPU 环境不依赖本地 CAM++ 文件也能顺畅走通降级路径
    monkeypatch.setenv("SPEAKER_DIARIZATION_DIR", str(tmp_path / "missing-campplus"))

    out_dir = voxcpm.generate_tts(
        translation_file, vocals_dir, session, tts_mode="controllable_clone", timbre_guard=True,
    )
    assert len(list(out_dir.glob("*.wav"))) == 4
    report_file = session / "metadata" / "tts_quality_guard.json"
    assert report_file.is_file()
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["checked_clips"] == 4
    assert report["verifier_mode"] == "acoustic_only"
