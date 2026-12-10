"""TTS 逐句克隆音色一致性体检与渐进自动重抽模块。

逐句零样本克隆（如 VoxCPM2）保留了原句情绪，但偶发会出现两类异常：
1. 采样随机漂移：原句参考正常，但模型偶发抽风导致音高飙升、响度塌陷或音色突变；
2. 极端参考诱发漂移：原句处于极高音喊叫/大笑等状态，单靠本句参考导致模型锁错声线。

本模块在整片逐句合成完毕、TTS 模型尚未释放显存时执行轻量后置质检：
- 优先使用本机已有的中英双语 CAM++（192 维声纹）批量提取特征并按说话人分组建立
  稳健音色质心，结合跨语种声纹相似度、MFCC 频谱、响度与相对基频比精准检出明显
  漂移句（跳过边缘句，避免无效耗时）；
- 未安装 CAM++ 权重时自动降级为纯声学（MFCC + RMS + 相对 F0）质检；
- 仅对命中的异常句执行两级渐进重抽（先原参考换种子重抽，若仍偏离则在本句参考前
  拼入同说话人常态声纹锚点并把本句放在末尾保留情绪），择优写回。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import logging
from math import gcd
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any, Callable

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from ..config import DATA_DIR
from ._tts_reference import (
    DEFAULT_JOIN_GAP_MS,
    DEFAULT_VOICED_RMS_THRESHOLD,
    _speaker_label,
    measure_voiced_ms,
    trim_edge_silence,
)

logger = logging.getLogger(__name__)

# 默认质检与重抽参数（均可通过环境变量微调）
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_OUTLIER_RATIO = 0.12
DEFAULT_MIN_MAX_OUTLIERS = 8
DEFAULT_MIN_GROUP_SIZE = 4
DEFAULT_ANCHOR_MAX_MS = 3500
DEFAULT_ANCHORED_REF_MAX_MS = 9500
_CAMPPLUS_SR = 16000
_CAMPPLUS_MAX_SEC = 6


def is_timbre_guard_enabled() -> bool:
    """检查环境变量是否启用 TTS 音色一致性自动质检（默认开启）。"""
    raw = os.getenv("TTS_TIMBRE_GUARD", "on").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _to_16k_clipped(mono: np.ndarray, sr: int, max_sec: int = _CAMPPLUS_MAX_SEC) -> np.ndarray:
    """先截断到前 max_sec 秒再一次性降采样到 16kHz，供 F0/MFCC/CAM++ 共用，大幅降低 CPU 开销。"""
    max_in = int(sr * max_sec)
    seg = mono[:max_in] if len(mono) > max_in else mono
    if sr == _CAMPPLUS_SR:
        return seg.astype(np.float32, copy=False)
    g = gcd(sr, _CAMPPLUS_SR)
    return resample_poly(seg, _CAMPPLUS_SR // g, sr // g).astype(np.float32)


def _fast_median_f0_16k(y16: np.ndarray, max_frames: int = 80) -> float:
    """基于 16kHz 波形用 FFT 自相关快速估计有声段中位基频 F0。"""
    fs = _CAMPPLUS_SR
    win_len = int(fs * 0.04)  # 640 samples
    hop = int(fs * 0.02)      # 320 samples
    if len(y16) < win_len * 2:
        return 0.0
    total_frames = (len(y16) - win_len) // hop
    if total_frames < 2:
        return 0.0
    stride = max(1, total_frames // max_frames)
    starts = list(range(0, total_frames * hop, stride * hop))[:max_frames]

    rms_vals = [float(np.sqrt(np.mean(y16[s : s + win_len] ** 2) + 1e-12)) for s in starts]
    ref_rms = float(np.percentile(rms_vals, 85)) if rms_vals else 0.0
    if ref_rms < 0.005:
        return 0.0

    threshold = max(0.004, ref_rms * 0.15)
    nfft = 1024
    lag_min = max(2, int(fs / 380))
    lag_max = min(win_len - 2, int(fs / 50))
    if lag_max <= lag_min + 2:
        return 0.0

    f0s: list[float] = []
    for s, r in zip(starts, rms_vals):
        if r < threshold:
            continue
        seg = y16[s : s + win_len]
        seg = seg - np.mean(seg)
        ac = np.fft.irfft(np.abs(np.fft.rfft(seg, n=nfft)) ** 2)
        ac0 = float(ac[0])
        if ac0 <= 1e-10:
            continue
        sub = ac[lag_min:lag_max] / ac0
        pk_idx = int(np.argmax(sub))
        if float(sub[pk_idx]) >= 0.30:
            f0s.append(fs / (lag_min + pk_idx))
    if len(f0s) < 2:
        return 0.0
    return float(np.median(f0s))


def _fast_mfcc_vec_16k(y16: np.ndarray) -> np.ndarray | None:
    """基于 16kHz 波形提取有声段 MFCC 1..13 单位均值向量。"""
    if y16.size == 0:
        return None
    try:
        import librosa
    except ImportError:
        return None

    step = int(_CAMPPLUS_SR * 0.02)
    count = len(y16) // step
    if count < 4:
        return None
    frames = y16[: count * step].reshape(count, step)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    voiced_idx = np.where(rms > DEFAULT_VOICED_RMS_THRESHOLD)[0]
    if len(voiced_idx) < 4:
        return None
    voiced_wav = frames[voiced_idx].reshape(-1)
    if len(voiced_wav) < 512:
        return None

    mfcc = librosa.feature.mfcc(
        y=voiced_wav, sr=_CAMPPLUS_SR, n_mfcc=14, n_fft=512, hop_length=160,
    )[1:]
    vec = np.mean(mfcc, axis=1).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return None
    return vec / norm


@dataclass
class ClipMetrics:
    """单条音频切片的声纹与基础声学特征。"""

    emb: np.ndarray | None
    mfcc: np.ndarray | None
    rms: float
    f0: float
    voiced_ms: int
    duration_ms: int


@dataclass
class GroupBaseline:
    """同一说话人分组的稳健音色与声学基线。"""

    speaker_key: str
    confirmed_speaker: bool
    tts_centroid: np.ndarray | None
    voc_centroid: np.ndarray | None
    mfcc_centroid: np.ndarray | None
    med_camp_tts: float
    med_camp_own: float
    med_rms: float
    med_f0: float
    med_voc_f0: float
    anchor_index: int | None


@dataclass
class OutlierCandidate:
    """被检出的疑似音色漂移句及其诊断指标。"""

    index: int
    speaker_key: str
    reasons: list[str]
    severity: float
    initial_score: float
    camp_tts: float
    camp_own: float
    mfcc_cos: float
    rms_ratio: float
    f0: float
    ref_f0: float


@dataclass
class RetryRecord:
    """单句自动重抽修复记录。"""

    index: int
    reasons: list[str]
    attempts: int
    used_anchor: bool
    improved: bool
    before_score: float
    after_score: float
    before_camp_tts: float
    after_camp_tts: float
    before_camp_own: float
    after_camp_own: float
    before_rms_ratio: float
    after_rms_ratio: float


@dataclass
class GuardSummary:
    """整片音色质检与重抽汇总结果。"""

    total_clips: int = 0
    checked_clips: int = 0
    verifier_mode: str = "acoustic_only"
    detected_count: int = 0
    repaired_count: int = 0
    elapsed_scan_s: float = 0.0
    elapsed_retry_s: float = 0.0
    records: list[RetryRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_clips": self.total_clips,
            "checked_clips": self.checked_clips,
            "verifier_mode": self.verifier_mode,
            "detected_count": self.detected_count,
            "repaired_count": self.repaired_count,
            "elapsed_scan_s": round(self.elapsed_scan_s, 2),
            "elapsed_retry_s": round(self.elapsed_retry_s, 2),
            "records": [
                {
                    "index": r.index,
                    "reasons": r.reasons,
                    "attempts": r.attempts,
                    "used_anchor": r.used_anchor,
                    "improved": r.improved,
                    "before_score": round(r.before_score, 4),
                    "after_score": round(r.after_score, 4),
                    "before_camp_tts": round(r.before_camp_tts, 3),
                    "after_camp_tts": round(r.after_camp_tts, 3),
                    "before_camp_own": round(r.before_camp_own, 3),
                    "after_camp_own": round(r.after_camp_own, 3),
                    "before_rms_ratio": round(r.before_rms_ratio, 2),
                    "after_rms_ratio": round(r.after_rms_ratio, 2),
                }
                for r in self.records
            ],
        }


class SpeakerVerifier:
    """声纹与声学特征提取器：优先加载本地 CAM++（支持批量推理），缺失时自动降级纯声学特征。"""

    def __init__(self, *, weights_path: Path | None = None, enable_campplus: bool = True) -> None:
        self._weights_path = weights_path or (
            Path(os.getenv("SPEAKER_DIARIZATION_DIR") or DATA_DIR / "3d-speaker").expanduser()
            / "campplus_cn_en_common.pt"
        )
        self._enable_campplus = enable_campplus
        self._embedder = None
        self._device = "cpu"
        self._fbank = None
        self._loaded = False

    @property
    def has_campplus(self) -> bool:
        self._ensure_loaded()
        return self._embedder is not None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self._enable_campplus or not self._weights_path.is_file():
            return
        try:
            import torch
            from funasr.models.campplus.model import CAMPPlus
            from torchaudio.compliance.kaldi import fbank

            device = "cuda" if os.getenv("DEVICE", "").lower() != "cpu" and torch.cuda.is_available() else "cpu"
            model = CAMPPlus(feat_dim=80, embedding_size=192)
            state = torch.load(self._weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            self._embedder = model.to(device).eval()
            self._device = device
            self._fbank = fbank
        except Exception as exc:
            logger.warning("CAM++ 声纹模型加载失败，自动降级为纯声学质检：%s", exc)
            self._embedder = None

    def close(self) -> None:
        """释放 CAM++ 模型与显存。"""
        if self._embedder is None:
            return
        self._embedder = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def __enter__(self) -> "SpeakerVerifier":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _compute_fbank_16k(self, y16: np.ndarray):
        import torch

        if len(y16) < 4000:
            y16 = np.resize(y16, 4000)
        pcm = torch.from_numpy(y16).unsqueeze(0)
        feats = self._fbank(pcm, num_mel_bins=80, dither=0)
        return feats - feats.mean(dim=0)

    def _extract_emb_16k(self, y16: np.ndarray) -> np.ndarray | None:
        self._ensure_loaded()
        if self._embedder is None or self._fbank is None:
            return None
        import torch

        feats = self._compute_fbank_16k(y16)
        with torch.inference_mode():
            emb = self._embedder(feats.unsqueeze(0).to(self._device)).squeeze(0).cpu().numpy()
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-8:
            return None
        return (emb / norm).astype(np.float32)

    def _extract_embs_batch_16k(self, waves_16k: list[np.ndarray]) -> list[np.ndarray | None]:
        """逐条无零填充执行 CAM++ 推理（保持统计池化数值完全精确，182 条在 GPU 上仅耗时约 0.5 秒）。"""
        self._ensure_loaded()
        if self._embedder is None or self._fbank is None or not waves_16k:
            return [None] * len(waves_16k)
        import torch

        # 注意：CAMPPlus 内部对时间维做全局均值/标准差池化且无 mask，不能对不同长度的句子做尾部补零批处理，
        # 否则补零会污染短句声纹；按单条无填充推理在 CUDA 上同样极快且数值完全精确。
        results: list[np.ndarray | None] = []
        with torch.inference_mode():
            for y in waves_16k:
                feats = self._compute_fbank_16k(y)
                emb = self._embedder(feats.unsqueeze(0).to(self._device)).squeeze(0).cpu().numpy()
                norm = float(np.linalg.norm(emb))
                results.append((emb / norm).astype(np.float32) if norm > 1e-8 else None)
        return results

    def _prepare_wave_acoustics(self, wav: np.ndarray, sr: int) -> tuple[np.ndarray, float, float, np.ndarray | None, int, int] | None:
        if wav.size == 0 or sr <= 0:
            return None
        mono = wav.mean(axis=1) if wav.ndim > 1 else wav
        mono = mono.astype(np.float32, copy=False)
        duration_ms = round(len(mono) * 1000 / sr)
        trimmed = trim_edge_silence(mono, sr)
        if len(trimmed) < int(sr * 0.25):
            return None
        voiced_ms = measure_voiced_ms(trimmed, sr)
        if voiced_ms < 200:
            return None
        rms = float(np.sqrt(np.mean(trimmed * trimmed) + 1e-12))
        # 一次性截断并降采样到 16kHz，供 F0 / MFCC / CAM++ 三者复用
        y16 = _to_16k_clipped(trimmed, sr)
        f0 = _fast_median_f0_16k(y16)
        mfcc = _fast_mfcc_vec_16k(y16)
        return y16, rms, f0, mfcc, voiced_ms, duration_ms

    def extract_wave(self, wav: np.ndarray, sr: int) -> ClipMetrics | None:
        """直接从内存波形提取特征（用于重抽候选即时打分，避免额外落盘再读）。"""
        prepared = self._prepare_wave_acoustics(wav, sr)
        if prepared is None:
            return None
        y16, rms, f0, mfcc, voiced_ms, duration_ms = prepared
        emb = self._extract_emb_16k(y16)
        return ClipMetrics(
            emb=emb,
            mfcc=mfcc,
            rms=rms,
            f0=f0,
            voiced_ms=voiced_ms,
            duration_ms=duration_ms,
        )

    def extract_file(self, path: Path) -> ClipMetrics | None:
        """从单条 WAV 文件提取声纹与声学特征。"""
        if not path.is_file():
            return None
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
        except (OSError, RuntimeError, ValueError):
            return None
        return self.extract_wave(data.mean(axis=1), sr)

    def extract_files_batch(self, paths: dict[int, Path]) -> dict[int, ClipMetrics]:
        """批量读取并提取多条 WAV 文件的特征（CAM++ 走批量推理，显著加快全片体检速度）。"""
        self._ensure_loaded()
        if self._embedder is None:
            # 未启用 CAM++ 时直接逐条走基础提取（兼容测试桩覆写 extract_file）
            out: dict[int, ClipMetrics] = {}
            for idx, path in paths.items():
                m = self.extract_file(path)
                if m is not None:
                    out[idx] = m
            return out

        valid_ids: list[int] = []
        waves_16k: list[np.ndarray] = []
        meta_list: list[tuple[float, float, np.ndarray | None, int, int]] = []
        for idx, path in paths.items():
            if not path.is_file():
                continue
            try:
                data, sr = sf.read(path, dtype="float32", always_2d=True)
            except (OSError, RuntimeError, ValueError):
                continue
            prepared = self._prepare_wave_acoustics(data.mean(axis=1), sr)
            if prepared is None:
                continue
            y16, rms, f0, mfcc, voiced_ms, duration_ms = prepared
            valid_ids.append(idx)
            waves_16k.append(y16)
            meta_list.append((rms, f0, mfcc, voiced_ms, duration_ms))

        embs = self._extract_embs_batch_16k(waves_16k)
        result: dict[int, ClipMetrics] = {}
        for idx, emb, (rms, f0, mfcc, voiced_ms, duration_ms) in zip(valid_ids, embs, meta_list):
            result[idx] = ClipMetrics(
                emb=emb,
                mfcc=mfcc,
                rms=rms,
                f0=f0,
                voiced_ms=voiced_ms,
                duration_ms=duration_ms,
            )
        return result


def _robust_centroid(vectors: list[np.ndarray]) -> np.ndarray | None:
    """剔除最偏离的 15% 极值后计算单位质心，避免偶发漂移句污染说话人基准。"""
    if not vectors:
        return None
    mat = np.stack(vectors).astype(np.float32)
    initial = mat.mean(axis=0)
    norm = float(np.linalg.norm(initial))
    if norm <= 1e-8:
        return None
    initial /= norm
    if len(vectors) >= 5:
        sims = mat @ initial
        keep = max(4, int(round(len(vectors) * 0.85)))
        top_idx = np.argsort(sims)[-keep:]
        centroid = mat[top_idx].mean(axis=0)
    else:
        centroid = initial
    norm2 = float(np.linalg.norm(centroid))
    if norm2 <= 1e-8:
        return None
    return (centroid / norm2).astype(np.float32)


def _cosine(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))


def _resolve_speaker_groups(
    items: list[dict[str, Any]],
    session: Path | None,
) -> tuple[dict[str, list[int]], dict[str, bool]]:
    """将译文序号按说话人分组，同时标记该组说话人标签是否经过显式分人确认。"""
    has_explicit_one = False
    if session is not None and any(_speaker_label(it) == "1" for it in items):
        try:
            asr = json.loads((session / "metadata" / "asr_fixed.json").read_text(encoding="utf-8"))
            has_explicit_one = any(
                _speaker_label(row) == "1" for row in asr["result"]["utterances"]
            )
        except (OSError, ValueError, KeyError, TypeError):
            has_explicit_one = False

    groups: dict[str, list[int]] = defaultdict(list)
    confirmed: dict[str, bool] = {}
    for idx, item in enumerate(items, start=1):
        label = _speaker_label(item)
        if label and label.startswith("unknown-"):
            # 未能归属到具体说话人的片段不参与组内对比
            continue
        if not label:
            key = "__default__"
            is_conf = False
        elif label == "1" and not has_explicit_one:
            key = "__default__"
            is_conf = False
        else:
            key = label
            is_conf = True
        groups[key].append(idx)
        confirmed[key] = is_conf
    return groups, confirmed


def _select_anchor_index(
    indices: list[int],
    voc_metrics: dict[int, ClipMetrics],
    voc_centroid: np.ndarray | None,
    med_voc_f0: float,
) -> int | None:
    """挑选同说话人最稳的常态原声参考句（时长适中、基频贴近常态、声纹贴近质心）。"""
    best_idx: int | None = None
    best_score = -1e9
    for idx in indices:
        vm = voc_metrics.get(idx)
        if vm is None or vm.voiced_ms < 2200:
            continue
        # 优先 2.8s ~ 6.0s 且基频贴近中位常态的清晰片段
        dur_bonus = 0.15 if 2800 <= vm.voiced_ms <= 6000 else (0.05 if vm.voiced_ms > 6000 else 0.0)
        sim_voc = _cosine(vm.emb, voc_centroid) if (vm.emb is not None and voc_centroid is not None) else 0.75
        f0_pen = 0.0
        if vm.f0 > 0 and med_voc_f0 > 0:
            ratio = max(vm.f0 / med_voc_f0, med_voc_f0 / vm.f0)
            f0_pen = 0.6 * max(0.0, ratio - 1.08)
        score = sim_voc + dur_bonus - f0_pen
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _score_candidate(
    metrics: ClipMetrics,
    own_voc: ClipMetrics | None,
    baseline: GroupBaseline,
) -> tuple[float, float, float, float, float]:
    """计算单条 TTS 候选的综合一致度得分及拆解指标。"""
    has_emb = metrics.emb is not None and baseline.tts_centroid is not None
    camp_tts = _cosine(metrics.emb, baseline.tts_centroid) if has_emb else 0.0
    camp_own = (
        _cosine(metrics.emb, own_voc.emb)
        if (metrics.emb is not None and own_voc is not None and own_voc.emb is not None)
        else 0.0
    )
    mfcc_cos = _cosine(metrics.mfcc, baseline.mfcc_centroid) if (metrics.mfcc is not None and baseline.mfcc_centroid is not None) else 1.0
    rms_ratio = metrics.rms / baseline.med_rms if baseline.med_rms > 1e-8 else 1.0

    if has_emb:
        score = camp_tts + 0.45 * camp_own
    else:
        # 降级纯声学模式：以 MFCC 相似度为核心
        score = mfcc_cos

    # 响度异常偏低扣分（抑制气声/音量腰斩坏样本）
    if rms_ratio < 0.65:
        score -= 0.50 * (0.65 - rms_ratio) / 0.65
    # 频谱包络显著偏离扣分
    if mfcc_cos < 0.94:
        score -= 0.80 * (0.94 - mfcc_cos)
    # 非原声驱动的极端音高跳变扣分（区分原博主激动喊叫 vs 模型自己飙假声）
    ref_f0 = own_voc.f0 if own_voc is not None else 0.0
    if metrics.f0 > 0 and ref_f0 > 0:
        ratio = max(metrics.f0 / ref_f0, ref_f0 / metrics.f0)
        if ratio > 1.38:
            score -= 0.25 * min(1.0, ratio - 1.38)
    return score, camp_tts, camp_own, mfcc_cos, rms_ratio


def _meets_early_stop(
    metrics: ClipMetrics,
    own_voc: ClipMetrics | None,
    baseline: GroupBaseline,
) -> bool:
    """判定某次重抽是否已经达到高一致度标准，可提前结束补抽以节省时间。"""
    _, camp_tts, camp_own, mfcc_cos, rms_ratio = _score_candidate(metrics, own_voc, baseline)
    if rms_ratio < 0.62 or mfcc_cos < 0.92:
        return False
    if metrics.emb is not None and baseline.tts_centroid is not None:
        if camp_tts < max(0.75, baseline.med_camp_tts - 0.09):
            return False
        if own_voc is not None and own_voc.emb is not None and baseline.med_camp_own > 0:
            if camp_own < max(0.45, baseline.med_camp_own - 0.15):
                return False
        return True
    # 纯声学模式早停条件
    ref_f0 = own_voc.f0 if own_voc is not None else 0.0
    if metrics.f0 > 0 and ref_f0 > 0 and metrics.f0 / ref_f0 > 1.35:
        return False
    return mfcc_cos >= 0.95 and rms_ratio >= 0.70


def build_group_baselines(
    items: list[dict[str, Any]],
    tts_metrics: dict[int, ClipMetrics],
    voc_metrics: dict[int, ClipMetrics],
    session: Path | None,
) -> tuple[dict[str, GroupBaseline], dict[int, str]]:
    """按说话人分组计算全片稳健音色质心、声学中位数和常态锚点句。"""
    groups, confirmed_map = _resolve_speaker_groups(items, session)
    baselines: dict[str, GroupBaseline] = {}
    index_to_group: dict[int, str] = {}

    for key, indices in groups.items():
        valid = [i for i in indices if i in tts_metrics]
        if len(valid) < DEFAULT_MIN_GROUP_SIZE:
            continue
        tts_embs = [tts_metrics[i].emb for i in valid if tts_metrics[i].emb is not None]
        voc_embs = [voc_metrics[i].emb for i in valid if i in voc_metrics and voc_metrics[i].emb is not None]
        mfcc_vecs = [tts_metrics[i].mfcc for i in valid if tts_metrics[i].mfcc is not None]

        tts_cent = _robust_centroid(tts_embs)
        voc_cent = _robust_centroid(voc_embs)
        mfcc_cent = _robust_centroid(mfcc_vecs)

        camp_tts_vals = [_cosine(tts_metrics[i].emb, tts_cent) for i in valid if tts_metrics[i].emb is not None and tts_cent is not None]
        camp_own_vals = [
            _cosine(tts_metrics[i].emb, voc_metrics[i].emb)
            for i in valid
            if tts_metrics[i].emb is not None and i in voc_metrics and voc_metrics[i].emb is not None
        ]
        rms_vals = [tts_metrics[i].rms for i in valid if tts_metrics[i].rms > 0]
        f0_vals = [tts_metrics[i].f0 for i in valid if tts_metrics[i].f0 > 0]
        voc_f0_vals = [voc_metrics[i].f0 for i in valid if i in voc_metrics and voc_metrics[i].f0 > 0]

        med_voc_f0 = float(np.median(voc_f0_vals)) if voc_f0_vals else 0.0
        anchor_idx = _select_anchor_index(valid, voc_metrics, voc_cent, med_voc_f0)

        baselines[key] = GroupBaseline(
            speaker_key=key,
            confirmed_speaker=confirmed_map.get(key, False),
            tts_centroid=tts_cent,
            voc_centroid=voc_cent,
            mfcc_centroid=mfcc_cent,
            med_camp_tts=float(np.median(camp_tts_vals)) if camp_tts_vals else 0.0,
            med_camp_own=float(np.median(camp_own_vals)) if camp_own_vals else 0.0,
            med_rms=float(np.median(rms_vals)) if rms_vals else 0.0,
            med_f0=float(np.median(f0_vals)) if f0_vals else 0.0,
            med_voc_f0=med_voc_f0,
            anchor_index=anchor_idx,
        )
        for i in valid:
            index_to_group[i] = key

    return baselines, index_to_group


def detect_timbre_outliers(
    items: list[dict[str, Any]],
    tts_metrics: dict[int, ClipMetrics],
    voc_metrics: dict[int, ClipMetrics],
    baselines: dict[str, GroupBaseline],
    index_to_group: dict[int, str],
    *,
    max_ratio: float = DEFAULT_MAX_OUTLIER_RATIO,
) -> list[OutlierCandidate]:
    """检出明显音色漂移、跨语种失真或响度塌陷的异常句（跳过边缘句），按严重程度排序。"""
    candidates: list[OutlierCandidate] = []
    for idx, group_key in index_to_group.items():
        tm = tts_metrics.get(idx)
        if tm is None:
            continue
        # 极短句（有效语音不足 0.45s）声纹提取天然抖动大，不轻易判漂移
        if tm.voiced_ms < 450:
            continue
        baseline = baselines[group_key]
        vm = voc_metrics.get(idx)

        # 未开启音频分人时，若本句原声本身远离全片原声质心，说明很可能是另一说话人，不做跨人纠偏
        own_matches_group = True
        if not baseline.confirmed_speaker and vm is not None and vm.emb is not None and baseline.voc_centroid is not None:
            if _cosine(vm.emb, baseline.voc_centroid) < 0.55:
                own_matches_group = False

        score, camp_tts, camp_own, mfcc_cos, rms_ratio = _score_candidate(tm, vm, baseline)
        ref_f0 = vm.f0 if vm is not None else 0.0
        has_emb = tm.emb is not None and baseline.tts_centroid is not None

        reasons: list[str] = []
        severity = 0.0

        if has_emb:
            # 1) 主声纹明显掉队（收紧为 max(0.64, median - 0.20)，过滤贴近阈值的边缘句）
            tts_floor = max(0.64, baseline.med_camp_tts - 0.20)
            if own_matches_group and camp_tts < tts_floor:
                reasons.append(f"声纹偏离({camp_tts:.2f}<{tts_floor:.2f})")
                severity += (tts_floor - camp_tts) * 3.0

            # 2) 跨语种失真 + 相对质心偏低 + 存在声学异常佐证（精准抓 #36，跳过无听感异常的边缘短句）
            if vm is not None and vm.emb is not None and baseline.med_camp_own > 0:
                own_floor = max(0.35, baseline.med_camp_own - 0.23)
                has_acoustic_corroboration = (
                    mfcc_cos < 0.93
                    or rms_ratio < 0.70
                    or (baseline.med_f0 > 0 and tm.f0 > baseline.med_f0 * 1.40)
                )
                if (
                    camp_own < own_floor
                    and has_acoustic_corroboration
                    and (not own_matches_group or camp_tts < baseline.med_camp_tts - 0.12)
                ):
                    reasons.append(f"跨语种声纹失真({camp_own:.2f}<{own_floor:.2f})")
                    severity += (own_floor - camp_own) * 2.5

            # 3) 响度异常塌陷（如 0.35x / 0.36x / 0.39x）
            if own_matches_group and rms_ratio < 0.48 and (camp_tts < baseline.med_camp_tts - 0.08 or mfcc_cos < 0.93):
                reasons.append(f"响度塌陷({rms_ratio:.2f}x)")
                severity += (0.48 - rms_ratio) * 2.5

            # 4) 频谱包络剧变（如 mfcc=0.80 / 0.85）
            if own_matches_group and mfcc_cos < 0.87 and camp_tts < baseline.med_camp_tts - 0.10:
                reasons.append(f"频谱突变(mfcc={mfcc_cos:.2f})")
                severity += (0.87 - mfcc_cos) * 3.0

            # 5) 非原声驱动的音高暴涨
            if (
                own_matches_group
                and tm.f0 > 0
                and ref_f0 > 0
                and baseline.med_f0 > 0
                and tm.f0 > baseline.med_f0 * 1.45
                and tm.f0 / ref_f0 > 1.45
                and camp_tts < baseline.med_camp_tts - 0.10
            ):
                reasons.append(f"异常飙音({tm.f0:.0f}Hz/{ref_f0:.0f}Hz)")
                severity += (tm.f0 / ref_f0 - 1.45) * 1.5
        else:
            # 降级纯声学检出规则（无 CAM++ 权重时）
            if own_matches_group and rms_ratio < 0.48 and mfcc_cos < 0.93:
                reasons.append(f"响度塌陷({rms_ratio:.2f}x)")
                severity += (0.48 - rms_ratio) * 2.5
            if own_matches_group and mfcc_cos < 0.85:
                reasons.append(f"频谱突变(mfcc={mfcc_cos:.2f})")
                severity += (0.85 - mfcc_cos) * 3.0
            if (
                own_matches_group
                and tm.f0 > 0
                and ref_f0 > 0
                and baseline.med_f0 > 0
                and tm.f0 > baseline.med_f0 * 1.50
                and tm.f0 / ref_f0 > 1.50
            ):
                reasons.append(f"异常飙音({tm.f0:.0f}Hz/{ref_f0:.0f}Hz)")
                severity += (tm.f0 / ref_f0 - 1.50) * 1.5

        if reasons:
            candidates.append(
                OutlierCandidate(
                    index=idx,
                    speaker_key=group_key,
                    reasons=reasons,
                    severity=severity,
                    initial_score=score,
                    camp_tts=camp_tts,
                    camp_own=camp_own,
                    mfcc_cos=mfcc_cos,
                    rms_ratio=rms_ratio,
                    f0=tm.f0,
                    ref_f0=ref_f0,
                )
            )

    candidates.sort(key=lambda c: c.severity, reverse=True)
    cap = max(DEFAULT_MIN_MAX_OUTLIERS, int(round(len(index_to_group) * max_ratio)))
    return candidates[:cap]


def _build_anchored_reference(
    anchor_path: Path,
    own_ref_path: Path,
    tmp_dir: Path,
    index: int,
) -> Path | None:
    """将同说话人常态声纹锚点拼在本句之前（本句放末尾保留情绪），生成级联兜底参考音频。"""
    if not anchor_path.is_file() or not own_ref_path.is_file():
        return None
    try:
        a_wav, a_sr = sf.read(anchor_path, dtype="float32", always_2d=True)
        o_wav, o_sr = sf.read(own_ref_path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if a_sr <= 0 or o_sr <= 0:
        return None

    anchor = trim_edge_silence(a_wav.mean(axis=1), a_sr)
    own = trim_edge_silence(o_wav.mean(axis=1), o_sr)
    if a_sr != o_sr:
        g = gcd(a_sr, o_sr)
        anchor = resample_poly(anchor, o_sr // g, a_sr // g).astype(np.float32)
    sr = o_sr

    max_anchor = int(sr * DEFAULT_ANCHOR_MAX_MS / 1000)
    if len(anchor) > max_anchor:
        # 从锚点前中段截取最稳的 3.5 秒，避开句尾气口
        anchor = anchor[:max_anchor]

    # 控制总参考长度在 9.5 秒内，确保本句始终完整保留在末尾
    max_total = int(sr * DEFAULT_ANCHORED_REF_MAX_MS / 1000)
    gap = np.zeros(int(sr * DEFAULT_JOIN_GAP_MS / 1000), dtype=np.float32)
    if len(anchor) + len(gap) + len(own) > max_total:
        keep_anchor = max(int(sr * 1.8), max_total - len(gap) - len(own))
        anchor = anchor[:keep_anchor]

    merged = np.concatenate([anchor, gap, own])
    out = tmp_dir / f"anchored_{index:04d}.wav"
    sf.write(out, merged, sr)
    return out


def guard_and_retry_tts(
    items: list[dict[str, Any]],
    vocals_dir: Path,
    output_dir: Path,
    session: Path | None,
    *,
    resolve_reference: Callable[[int], tuple[Path, bool]],
    synthesize_candidate: Callable[[int, Path, int, float], tuple[np.ndarray, int] | None],
    verifier: SpeakerVerifier | None = None,
    max_retries: int | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    report_path: Path | None = None,
) -> GuardSummary:
    """对已生成的逐句 TTS 切片执行全片音色一致性体检，并仅对明显异常句自动重抽择优。

    参数：
    - ``resolve_reference(index)``：返回第 index 句（1-based）的原参考路径与是否未扩窗；
    - ``synthesize_candidate(index, ref_path, attempt, cfg_delta)``：用指定参考与尝试序号
      合成候选波形，返回 ``(wav_1d, sample_rate)``（空文本或跳过返回 None）。
    """
    summary = GuardSummary(total_clips=len(items))
    if len(items) < DEFAULT_MIN_GROUP_SIZE:
        return summary

    retries = max_retries if max_retries is not None else _env_int("TTS_TIMBRE_GUARD_MAX_RETRIES", DEFAULT_MAX_RETRIES)
    retries = max(1, min(5, retries))

    own_verifier = verifier is None
    active_verifier = verifier if verifier is not None else SpeakerVerifier()
    try:
        t_scan = perf_counter()
        summary.verifier_mode = "campplus" if active_verifier.has_campplus else "acoustic_only"

        tts_paths = {idx: output_dir / f"{idx:04d}.wav" for idx in range(1, len(items) + 1)}
        tts_metrics = active_verifier.extract_files_batch(tts_paths)
        voc_paths = {idx: vocals_dir / f"{idx:04d}.wav" for idx in tts_metrics}
        voc_metrics = active_verifier.extract_files_batch(voc_paths)

        summary.checked_clips = len(tts_metrics)
        baselines, index_to_group = build_group_baselines(items, tts_metrics, voc_metrics, session)
        outliers = detect_timbre_outliers(items, tts_metrics, voc_metrics, baselines, index_to_group)
        summary.elapsed_scan_s = perf_counter() - t_scan
        summary.detected_count = len(outliers)

        if not outliers:
            if report_path is not None:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            return summary

        if progress_callback:
            progress_callback(96, f"音色质检发现 {len(outliers)} 句漂移，正在自动重抽择优...")

        t_retry = perf_counter()
        with tempfile.TemporaryDirectory(prefix="youdub_timbre_guard_") as tmp_name:
            tmp_dir = Path(tmp_name)
            for pos, cand in enumerate(outliers, start=1):
                idx = cand.index
                baseline = baselines[cand.speaker_key]
                own_voc = voc_metrics.get(idx)
                base_ref, _ = resolve_reference(idx)
                own_voc_path = vocals_dir / f"{idx:04d}.wav"

                # 预备同说话人常态锚点拼接参考（仅用于第 2 级兜底，且保证不跨人）
                anchored_ref: Path | None = None
                if baseline.anchor_index is not None and baseline.anchor_index != idx:
                    anchor_vm = voc_metrics.get(baseline.anchor_index)
                    same_person = baseline.confirmed_speaker or (
                        own_voc is not None
                        and anchor_vm is not None
                        and own_voc.emb is not None
                        and anchor_vm.emb is not None
                        and _cosine(own_voc.emb, anchor_vm.emb) >= 0.58
                    )
                    if same_person:
                        anchor_src = vocals_dir / f"{baseline.anchor_index:04d}.wav"
                        own_src = own_voc_path if own_voc_path.is_file() else base_ref
                        anchored_ref = _build_anchored_reference(anchor_src, own_src, tmp_dir, idx)

                best_score = cand.initial_score
                best_wav: tuple[np.ndarray, int] | None = None
                best_stats = (cand.camp_tts, cand.camp_own, cand.rms_ratio)
                best_used_anchor = False
                attempts_done = 0

                # 两级渐进策略：第 1 次用本句原参考换种子（保原情绪），未达标再用锚点拼接兜底
                retry_plans: list[tuple[Path, float, bool]] = [(base_ref, 0.0, False)]
                if retries >= 2:
                    if anchored_ref is not None:
                        retry_plans.append((anchored_ref, 0.25, True))
                    else:
                        retry_plans.append((base_ref, 0.25, False))
                for extra in range(3, retries + 1):
                    use_ref = anchored_ref if anchored_ref is not None else base_ref
                    retry_plans.append((use_ref, 0.15 * (extra - 2), anchored_ref is not None))

                for attempt_no, (ref_to_use, cfg_delta, used_anchor) in enumerate(retry_plans, start=1):
                    attempts_done = attempt_no
                    generated = synthesize_candidate(idx, ref_to_use, attempt_no, cfg_delta)
                    if generated is None:
                        continue
                    wav_arr, sr_out = generated
                    cm = active_verifier.extract_wave(wav_arr, sr_out)
                    if cm is None:
                        continue
                    score, c_tts, c_own, _, c_rms = _score_candidate(cm, own_voc, baseline)
                    if score > best_score + 0.02:
                        best_score = score
                        best_wav = (wav_arr, sr_out)
                        best_stats = (c_tts, c_own, c_rms)
                        best_used_anchor = used_anchor
                    if _meets_early_stop(cm, own_voc, baseline):
                        break

                improved = best_wav is not None
                if best_wav is not None:
                    out_file = output_dir / f"{idx:04d}.wav"
                    sf.write(out_file, best_wav[0], best_wav[1])
                    summary.repaired_count += 1

                summary.records.append(
                    RetryRecord(
                        index=idx,
                        reasons=cand.reasons,
                        attempts=attempts_done,
                        used_anchor=best_used_anchor,
                        improved=improved,
                        before_score=cand.initial_score,
                        after_score=best_score,
                        before_camp_tts=cand.camp_tts,
                        after_camp_tts=best_stats[0],
                        before_camp_own=cand.camp_own,
                        after_camp_own=best_stats[1],
                        before_rms_ratio=cand.rms_ratio,
                        after_rms_ratio=best_stats[2],
                    )
                )
                if progress_callback:
                    pct = 96 + min(3, round(3 * pos / len(outliers)))
                    progress_callback(pct, f"音色质检重抽 {pos}/{len(outliers)}（已修复 {summary.repaired_count} 句）")

        summary.elapsed_retry_s = perf_counter() - t_retry
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    finally:
        if own_verifier:
            active_verifier.close()
