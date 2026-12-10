"""TTS 短句参考音频扩窗与同人边界保护模块。

逐句零样本克隆时，极短参考片段（有效人声不足约 3 秒）容易造成声纹提取抖动、
音色与前后句跳变。本模块在不破坏逐句情绪和天生分人能力的前提下：
1. 裁剪参考片段首尾冗余静音；
2. 仅当当前句有效人声偏短时，将紧邻的同一说话人片段拼到当前句之前（当前句始终
   位于末尾，以保留本句情绪与韵律）；
3. 结合 speaker 标签、YouTube 字幕换人标记（>>）、句间停顿与声学特征（MFCC/F0）
   四重门控，避免多人对话场景跨人拼接。
"""

from __future__ import annotations

from bisect import bisect_right
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import soundfile as sf

# 短句扩窗默认阈值（均可通过环境变量微调）
DEFAULT_MIN_VOICED_MS = 3200
DEFAULT_TARGET_REF_MS = 5500
DEFAULT_MAX_NEIGHBOR_GAP_MS = 1500
DEFAULT_TRIM_PAD_MS = 80
DEFAULT_JOIN_GAP_MS = 120
DEFAULT_MIN_TRIM_SAVING_MS = 150
DEFAULT_VOICED_RMS_THRESHOLD = 0.01
DEFAULT_TRIM_RMS_THRESHOLD = 0.008
DEFAULT_TURN_TOLERANCE_MS = 400

# 声学同人校验阈值（基于 16kHz 有声帧 MFCC 1..13 与中位基频 F0 校准）
DEFAULT_MIN_MFCC_COSINE = 0.85
DEFAULT_MAX_F0_RATIO = 1.55


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _speaker_label(item: dict[str, Any]) -> str | None:
    """提取译文条目中的说话人标签。"""
    speaker = item.get("speaker")
    additions = item.get("additions")
    if isinstance(additions, dict):
        speaker = additions.get("speaker", speaker)
    if speaker is None:
        return None
    text = str(speaker).strip()
    return text or None


def _has_turn_between(turn_starts: list[int], left_ms: int, right_ms: int) -> bool:
    """判断 YouTube 字幕换人标记（>>）是否落在相邻两句边界附近。"""
    if not turn_starts:
        return False
    lo = min(left_ms, right_ms) - DEFAULT_TURN_TOLERANCE_MS
    hi = max(left_ms, right_ms) + DEFAULT_TURN_TOLERANCE_MS
    pos = bisect_right(turn_starts, lo - 1)
    return pos < len(turn_starts) and turn_starts[pos] <= hi


def _load_turn_starts(session: Path | None) -> list[int]:
    """读取会话中 YouTube 原字幕的换人时间戳列表（无字幕时返回空列表）。"""
    if session is None:
        return []
    try:
        from .youtube_assets import read_session_cues

        return sorted(cue.start for cue in read_session_cues(session) if cue.text.startswith(">>"))
    except Exception:
        return []


def trim_edge_silence(
    wav: np.ndarray,
    sr: int,
    *,
    pad_ms: int = DEFAULT_TRIM_PAD_MS,
    threshold: float = DEFAULT_TRIM_RMS_THRESHOLD,
) -> np.ndarray:
    """裁掉音频首尾静音并保留少量呼吸余量，避免模型吃进过长空白底噪。"""
    if wav.size == 0 or sr <= 0:
        return wav
    step = max(1, int(sr * 0.02))
    count = len(wav) // step
    if count == 0:
        return wav
    frames = wav[: count * step].reshape(count, step)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    voiced = np.where(rms > threshold)[0]
    if len(voiced) == 0:
        return wav
    pad = int(sr * pad_ms / 1000)
    lo = max(0, int(voiced[0] * step) - pad)
    hi = min(len(wav), int((voiced[-1] + 1) * step) + pad)
    return wav[lo:hi]


def measure_voiced_ms(
    wav: np.ndarray,
    sr: int,
    *,
    threshold: float = DEFAULT_VOICED_RMS_THRESHOLD,
) -> int:
    """统计有效人声帧累计时长（毫秒），用于判断参考片段声纹信息是否充足。"""
    if wav.size == 0 or sr <= 0:
        return 0
    step = max(1, int(sr * 0.02))
    count = len(wav) // step
    if count == 0:
        return 0
    frames = wav[: count * step].reshape(count, step)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return int(np.sum(rms > threshold) * 20)


def _extract_acoustic_signature(wav: np.ndarray, sr: int) -> tuple[np.ndarray, float] | None:
    """提取有声段的轻量声学签名（MFCC 1..13 单位均值向量 + 中位基频 F0）。"""
    if wav.size == 0 or sr <= 0:
        return None
    try:
        import librosa
    except ImportError:
        return None

    mono = wav.astype(np.float32, copy=False)
    target_sr = 16000
    if sr != target_sr:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    step = max(1, int(sr * 0.02))
    count = len(mono) // step
    if count < 6:
        return None
    frames = mono[: count * step].reshape(count, step)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    voiced_idx = np.where(rms > DEFAULT_VOICED_RMS_THRESHOLD)[0]
    if len(voiced_idx) < 6:
        return None
    voiced_wav = frames[voiced_idx].reshape(-1)
    if len(voiced_wav) < 512:
        return None

    mfcc = librosa.feature.mfcc(y=voiced_wav, sr=sr, n_mfcc=14, n_fft=512, hop_length=160)[1:]
    vec = np.mean(mfcc, axis=1).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return None
    vec = vec / norm

    f0_med = 0.0
    try:
        frame_len = min(1024, len(voiced_wav))
        if frame_len >= 512:
            f0 = librosa.yin(voiced_wav, fmin=65, fmax=380, sr=sr, frame_length=frame_len)
            valid_f0 = f0[(f0 > 70) & (f0 < 350)]
            if len(valid_f0) >= 3:
                f0_med = float(np.median(valid_f0))
    except Exception:
        f0_med = 0.0

    return vec, f0_med


def is_acoustically_compatible(
    sig_a: tuple[np.ndarray, float] | None,
    sig_b: tuple[np.ndarray, float] | None,
    *,
    min_mfcc_cosine: float = DEFAULT_MIN_MFCC_COSINE,
    max_f0_ratio: float = DEFAULT_MAX_F0_RATIO,
) -> bool:
    """判断两段原片人声在声学上是否大概率来自同一说话人。"""
    if sig_a is None or sig_b is None:
        return True
    vec_a, f0_a = sig_a
    vec_b, f0_b = sig_b
    cosine = float(np.dot(vec_a, vec_b))
    if cosine < min_mfcc_cosine:
        return False
    if f0_a > 0 and f0_b > 0:
        ratio = max(f0_a, f0_b) / min(f0_a, f0_b)
        if ratio > max_f0_ratio:
            return False
    return True


def _can_borrow_neighbor_metadata(
    items: list[dict[str, Any]],
    cur_idx: int,
    nb_idx: int,
    turn_starts: list[int],
    max_gap_ms: int,
) -> bool:
    """基于元数据（说话人标签、句间停顿、字幕换人标记）判断是否可借用邻句。"""
    cur = items[cur_idx - 1]
    nb = items[nb_idx - 1]

    # 必须有明确一致的说话人标签才允许借用邻句。
    spk_cur = _speaker_label(cur)
    spk_nb = _speaker_label(nb)
    if spk_cur is None or spk_cur != spk_nb or spk_cur.startswith("unknown-"):
        return False

    # 句间停顿过大时视为新段落/可能换人，不跨长静音拼句
    left, right = (nb, cur) if nb_idx < cur_idx else (cur, nb)
    left_end = left.get("end_time")
    right_start = right.get("start_time")
    if left_end is not None and right_start is not None:
        gap = int(right_start) - int(left_end)
        if gap > max_gap_ms:
            return False
        if _has_turn_between(turn_starts, int(left_end), int(right_start)):
            return False
    return True


class ReferenceWindowResolver:
    """管理单次 TTS 任务的短句参考音频扩窗与临时切片生命周期。"""

    def __init__(
        self,
        items: list[dict[str, Any]],
        vocals_dir: Path,
        session: Path | None,
        *,
        enabled: bool = True,
        min_reference_ms: int = 1200,
        min_voiced_ms: int | None = None,
        target_ref_ms: int | None = None,
        max_neighbor_gap_ms: int | None = None,
    ) -> None:
        self._items = items
        self._vocals_dir = vocals_dir
        self._enabled = bool(enabled)
        self._min_reference_ms = min_reference_ms
        self._has_explicit_one = False
        if self._enabled and session and any(_speaker_label(item) == "1" for item in items):
            # 翻译会给缺失的 speaker 填 1，只有 ASR 真的提供了标签时才信任这一组。
            try:
                asr = json.loads((session / "metadata" / "asr_fixed.json").read_text(encoding="utf-8"))
                self._has_explicit_one = any(
                    _speaker_label(row) == "1" for row in asr["result"]["utterances"]
                )
            except (OSError, ValueError, KeyError, TypeError):
                pass
        self._min_voiced_ms = (
            min_voiced_ms if min_voiced_ms is not None
            else _env_int("TTS_REF_MIN_VOICED_MS", DEFAULT_MIN_VOICED_MS)
        )
        self._target_ref_ms = (
            target_ref_ms if target_ref_ms is not None
            else _env_int("TTS_REF_TARGET_MS", DEFAULT_TARGET_REF_MS)
        )
        self._max_neighbor_gap_ms = (
            max_neighbor_gap_ms if max_neighbor_gap_ms is not None
            else _env_int("TTS_REF_WINDOW_MAX_GAP_MS", DEFAULT_MAX_NEIGHBOR_GAP_MS)
        )
        self._turn_starts = _load_turn_starts(session) if self._enabled else []
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        # 缓存已读取并去静音的波形与声学签名，避免相邻短句重复解码
        self._clip_cache: dict[int, tuple[np.ndarray, int, int, int] | None] = {}
        self._sig_cache: dict[int, tuple[np.ndarray, float] | None] = {}

    def __enter__(self) -> "ReferenceWindowResolver":
        if self._enabled:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="youdub_tts_ref_")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def _load_clip(self, index: int) -> tuple[np.ndarray, int, int, int] | None:
        """读取指定句的参考音频并返回 (去静音单声道波形, 采样率, 有效人声ms, 原始总时长ms)。"""
        if index in self._clip_cache:
            return self._clip_cache[index]
        path = self._vocals_dir / f"{index:04d}.wav"
        if not path.is_file():
            self._clip_cache[index] = None
            return None
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
        except (OSError, RuntimeError, ValueError):
            self._clip_cache[index] = None
            return None
        if sr <= 0 or data.size == 0:
            self._clip_cache[index] = None
            return None
        mono = data.mean(axis=1)
        orig_ms = round(len(mono) * 1000 / sr)
        trimmed = trim_edge_silence(mono, sr)
        voiced_ms = measure_voiced_ms(trimmed, sr)
        entry = (trimmed, sr, voiced_ms, orig_ms)
        self._clip_cache[index] = entry
        return entry

    def _get_signature(self, index: int) -> tuple[np.ndarray, float] | None:
        if index in self._sig_cache:
            return self._sig_cache[index]
        clip = self._load_clip(index)
        if clip is None:
            self._sig_cache[index] = None
            return None
        wav, sr, _, _ = clip
        sig = _extract_acoustic_signature(wav, sr)
        self._sig_cache[index] = sig
        return sig

    def _raw_duration_ms(self, path: Path) -> int:
        if not path.is_file():
            return 0
        try:
            info = sf.info(path)
            return round(info.duration * 1000)
        except (OSError, RuntimeError, ValueError):
            return 0

    def _write_temp(self, filename: str, wav: np.ndarray, sr: int) -> Path:
        if self._tmp_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="youdub_tts_ref_")
        out = Path(self._tmp_dir.name) / filename
        sf.write(out, wav, sr)
        return out

    def resolve(self, index: int) -> tuple[Path, bool]:
        """解析第 index 句（1-based）应使用的参考音频路径。

        返回 ``(reference_path, is_unmodified_own_ref)``：
        - ``reference_path``：可直接传给 TTS 模型的参考音频路径；
        - ``is_unmodified_own_ref``：是否仍为未扩窗的本句原音频（用于需要音文严格对齐的模式判断）。
        """
        own_path = self._vocals_dir / f"{index:04d}.wav"
        own_raw_ms = self._raw_duration_ms(own_path)

        if not self._enabled:
            if own_raw_ms > 0:
                return own_path, True
            raise ValueError(f"第 {index} 句的本句参考音频缺失或无效：{own_path}")

        cur_clip = self._load_clip(index)
        if cur_clip is None:
            return self._same_speaker_reference(index, own_path, own_raw_ms)

        cur_wav, sr, cur_voiced_ms, orig_ms = cur_clip
        trimmed_ms = round(len(cur_wav) * 1000 / sr)

        # 有效人声已充足：不做扩窗，保留原句情绪；仅当首尾静音冗余明显时写出裁剪版
        if cur_voiced_ms >= self._min_voiced_ms and trimmed_ms >= self._min_reference_ms:
            if orig_ms - trimmed_ms >= DEFAULT_MIN_TRIM_SAVING_MS:
                return self._write_temp(f"trim_{index:04d}.wav", cur_wav, sr), True
            return own_path, True

        # 有效人声偏短：向紧邻的同一说话人句借用片段拼在本句之前（本句放末尾以保留当前情绪）
        parts: list[np.ndarray] = [cur_wav]
        total_ms = trimmed_ms
        cur_sig = self._get_signature(index)
        expanded = False
        join_gap = np.zeros(int(sr * DEFAULT_JOIN_GAP_MS / 1000), dtype=np.float32)

        neighbors = (index - 1, index + 1) if self._confirmed_speaker(index) else ()
        for nb_idx in neighbors:
            if total_ms >= self._target_ref_ms:
                break
            if not (1 <= nb_idx <= len(self._items)):
                continue
            if not _can_borrow_neighbor_metadata(
                self._items, index, nb_idx, self._turn_starts, self._max_neighbor_gap_ms,
            ):
                continue
            nb_clip = self._load_clip(nb_idx)
            if nb_clip is None:
                continue
            nb_wav, nb_sr, nb_voiced_ms, _ = nb_clip
            if nb_sr != sr or nb_voiced_ms < 400:
                continue
            # 声学同人校验（仅当当前句自身有足够有声帧时启用）
            if cur_sig is not None and not is_acoustically_compatible(cur_sig, self._get_signature(nb_idx)):
                continue

            need_samples = int(max(0, self._target_ref_ms - total_ms) * sr / 1000)
            if need_samples <= 0:
                break
            if len(nb_wav) > need_samples:
                # 优先取紧靠当前句的一侧（前句取尾段，后句取首段），保持情绪与麦克风状态一致
                nb_slice = nb_wav[-need_samples:] if nb_idx < index else nb_wav[:need_samples]
            else:
                nb_slice = nb_wav
            parts.insert(0, join_gap)
            parts.insert(0, nb_slice)
            total_ms = round(sum(len(p) for p in parts) * 1000 / sr)
            expanded = True

        if expanded and total_ms >= self._min_reference_ms:
            merged = np.concatenate(parts)
            return self._write_temp(f"win_{index:04d}.wav", merged, sr), False

        if own_raw_ms >= self._min_reference_ms:
            if orig_ms - trimmed_ms >= DEFAULT_MIN_TRIM_SAVING_MS and trimmed_ms >= self._min_reference_ms:
                return self._write_temp(f"trim_{index:04d}.wav", cur_wav, sr), True
            return own_path, True

        return self._same_speaker_reference(index, own_path, own_raw_ms)

    def _confirmed_speaker(self, index: int) -> str | None:
        speaker = _speaker_label(self._items[index - 1])
        if not speaker or speaker.startswith("unknown-") or (speaker == "1" and not self._has_explicit_one):
            return None
        return speaker

    def _same_speaker_reference(self, index: int, own_path: Path, own_raw_ms: int) -> tuple[Path, bool]:
        """只从明确属于同一人的其他句寻找短句参考，找不到就保留本句。"""
        speaker = self._confirmed_speaker(index)
        if speaker:
            matches = [i for i, item in enumerate(self._items, 1)
                       if i != index and _speaker_label(item) == speaker]
            for candidate in sorted(matches, key=lambda i: abs(i - index)):
                path = self._vocals_dir / f"{candidate:04d}.wav"
                if self._raw_duration_ms(path) >= self._min_reference_ms:
                    return path, False
        if own_raw_ms > 0:
            return own_path, True
        raise ValueError(f"第 {index} 句缺少有效的本句或同人参考音频：{own_path}")
