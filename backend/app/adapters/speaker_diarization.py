"""使用本地 CAM++ 从原人声生成供 ASR 分句和配音共享的说话人时间线。"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ..config import DATA_DIR, MODEL_CACHE_DIR
from .youtube_assets import _save

logger = logging.getLogger(__name__)
_RATE = 16_000
_VERSION = 2
_VAD_MODEL = "speech_fsmn_vad_zh-cn-16k-common-pytorch"
_MAX_UNCONFIRMED_BRIDGE_MS = 2250
_MIN_BRIDGE_SIMILARITY = 0.60
_BRIDGE_SIMILARITY_MARGIN = 0.08


@dataclass(frozen=True)
class SpeakerTurn:
    start: int
    end: int
    speaker: str | None
    candidate: str | None = None


@dataclass(frozen=True)
class SpeakerTimeline:
    turns: tuple[SpeakerTurn, ...]
    voices: dict[str, str]

    @property
    def changes(self) -> list[int]:
        confirmed = [turn for turn in self.turns if turn.speaker is not None]
        return [right.start for left, right in zip(confirmed, confirmed[1:]) if left.speaker != right.speaker]

    def has_unconfirmed(self, start: int, end: int) -> bool:
        return any(turn.speaker is None and turn.start < end and start < turn.end for turn in self.turns)

    def reference_bounds(self, speaker: str, start: int, end: int) -> tuple[int, int] | None:
        """在当前句内取与指定说话人重合最多的一段，避免前后留白碰到另一人。"""
        bounds = []
        for turn in self.turns:
            if turn.start >= end:
                break
            if turn.end <= start or speaker not in (turn.speaker, turn.candidate):
                continue
            left, right = max(start, turn.start), min(end, turn.end)
            if bounds and bounds[-1][1] == left:
                bounds[-1] = (bounds[-1][0], right)
            else:
                bounds.append((left, right))
        return max(bounds, key=lambda span: span[1] - span[0], default=None)

    def speaker_at(self, start: int, end: int, *, include_candidates: bool = False) -> str | None:
        overlaps: dict[str | None, int] = defaultdict(int)
        for turn in self.turns:
            if turn.start >= end:
                break
            overlap = min(end, turn.end) - max(start, turn.start)
            if overlap > 0:
                speaker = turn.speaker or (turn.candidate if include_candidates else None)
                overlaps[speaker] += overlap
        if not overlaps:
            return None
        speaker = max(overlaps, key=overlaps.get)
        duration = overlaps[speaker]
        if duration < min(160, (end - start) * 0.6) or duration * 3 < sum(overlaps.values()) * 2:
            return None
        return speaker


def _runtime() -> Path:
    return Path(os.getenv("SPEAKER_DIARIZATION_DIR") or DATA_DIR / "3d-speaker").expanduser()


def _cache_file(session: Path) -> Path:
    return session / "metadata" / "speaker_diarization.json"


def _from_payload(data: dict) -> SpeakerTimeline:
    return SpeakerTimeline(tuple(SpeakerTurn(**row) for row in data["turns"]), data["voices"])


def _read_cached(session: Path, *, allow_legacy: bool = False) -> dict | None:
    try:
        data = json.loads(_cache_file(session).read_text(encoding="utf-8"))
        if data["version"] == _VERSION or (allow_legacy and data["version"] == 1):
            return data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def read_speaker_timeline(session: Path) -> SpeakerTimeline | None:
    # 老任务单独重跑配音阶段时继续读取与现有译文配套的时间线。
    data = _read_cached(session, allow_legacy=True)
    return _from_payload(data) if data else None


def _file_signature(path: Path) -> tuple[str, int, int] | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def get_speaker_timeline(vocals: Path, session: Path) -> SpeakerTimeline:
    runtime = _runtime()
    weight = runtime / "campplus_cn_en_common.pt"
    classifier = runtime / "voice-classifier" / "gender_classifier.onnx"
    vad = Path(os.getenv("SPEAKER_VAD_DIR") or MODEL_CACHE_DIR / "models" / "iic" / _VAD_MODEL)
    if not weight.is_file() or not (vad / "model.pt").is_file():
        raise FileNotFoundError(f"音频分人需要本地 CAM++ 权重和 FSMN-VAD：{weight}；{vad}")
    files = (vocals, weight, vad / "model.pt", classifier, classifier.with_name("config.json"))
    signature = hashlib.sha256(json.dumps([_file_signature(path) for path in files]).encode()).hexdigest()
    cached = _read_cached(session)
    if cached and cached.get("signature") == signature:
        return _from_payload(cached)

    samples, rate = sf.read(vocals, dtype="float32", always_2d=True)
    audio = samples.mean(axis=1)
    if rate != _RATE:
        common = gcd(rate, _RATE)
        audio = resample_poly(audio, _RATE // common, rate // common)
    turns = _infer_turns(audio, weight, vad)
    voices = _voice_types(audio, turns, classifier)
    data = {"version": _VERSION, "signature": signature, "turns": [asdict(turn) for turn in turns], "voices": voices}
    _save(_cache_file(session), json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
    return _from_payload(data)


def _infer_turns(audio: np.ndarray, weights: Path, vad: Path) -> list[SpeakerTurn]:
    import torch
    from funasr import AutoModel
    from funasr.models.campplus.cluster_backend import ClusterBackend, SpectralCluster
    from funasr.models.campplus.model import CAMPPlus
    from torchaudio.compliance.kaldi import fbank
    from threadpoolctl import threadpool_limits

    device = "cuda" if os.getenv("DEVICE") != "cpu" and torch.cuda.is_available() else "cpu"
    model = AutoModel(model=str(vad), device="cpu", disable_update=True)
    speech = model.generate(input=audio, disable_pbar=True, cache={})[0].get("value") or []
    chunks = []
    for start, end in speech:
        end = min(end, len(audio) // 16)
        if end - start < 200:
            continue
        for left in range(start, end, 750):
            right = min(left + 1500, end)
            chunks.append((max(start, right - 1500), right))
            if right == end:
                break
    if not chunks:
        return []
    embedder = CAMPPlus(feat_dim=80, embedding_size=192)
    embedder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    embedder = embedder.to(device).eval()
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(chunks), 48):
            batch = []
            for left, right in chunks[offset:offset + 48]:
                clip = audio[left * 16:right * 16]
                pcm = torch.from_numpy(np.resize(clip, 24000)).unsqueeze(0)
                features = fbank(pcm, num_mel_bins=80, dither=0)
                batch.append(features - features.mean(dim=0))
            vectors.append(embedder(torch.stack(batch).to(device)).cpu().numpy())
    vectors = np.concatenate(vectors)
    with threadpool_limits(limits=4):
        if len(chunks) >= 20:
            labels = ClusterBackend()(vectors)
        elif len(chunks) >= 9:
            labels = SpectralCluster(max_num_spks=min(4, len(chunks) - 2))(vectors)
        else:
            labels = np.zeros(len(chunks), dtype=int)
    return _turns_from_clusters(chunks, labels, vectors)


def _turns_from_clusters(chunks, labels: np.ndarray, vectors: np.ndarray) -> list[SpeakerTurn]:
    # 不用默认的一秒平滑，否则会把短接话并回邻近说话人。
    merged = []
    for index, ((start, end), label) in enumerate(zip(chunks, labels)):
        # HDBSCAN 的负标签表示离群窗口，保留时间范围供分句判断。
        label = max(-1, int(label))
        if merged and merged[-1][2] == label and merged[-1][1] >= start:
            merged[-1][1] = end
            merged[-1][4] = index + 1
        else:
            merged.append([start, end, label, index, index + 1])
    for left, right in zip(merged, merged[1:]):
        if left[1] > right[0]:
            left[1] = right[0] = (left[1] + right[0]) / 2
    speaker_ids = dict.fromkeys(row[2] for row in merged if row[2] >= 0)
    names = {label: f"spk-{i:02d}" for i, label in enumerate(speaker_ids, 1)}
    candidates = _unconfirmed_candidates(merged, labels, vectors, names)
    return [
        SpeakerTurn(round(start), round(end), names.get(label), candidates.get(index))
        for index, (start, end, label, _, _) in enumerate(merged) if end > start
    ]


def _unconfirmed_candidates(merged, labels: np.ndarray, vectors: np.ndarray, names) -> dict[int, str]:
    if not names or np.all(labels >= 0):
        return {}
    known = list(names)
    centers = np.stack([vectors[labels == label].mean(axis=0) for label in known])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    unit_vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    scores = unit_vectors @ centers.T
    candidates = {}
    for index, (previous, current, following) in enumerate(zip(merged, merged[1:], merged[2:]), 1):
        start, end, label, first, stop = current
        neighbor = previous[2]
        if (label >= 0 or neighbor < 0 or neighbor != following[2]
                or start != previous[1] or end != following[0] or end - start > _MAX_UNCONFIRMED_BRIDGE_MS):
            continue
        column = known.index(neighbor)
        similarity = scores[first:stop, column]
        if not np.all(similarity >= _MIN_BRIDGE_SIMILARITY):
            continue
        # 多人时要求明显更接近两侧同一人，避免把小声插话借给相邻人。
        other = scores[first:stop, np.arange(len(known)) != column]
        if other.size and not np.all(similarity - other.max(axis=1) >= _BRIDGE_SIMILARITY_MARGIN):
            continue
        candidates[index] = names[neighbor]
    return candidates


def _voice_types(audio: np.ndarray, turns: list[SpeakerTurn], classifier: Path) -> dict[str, str]:
    if not classifier.is_file() or not turns:
        return {}
    import onnxruntime as ort
    import torch
    from torchaudio.compliance.kaldi import fbank

    config = json.loads(classifier.with_name("config.json").read_text(encoding="utf-8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(str(classifier), options, providers=["CPUExecutionProvider"])
    by_speaker = defaultdict(list)
    for turn in turns:
        if turn.speaker is not None and turn.end - turn.start >= 850:
            by_speaker[turn.speaker].append(turn)

    result = {}
    for speaker, samples in by_speaker.items():
        logits = []
        for turn in sorted(samples, key=lambda item: item.end - item.start, reverse=True)[:4]:
            center = (turn.start + turn.end) // 2
            start, end = max(turn.start, center - 1750), min(turn.end, center + 1750)
            pcm = torch.from_numpy(audio[start * 16:end * 16]).unsqueeze(0) * 32768
            if pcm.numel() < 400 or pcm.abs().max() < 100:
                continue
            features = fbank(pcm, num_mel_bins=80, window_type="hamming", dither=0)
            features -= features.mean(dim=0)
            logits.append(float(model.run(None, {"feats": features.unsqueeze(0).numpy()})[0].item()))
        if logits and abs(np.tanh(np.mean(logits) / (2 * config["temperature"]))) >= 0.8:
            result[speaker] = "female" if np.mean(logits) > 0 else "male"
    return result
