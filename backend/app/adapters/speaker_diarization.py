"""使用本地 CAM++ 或 NVIDIA Nemotron-3 从原人声生成供 ASR 分句和配音共享的说话人时间线。"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Callable, Literal

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ..config import DATA_DIR, MODEL_CACHE_DIR, REPO_ROOT
from .youtube_assets import _save

logger = logging.getLogger(__name__)
# 原声区分说话人模式定义（关闭 / 本地 CAM++ 声纹聚类 / NVIDIA Nemotron-3 端到端分人）
SpeakerDiarizationMode = Literal["off", "campplus", "nemotron3"]
SPEAKER_DIARIZATION_MODES: tuple[SpeakerDiarizationMode, ...] = ("off", "campplus", "nemotron3")
DEFAULT_SPEAKER_DIARIZATION_MODE: SpeakerDiarizationMode = "off"
# 子进程仅透传运行所需的系统环境变量，避免泄露服务凭据。
_WORKER_ENV_NAMES = frozenset({
    "APPDATA", "CUDA_PATH", "CUDA_VISIBLE_DEVICES", "DEVICE", "HOMEDRIVE", "HOMEPATH",
    "LOCALAPPDATA", "PATH", "PROGRAMDATA", "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP",
    "USERNAME", "USERPROFILE", "WINDIR",
})
_NEMOTRON_MERGE_GAP_MS = 40
_NEMOTRON_MIN_SEGMENT_MS = 50
_NEMOTRON_MIN_TIMEOUT_SECONDS = 120.0
_NEMOTRON_POLL_SECONDS = 0.5
_NEMOTRON_CLEANUP_SECONDS = 5.0
_RATE = 16_000
_VERSION = 3
_VAD_MODEL = "speech_fsmn_vad_zh-cn-16k-common-pytorch"
# 过滤极低能量的 VAD 静音/底噪误检切片（同时满足绝对与相对阈值，避免误伤轻声录音）。
_MIN_CHUNK_RMS = 0.006
_MIN_CHUNK_RMS_RATIO = 0.10
# 切片数足够多时，将仅占 1 块的孤立噪点簇降级为未确认离群块，防止谱聚类冒出假说话人。
_MIN_CLUSTER_CHUNKS = 2
_MIN_CLUSTER_DEMOTE_TOTAL = 20
# 超过 2048 块时改走 UMAP+HDBSCAN，并固定随机种子保证分人结果可复现。
_UMAP_HDBSCAN_THRESHOLD = 2048
_UMAP_RANDOM_STATE = 42
# 用原始 192 维 CAM++ 声纹直接回收高置信度 HDBSCAN 离群块（-1），消除单人长视频被密度裁剪拆碎的问题。
_RECOVER_MIN_SIMILARITY = 0.65
_RECOVER_SIMILARITY_MARGIN = 0.12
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


def normalize_speaker_diarization_mode(value: object, *, strict: bool = False) -> SpeakerDiarizationMode:
    """将布尔/整型/字符串形式的原声分人配置统一规整为 off / campplus / nemotron3。"""
    if value is None:
        return DEFAULT_SPEAKER_DIARIZATION_MODE
    if isinstance(value, bool):
        return "campplus" if value else "off"
    if isinstance(value, int):
        if value == 0:
            return "off"
        if value == 1:
            return "campplus"
        if value == 2:
            return "nemotron3"
        if strict:
            raise ValueError(f"不支持的原声分人模式：{value!r}")
        return DEFAULT_SPEAKER_DIARIZATION_MODE
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            if strict:
                raise ValueError("原声分人模式不能为空。")
            return DEFAULT_SPEAKER_DIARIZATION_MODE
        if cleaned in {"off", "false", "0", "none"}:
            return "off"
        if cleaned in {"campplus", "cam++", "true", "1", "on"}:
            return "campplus"
        if cleaned in {"nemotron3", "nemotron-3", "nemotron", "2"}:
            return "nemotron3"
    if strict:
        raise ValueError(f"不支持的原声分人模式：{value!r}")
    return DEFAULT_SPEAKER_DIARIZATION_MODE


def is_speaker_diarization_enabled(value: object) -> bool:
    """判断任务配置是否启用了原声区分说话人。"""
    return normalize_speaker_diarization_mode(value) != "off"


def _runtime() -> Path:
    return Path(os.getenv("SPEAKER_DIARIZATION_DIR") or DATA_DIR / "3d-speaker").expanduser()


def _nemotron_runtime() -> Path:
    return Path(os.getenv("NEMOTRON_DIAR_DIR") or DATA_DIR / "nemotron-diar").expanduser().resolve()


def _nemotron_paths(runtime: Path) -> tuple[Path, Path]:
    python = runtime / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    model_dir = runtime / "model"
    if not python.is_file() or not (model_dir / "config.json").is_file() or not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"Nemotron-3 音频分人需要独立环境与模型权重：{python}；{model_dir}")
    return python, model_dir


def _nemotron_worker_env(runtime: Path) -> dict[str, str]:
    """构造 Nemotron-3 离线推理子进程环境变量。"""
    return {key: value for key, value in os.environ.items() if key.upper() in _WORKER_ENV_NAMES} | {
        "HF_HOME": str(runtime / "hf-cache"),
        "TORCHINDUCTOR_CACHE_DIR": str(runtime / "torch-cache"),
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONNOUSERSITE": "1",
    }


def _cache_file(session: Path) -> Path:
    return session / "metadata" / "speaker_diarization.json"


def _from_payload(data: dict) -> SpeakerTimeline:
    return SpeakerTimeline(tuple(SpeakerTurn(**row) for row in data["turns"]), data["voices"])


def _read_cached(session: Path, *, allow_legacy: bool = False) -> dict | None:
    try:
        data = json.loads(_cache_file(session).read_text(encoding="utf-8"))
        if data["version"] == _VERSION or (allow_legacy and data["version"] in (1, 2)):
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


def get_speaker_timeline(
    vocals: Path,
    session: Path,
    *,
    mode: object = "campplus",
    check_cancelled: Callable[[], None] | None = None,
) -> SpeakerTimeline:
    engine = normalize_speaker_diarization_mode(mode, strict=True)
    if engine == "off":
        raise ValueError("原声分人模式为 off 时不应调用说话人时间线提取。")

    runtime = _runtime()
    classifier = runtime / "voice-classifier" / "gender_classifier.onnx"
    if engine == "nemotron3":
        if check_cancelled is not None:
            check_cancelled()
        nemotron_dir = _nemotron_runtime()
        python, model_dir = _nemotron_paths(nemotron_dir)
        files = (
            vocals,
            model_dir / "config.json",
            model_dir / "processor_config.json",
            model_dir / "model.safetensors",
            classifier,
            classifier.with_name("config.json"),
        )
    else:
        weight = runtime / "campplus_cn_en_common.pt"
        vad = Path(os.getenv("SPEAKER_VAD_DIR") or MODEL_CACHE_DIR / "models" / "iic" / _VAD_MODEL)
        if not weight.is_file() or not (vad / "model.pt").is_file():
            raise FileNotFoundError(f"音频分人需要本地 CAM++ 权重和 FSMN-VAD：{weight}；{vad}")
        files = (vocals, weight, vad / "model.pt", classifier, classifier.with_name("config.json"))

    signature = hashlib.sha256(
        json.dumps({"engine": engine, "files": [_file_signature(path) for path in files]}).encode()
    ).hexdigest()
    cached = _read_cached(session)
    if cached and cached.get("signature") == signature:
        return _from_payload(cached)

    samples, rate = sf.read(vocals, dtype="float32", always_2d=True)
    audio = samples.mean(axis=1)
    if rate != _RATE:
        common = gcd(rate, _RATE)
        audio = resample_poly(audio, _RATE // common, rate // common)
    duration_ms = round(len(audio) * 1000 / _RATE)
    if engine == "nemotron3":
        turns = _infer_turns_nemotron3(
            vocals, python, model_dir, nemotron_dir, duration_ms, check_cancelled=check_cancelled,
        )
    else:
        turns = _infer_turns(audio, weight, vad)
    voices = _voice_types(audio, turns, classifier)
    data = {
        "version": _VERSION,
        "engine": engine,
        "signature": signature,
        "turns": [asdict(turn) for turn in turns],
        "voices": voices,
    }
    if engine == "nemotron3" and check_cancelled is not None:
        check_cancelled()
    _save(_cache_file(session), json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
    return _from_payload(data)


def _turns_from_nemotron_segments(segments: list[dict], duration_ms: int) -> list[SpeakerTurn]:
    """将 Nemotron-3 输出的毫秒级说话人片段整理为按首现编号的有序发言段。"""
    normalized: list[tuple[int, int, object]] = []
    for item in segments:
        start = max(0, int(round(item["start"])))
        end = int(round(item["end"]))
        if duration_ms > 0:
            end = min(end, duration_ms)
        if end - start < _NEMOTRON_MIN_SEGMENT_MS:
            continue
        normalized.append((start, end, item["speaker"]))
    if not normalized:
        return []
    normalized.sort(key=lambda row: (row[0], row[1]))
    raw_ids = dict.fromkeys(row[2] for row in normalized)
    names = {raw_id: f"spk-{index:02d}" for index, raw_id in enumerate(raw_ids, 1)}
    merged: list[list[object]] = []
    for start, end, raw_id in normalized:
        speaker = names[raw_id]
        # 仅合并相邻且同说话人、间隔不超过 40ms 的帧抖动碎片，不跨越其他说话人或长停顿。
        if merged and merged[-1][2] == speaker and start - int(merged[-1][1]) <= _NEMOTRON_MERGE_GAP_MS:
            merged[-1][1] = max(int(merged[-1][1]), end)
        else:
            merged.append([start, end, speaker])
    return [SpeakerTurn(int(start), int(end), str(speaker)) for start, end, speaker in merged if int(end) > int(start)]


def _infer_turns_nemotron3(
    vocals: Path,
    python: Path,
    model_dir: Path,
    runtime: Path,
    duration_ms: int,
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> list[SpeakerTurn]:
    """通过隔离虚拟环境调用 Nemotron-3-Diarization 离线推理脚本。"""
    runner = REPO_ROOT / "scripts" / "nemotron_diar_worker.py"
    if not runner.is_file():
        raise FileNotFoundError(f"缺少 Nemotron-3 推理脚本：{runner}")
    if check_cancelled is not None:
        check_cancelled()
    # 给模型加载预留时间，长录音按音频时长的一半延长推理限时。
    timeout = max(_NEMOTRON_MIN_TIMEOUT_SECONDS, duration_ms / 2000)
    with TemporaryDirectory(prefix="nemotron-diar-") as tmp:
        output_json = Path(tmp) / "segments.json"
        stdout_file, stderr_file = Path(tmp) / "stdout.log", Path(tmp) / "stderr.log"
        # 直接落日志，等待和终止时无需等可能被后代进程继承的输出管道关闭。
        with stdout_file.open("wb") as stdout, stderr_file.open("wb") as stderr:
            process = subprocess.Popen(
                [str(python), "-B", "-u", str(runner), str(model_dir), str(vocals), str(output_json)],
                cwd=runtime,
                env=_nemotron_worker_env(runtime),
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
            deadline = monotonic() + timeout
            try:
                while process.poll() is None:
                    if check_cancelled is not None:
                        check_cancelled()
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise RuntimeError(f"Nemotron-3 分人推理超时（{timeout:g} 秒）。")
                    try:
                        process.wait(timeout=min(_NEMOTRON_POLL_SECONDS, remaining))
                    except subprocess.TimeoutExpired:
                        continue
                if check_cancelled is not None:
                    check_cancelled()
            finally:
                if process.poll() is None:
                    _kill_nemotron_process(process)
        if process.returncode != 0 or not output_json.is_file():
            detail = stderr_file.read_text(encoding="utf-8", errors="replace").strip()
            detail = detail or stdout_file.read_text(encoding="utf-8", errors="replace").strip()
            lines = detail.splitlines()
            reason = lines[-1][:500] if lines else "无错误详情"
            raise RuntimeError(f"Nemotron-3 分人推理失败（{process.returncode}）：{reason}")
        payload = json.loads(output_json.read_text(encoding="utf-8"))
    return _turns_from_nemotron_segments(payload.get("segments") or [], duration_ms)


def _kill_nemotron_process(process: subprocess.Popen) -> None:
    if os.name == "nt":
        # Windows 的 venv 解释器是启动器，需要一并结束它实际启动的 Python 进程。
        try:
            import psutil
        except ImportError:
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW, timeout=_NEMOTRON_CLEANUP_SECONDS,
                )
            except (OSError, subprocess.TimeoutExpired):
                logger.warning("无法通过 taskkill 清理 Nemotron-3 进程树：%d", process.pid)
        else:
            try:
                children = psutil.Process(process.pid).children(recursive=True)
            except psutil.Error:
                children = []
            for child in reversed(children):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied:
                    logger.warning("无法终止 Nemotron-3 子进程：%d", child.pid)
            if children:
                psutil.wait_procs(children, timeout=_NEMOTRON_CLEANUP_SECONDS)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    if process.poll() is None:
        process.kill()
    try:
        process.wait(timeout=_NEMOTRON_CLEANUP_SECONDS)
    except subprocess.TimeoutExpired:
        logger.warning("Nemotron-3 进程未在清理时限内退出：%d", process.pid)


def _filter_silent_chunks(audio: np.ndarray, chunks: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """剔除 VAD 误检的极低能量静音/底噪切片，避免在聚类阶段生成假说话人。"""
    if not chunks:
        return chunks
    rms_values = np.array(
        [
            float(np.sqrt(np.mean(clip * clip))) if clip.size else 0.0
            for left, right in chunks
            for clip in (audio[left * 16:right * 16],)
        ],
        dtype=np.float32,
    )
    ref_rms = float(np.percentile(rms_values, 75))
    threshold = min(_MIN_CHUNK_RMS, ref_rms * _MIN_CHUNK_RMS_RATIO)
    kept = [chunk for chunk, rms in zip(chunks, rms_values) if rms >= threshold]
    return kept or chunks


def _cluster_vectors(vectors: np.ndarray) -> np.ndarray:
    """按切片规模选择谱聚类或固定种子的 UMAP+HDBSCAN，并执行余弦合并。"""
    from funasr.models.campplus.cluster_backend import ClusterBackend, SpectralCluster

    count = len(vectors)
    if count >= _UMAP_HDBSCAN_THRESHOLD:
        import umap.umap_ as umap
        from sklearn.cluster import HDBSCAN

        backend = ClusterBackend()
        reduced = umap.UMAP(
            n_neighbors=20,
            min_dist=0.0,
            n_components=min(60, count - 2),
            metric="cosine",
            random_state=_UMAP_RANDOM_STATE,
            n_jobs=1,
        ).fit_transform(vectors)
        labels = HDBSCAN(
            min_samples=10,
            min_cluster_size=10,
            allow_single_cluster=True,
            copy=True,
        ).fit_predict(reduced)
        if labels.size and int(labels.max()) >= 1:
            labels = backend.merge_by_cos(labels, vectors, backend.model_config["merge_thr"])
        return labels
    if count >= 20:
        return ClusterBackend()(vectors)
    if count >= 9:
        return SpectralCluster(max_num_spks=min(4, count - 2))(vectors)
    return np.zeros(count, dtype=int)


def _refine_cluster_labels(labels: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """降级极小噪点簇，并用原始 CAM++ 声纹回收高置信度的离群切片（-1）。"""
    refined = np.array([max(-1, int(label)) for label in labels], dtype=int)
    if len(refined) >= _MIN_CLUSTER_DEMOTE_TOTAL:
        counts: dict[int, int] = defaultdict(int)
        for label in refined:
            if label >= 0:
                counts[int(label)] += 1
        if any(cnt >= _MIN_CLUSTER_CHUNKS for cnt in counts.values()):
            for label, cnt in counts.items():
                if cnt < _MIN_CLUSTER_CHUNKS:
                    refined[refined == label] = -1

    known = sorted(label for label in set(int(x) for x in refined) if label >= 0)
    if not known or not np.any(refined < 0):
        return refined

    centers = np.stack([vectors[refined == label].mean(axis=0) for label in known])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
    unit_vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    scores = unit_vectors @ centers.T

    for index in np.flatnonzero(refined < 0):
        row = scores[index]
        best_col = int(np.argmax(row))
        best_sim = float(row[best_col])
        if best_sim < _RECOVER_MIN_SIMILARITY:
            continue
        if len(known) > 1:
            # 多人场景下要求明显领先其他说话人，避免把串音或短插话错并给邻近人。
            second_sim = float(np.max(np.delete(row, best_col)))
            if best_sim - second_sim < _RECOVER_SIMILARITY_MARGIN:
                continue
        refined[index] = known[best_col]
    return refined


def _infer_turns(audio: np.ndarray, weights: Path, vad: Path) -> list[SpeakerTurn]:
    import torch
    from funasr import AutoModel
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
    chunks = _filter_silent_chunks(audio, chunks)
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
        labels = _cluster_vectors(vectors)
    labels = _refine_cluster_labels(labels, vectors)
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
