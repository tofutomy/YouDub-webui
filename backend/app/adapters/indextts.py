from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import soundfile as sf

from ..config import DATA_DIR, REPO_ROOT
from .youtube_assets import _save

INDEXTTS_MODE = "indextts25"
INDEXTTS_SOURCE_MODE = "indextts25_source"
_LANGUAGES = {"zh": "ZH", "en": "EN", "ja": "JA", "es": "ES", "ar": "AR"}
_RUN_NAME = re.compile(r"indextts25-[0-9a-f]{20}")
_ENV_NAMES = frozenset({
    "APPDATA", "CUDA_PATH", "CUDA_VISIBLE_DEVICES", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA",
    "PATH", "PROGRAMDATA", "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE", "WINDIR",
})


_VOICE_SETTING_KEY = "indextts.voice_preferences"
_PREVIEW_TEXT = "这是一段音色试听。接下来，我们来看几个重要的变化。"
_INFERENCE_LOCK = threading.Lock()


class PreviewBusy(RuntimeError):
    pass


def is_indextts_mode(mode: str | None) -> bool:
    return (mode or "").strip().lower() in {INDEXTTS_MODE, INDEXTTS_SOURCE_MODE}


def _result_file(session: Path) -> Path:
    return session / "metadata" / "tts.indextts25.json"


def get_indextts_output_dir(session: Path) -> Path:
    try:
        name = json.loads(_result_file(session).read_text(encoding="utf-8"))["directory"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FileNotFoundError("缺少 IndexTTS 配音结果，请重跑语音合成阶段。") from exc
    if not isinstance(name, str) or not _RUN_NAME.fullmatch(name):
        raise ValueError("IndexTTS 配音目录记录无效，请重跑语音合成阶段。")
    return session / "segments" / "tts" / name


def _file_stamp(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def _ready_audio(path: Path) -> bool:
    try:
        return sf.info(path).frames > 0
    except (RuntimeError, OSError):
        return False


def _offline_env(runtime: Path) -> dict[str, str]:
    # 子进程只继承运行所需的系统环境，不读取 YouDub 的服务凭据。
    return {key: value for key, value in os.environ.items() if key.upper() in _ENV_NAMES} | {
        "HF_HOME": str(runtime / "hf-cache"),
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONNOUSERSITE": "1",
    }


def _runtime_dir() -> Path:
    return Path(os.getenv("INDEXTTS_RUNTIME_DIR") or DATA_DIR / "indextts25").expanduser().resolve()


def _engine_paths(runtime: Path) -> tuple[Path, Path, Path]:
    engine = runtime / "engine"
    python = engine / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    weights = runtime / "checkpoints"
    if not python.is_file() or not (weights / "config.yaml").is_file() or not (weights / "gpt.pth").is_file():
        raise FileNotFoundError(f"IndexTTS 2.5 的独立环境或权重未准备好：{runtime}")
    return engine, python, weights


def _voice_catalog(runtime: Path) -> dict[str, tuple[str, Path]]:
    default = Path(os.getenv("INDEXTTS_SPEAKER_WAV") or runtime / "speaker.wav").expanduser().resolve()
    catalog = {"default": ("default", default)} if _ready_audio(default) else {}
    for kind in ("male", "female"):
        for path in sorted(runtime.glob(f"speaker-{kind}*.wav"),
                           key=lambda p: (p.name != f"speaker-{kind}.wav", p.name)):
            if _ready_audio(path):
                catalog[path.name] = (kind, path)
    return catalog


def _preferences(catalog: dict[str, tuple[str, Path]]) -> dict:
    from .. import database

    try:
        stored = json.loads(database.get_setting(_VOICE_SETTING_KEY, "{}"))
    except ValueError:
        stored = {}
    if not isinstance(stored, dict):
        stored = {}
    fixed = stored.get("fixed_voice")
    result = {"fixed_voice": fixed if isinstance(fixed, str) and fixed in catalog else "default"}
    for kind in ("male", "female"):
        current = [voice_id for voice_id, (group, _) in catalog.items() if group == kind]
        saved = stored.get(kind)
        order = [voice_id for voice_id in saved if voice_id in current] if isinstance(saved, list) else []
        # 已移除的音色自动滤掉，新加入的音色放到本组末尾。
        result[kind] = list(dict.fromkeys(order + current))
    return result


def list_voice_settings() -> dict:
    from ..index_voice_library import local_voice_display

    catalog = _voice_catalog(_runtime_dir())
    config = _preferences(catalog)
    ids = (["default"] if "default" in catalog else []) + config["male"] + config["female"]
    return {
        "fixed_voice": config["fixed_voice"],
        "voices": [
            {"id": key, "group": catalog[key][0], **local_voice_display(catalog[key][1])}
            for key in ids
        ],
    }


def save_voice_settings(fixed_voice: str, male: list[str], female: list[str]) -> dict:
    from .. import database

    catalog = _voice_catalog(_runtime_dir())
    if fixed_voice != "default" and fixed_voice not in catalog:
        raise ValueError("所选的全片固定音色已不存在，请刷新音色列表。")
    for group, order in (("male", male), ("female", female)):
        existing = {voice_id for voice_id, (kind, _) in catalog.items() if kind == group}
        if len(order) != len(set(order)) or any(voice_id not in existing for voice_id in order):
            raise ValueError("音色顺序与本机音色不符，请刷新后再保存。")
    database.set_setting(_VOICE_SETTING_KEY, json.dumps({"fixed_voice": fixed_voice, "male": male, "female": female}))
    return list_voice_settings()


def _preview_path(runtime: Path, voice: Path) -> Path:
    weights = runtime / "checkpoints"
    stamp = (_file_stamp(voice), _file_stamp(weights / "gpt.pth"), _file_stamp(weights / "config.yaml"), _PREVIEW_TEXT)
    digest = hashlib.sha256(json.dumps(stamp, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
    return runtime / "voice-previews" / f"{digest}.wav"


def voice_preview_path(voice_id: str) -> Path:
    runtime = _runtime_dir()
    catalog = _voice_catalog(runtime)
    if voice_id not in catalog:
        raise KeyError(voice_id)
    return _preview_path(runtime, catalog[voice_id][1])


def prepare_voice_previews(voice_ids: list[str] | None = None) -> dict[str, Path]:
    from .. import worker

    runtime = _runtime_dir()
    catalog = _voice_catalog(runtime)
    selected = catalog if voice_ids is None else {voice_id: catalog[voice_id] for voice_id in voice_ids}
    paths = {voice_id: _preview_path(runtime, voice) for voice_id, (_, voice) in selected.items()}
    if all(_ready_audio(path) for path in paths.values()):
        return paths

    engine, python, weights = _engine_paths(runtime)
    if not _INFERENCE_LOCK.acquire(blocking=False):
        raise PreviewBusy("IndexTTS 正在运行，请稍后试听。")
    try:
        if worker.current_task_id() is not None:
            raise PreviewBusy("YouDub 正在处理任务，等任务结束后再生成此试听。")
        jobs = [{"index": 1, "text": _PREVIEW_TEXT, "emotion_audio": None,
                 "speaker": str(selected[key][1]), "output": str(path)}
                for key, path in paths.items() if not _ready_audio(path)]
        if jobs:
            preview_dir = runtime / "voice-previews"
            preview_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="generate-", dir=preview_dir) as tmp:
                manifest = Path(tmp) / "request.json"
                _save(manifest, json.dumps({"weights": str(weights), "alpha": 0, "language": "ZH", "jobs": jobs},
                                          ensure_ascii=False).encode("utf-8"))
                _run_inference(python, engine, manifest, runtime, len(jobs), None, None)
        if any(not _ready_audio(path) for path in paths.values()):
            raise RuntimeError("IndexTTS 未生成有效的试听音频。")
        return paths
    finally:
        _INFERENCE_LOCK.release()


def _speaker_profiles(items, vocals_dir, session, catalog, preferences) -> dict[str, Path]:
    from .speaker_diarization import read_speaker_timeline

    timeline = read_speaker_timeline(session)
    if timeline is None or any(
        not str(row.get("speaker", "")).startswith(("spk-", "unknown-")) for row in items
    ):
        raise ValueError("缺少当前译文的说话人标记，请从句子划分阶段重跑。")
    profiles = {}
    # 按首次发言顺序分配不同的预设，同一个人在全片始终使用同一音色。
    available = {kind: iter(catalog[key][1] for key in preferences[kind]) for kind in ("male", "female")}
    for speaker in dict.fromkeys(row.get("speaker") for row in items):
        if not speaker or speaker.startswith("unknown-"):
            continue
        kind = timeline.voices.get(speaker)
        choice = next(available[kind], None) if kind in available else None
        if choice is None:
            # 声音分类不确定或同类预设不足时，固定使用该人自己的长参考。
            candidates = [vocals_dir / f"{index:04d}.wav" for index, row in enumerate(items, 1)
                          if row.get("speaker") == speaker]
            choice = max((p for p in candidates if _ready_audio(p)),
                         key=lambda p: min(sf.info(p).duration, 15), default=None)
        if choice is not None:
            profiles[speaker] = choice
    return profiles


def generate_tts(
    translation_file: Path,
    vocals_dir: Path,
    session: Path,
    *,
    target_language: str,
    text_normalize: bool = False,
    speaker_diarization: bool = False,
    source_voice: bool = False,
    progress_callback: Callable[[int, str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> Path:
    from ._tts_text_normalize import prepare_tts_text
    language = _LANGUAGES.get(target_language)
    if language is None:
        raise ValueError(f"IndexTTS 2.5 暂不支持配音语言：{target_language}")

    runtime = _runtime_dir()
    engine, python, weights = _engine_paths(runtime)
    items = json.loads(translation_file.read_text(encoding="utf-8"))["translation"]
    default_path = Path(os.getenv("INDEXTTS_SPEAKER_WAV") or runtime / "speaker.wav").expanduser().resolve()
    profiles: dict[str, Path] = {}
    source_refs: dict[int, tuple[Path, str]] = {}
    if source_voice:
        from ._source_tts_voice import source_voice_references

        source_refs = source_voice_references(items, vocals_dir, per_speaker=speaker_diarization)
        speaker = default_path
    else:
        catalog = _voice_catalog(runtime)
        preferences = _preferences(catalog)
        speaker = catalog.get(preferences["fixed_voice"], ("default", default_path))[1]
        if not speaker_diarization and not _ready_audio(speaker):
            raise ValueError(f"IndexTTS 的固定音色参考音频无效或缺失：{speaker}")
        if speaker_diarization:
            profiles = _speaker_profiles(items, vocals_dir, session, catalog, preferences)
    alpha = float(os.getenv("INDEXTTS_EMO_ALPHA", "0.7"))
    if not 0 <= alpha <= 1:
        raise ValueError("INDEXTTS_EMO_ALPHA 必须在 0 到 1 之间。")

    jobs, references, speaker_stamps = [], [], {}
    selected_voices = {key: value.name for key, value in profiles.items()}
    for index, row in enumerate(items, start=1):
        text = (row.get("dst") or row.get("zh") or "").strip()
        # 仅改写发往 IndexTTS 的配音文本（去除括号备注，按需词条口语化），同时自动纳入签名以隔离缓存
        text = prepare_tts_text(
            text,
            target_language=row.get("dst_lang") or target_language,
            text_normalize=text_normalize,
        )
        reference = vocals_dir / f"{index:04d}.wav"
        if text and not _ready_audio(reference):
            raise ValueError(f"第 {index} 句的原声切片缺失或无效，无法参考原句情绪。")
        references.append(_file_stamp(reference) if text else None)
        if source_voice:
            voice = source_refs.get(index, (reference, ""))[0]
            if text:
                key = str(row.get("speaker") or "") if speaker_diarization else "default"
                if speaker_diarization and not key.startswith("spk-"):
                    key = f"unknown-{index}"
                selected_voices[key] = voice.name
        else:
            voice = profiles.get(row.get("speaker"), reference) if speaker_diarization else speaker
        if text:
            speaker_stamps[str(voice)] = _file_stamp(voice)
        jobs.append({"index": index, "text": text, "emotion_audio": str(reference) if text else None,
                     "speaker": str(voice) if text else None})

    # 参考音色、情绪强度、分句或任一句输入变化时，使用独立的缓存目录。
    signature = (language, alpha, speaker_stamps, _file_stamp(weights / "config.yaml"),
                 _file_stamp(weights / "gpt.pth"), jobs, references)
    digest = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
    output_dir = session / "segments" / "tts" / f"indextts25-{digest}"
    output_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        job["output"] = str(output_dir / f"{job['index']:04d}.wav")
    remaining = [job for job in jobs if not _ready_audio(Path(job["output"]))]
    if remaining:
        manifest = output_dir / "request.json"
        request = {"weights": str(weights), "speaker": str(speaker), "alpha": alpha,
                   "language": language, "jobs": remaining}
        _save(manifest, json.dumps(request, ensure_ascii=False).encode("utf-8"))
        try:
            with _INFERENCE_LOCK:
                _run_inference(python, engine, manifest, runtime, len(jobs), progress_callback, check_cancelled)
        finally:
            manifest.unlink(missing_ok=True)
    if any(not _ready_audio(Path(job["output"])) for job in jobs):
        raise RuntimeError(f"IndexTTS 合成结果不完整：{output_dir}")
    _save(_result_file(session), json.dumps({"directory": output_dir.name, "voices": selected_voices}).encode("utf-8"))
    if progress_callback is not None:
        progress_callback(100, f"已生成 {len(jobs)} 个 IndexTTS 片段")
    return output_dir


def _run_inference(python, engine, manifest, runtime, total, progress_callback, check_cancelled):
    log = manifest.parent / "inference.log"
    if check_cancelled is not None:
        check_cancelled()
    if progress_callback is not None:
        progress_callback(0, "正在加载 IndexTTS 2.5")
    runner = REPO_ROOT / "scripts" / "indextts_worker.py"
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            [str(python), "-B", "-u", str(runner), str(manifest)], cwd=engine, env=_offline_env(runtime),
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            last_count = -1
            while process.poll() is None:
                if check_cancelled is not None:
                    check_cancelled()
                count = sum(1 for _ in manifest.parent.glob("[0-9]*.wav"))
                if progress_callback is not None and count != last_count:
                    progress_callback(min(99, round(count / total * 100)), f"IndexTTS 已合成 {count}/{total} 句")
                    last_count = count
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if process.returncode:
        detail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        reason = detail[-1][:500] if detail else "无错误详情"
        raise RuntimeError(f"IndexTTS 合成失败（{process.returncode}）：{reason}。日志：{log}")
