from __future__ import annotations

import gc
import sys
import traceback
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Callable

from . import database, worker
from .adapters.ffmpeg import source_duration_seconds
from .config import WORKFOLDER
from .devices import device_plan_summary, resolve_device
from .gpu_slot import gpu_slot
from .runtime_checks import validate_runtime_device
from .sources import detect_source, get_source_for_task
from .stages import STAGES
from .stops import STOPPED_MESSAGE, mark_task_as_stopped
from .youtube import is_local_upload_url, is_localdir_url


def _task_diarization_mode(task: dict) -> str:
    from .adapters.breeze_tts import BREEZE_TTS_MODE
    from .adapters.cosyvoice3_tts import COSYVOICE3_EMOTION_MODE
    from .adapters.drama3_tts import DRAMA3_EMOTION_MODE
    from .adapters.indextts import INDEXTTS_SOURCE_MODE
    from .adapters.speaker_diarization import normalize_speaker_diarization_mode
    from .adapters.voxcpm import VOXCPM_EMOTION_MODE

    mode = normalize_speaker_diarization_mode(task.get("speaker_diarization"))
    # 原视频固定音色类模式需要区分说话人，未指定分人引擎时默认使用 CAM++。
    if mode == "off" and task.get("tts_mode") in {
        BREEZE_TTS_MODE,
        INDEXTTS_SOURCE_MODE,
        VOXCPM_EMOTION_MODE,
        DRAMA3_EMOTION_MODE,
        COSYVOICE3_EMOTION_MODE,
    }:
        return "campplus"
    return mode


class PipelineStopped(Exception):
    """Raised by the pipeline when a user-requested stop is observed."""


@dataclass
class PipelineArtifacts:
    session: Path | None = None
    video_file: Path | None = None
    vocals_file: Path | None = None
    bgm_file: Path | None = None
    asr_file: Path | None = None
    asr_fixed_file: Path | None = None
    translation_file: Path | None = None
    vocals_dir: Path | None = None
    tts_dir: Path | None = None
    dubbing_file: Path | None = None
    timings_file: Path | None = None
    final_video: Path | None = None


def _write_log(task_id: str, message: str) -> None:
    path = database.log_path(task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = database.now_iso()
    with path.open("a", encoding="utf-8") as handle:
        for line in message.rstrip().splitlines() or [""]:
            handle.write(f"[{timestamp}] {line}\n")


def _require(value, name: str):
    if value is None:
        raise RuntimeError(f"Missing pipeline artifact: {name}")
    return value


def _require_existing(path: Path, name: str) -> Path:
    if not path.exists():
        raise RuntimeError(f"Missing cached pipeline artifact: {name} ({path})")
    return path


class PipelineRunner:
    def __init__(self, task_id: str):
        self.task_id = task_id
        self.artifacts = PipelineArtifacts()
        self._progress_state: dict[str, tuple[int, float]] = {}
        self._stage_handlers: dict[str, Callable[[dict], None]] = {
            "download": self._download,
            "separate": self._separate,
            "asr": self._asr,
            "asr_fix": self._asr_fix,
            "translate": self._translate,
            "split_audio": self._split_audio,
            "tts": self._tts,
            "merge_audio": self._merge_audio,
            "merge_video": self._merge_video,
        }

    def run(self) -> None:
        task = database.get_task(self.task_id)
        if not task:
            return

        database.update_task(self.task_id, status="running", started_at=database.now_iso())
        self.log("Task started")

        try:
            validate_runtime_device()
            self.log(f"Device plan: {device_plan_summary()}")
            for stage in STAGES:
                self._run_stage(stage.name)
                # Stop after translate if configured (subtitles-only mode).
                if stage.name == "translate":
                    task = database.get_task(self.task_id)
                    if task and task.get("stop_after_translate"):
                        database.update_task(
                            self.task_id,
                            status="succeeded",
                            current_stage="translate",
                            completed_at=database.now_iso(),
                        )
                        self.log("Pipeline stopped after translate (stop_after_translate enabled)")
                        return
            final_video = str(self.artifacts.final_video) if self.artifacts.final_video else None
            database.update_task(
                self.task_id,
                status="succeeded",
                current_stage="done",
                final_video_path=final_video,
                completed_at=database.now_iso(),
            )
            self.log("Task succeeded")
        except PipelineStopped as exc:
            mark_task_as_stopped(self.task_id, error_message=str(exc))
            self.log(f"Task stopped: {exc}")
        except Exception as exc:
            current = database.get_task(self.task_id)
            failed_stage = current["current_stage"] if current else None
            if failed_stage and failed_stage != "done":
                database.update_stage(
                    self.task_id,
                    failed_stage,
                    status="failed",
                    completed_at=database.now_iso(),
                    error_message=str(exc),
                    last_message="Failed",
                )
            database.update_task(
                self.task_id,
                status="failed",
                error_message=str(exc),
                completed_at=database.now_iso(),
            )
            self.log("Task failed")
            self.log(traceback.format_exc())

    def run_single_stage(self, stage_name: str) -> None:
        """Run only the specified stage, restoring artifacts from previous stages."""
        task = database.get_task(self.task_id)
        if not task:
            return

        database.update_task(self.task_id, status="running", started_at=database.now_iso())
        self.log(f"Single stage rerun: {stage_name}")

        try:
            validate_runtime_device()
            # Restore artifacts from all previous stages
            for s in STAGES:
                if s.name == stage_name:
                    break
                if self._stage_status(s.name) == "succeeded":
                    self._restore_cached_stage(s.name, database.get_task(self.task_id))

            # Run the target stage
            self._run_stage(stage_name)

            database.update_task(
                self.task_id,
                status="succeeded",
                current_stage="done",
                completed_at=database.now_iso(),
            )
            self.log(f"Single stage rerun completed: {stage_name}")
        except PipelineStopped as exc:
            mark_task_as_stopped(self.task_id, error_message=str(exc))
            self.log(f"Single stage rerun stopped: {stage_name}")
        except Exception as exc:
            database.update_stage(
                self.task_id,
                stage_name,
                status="failed",
                completed_at=database.now_iso(),
                error_message=str(exc),
                last_message="Failed",
            )
            database.update_task(
                self.task_id,
                status="failed",
                error_message=str(exc),
                completed_at=database.now_iso(),
            )
            self.log(f"Single stage rerun failed: {stage_name}")
            self.log(traceback.format_exc())

    def log(self, message: str) -> None:
        _write_log(self.task_id, message)

    def stage_message(self, stage: str, message: str) -> None:
        database.update_stage(self.task_id, stage, last_message=message)
        self.log(f"[{stage}] {message}")

    def stage_progress(self, stage: str, progress: int, message: str, *, force: bool = False) -> None:
        bounded = max(0, min(100, int(progress)))
        now = monotonic()
        previous = self._progress_state.get(stage)
        if previous and not force and bounded < 100:
            last_progress, last_at = previous
            if bounded <= last_progress:
                return
            if now - last_at < 2:
                return
        # Cooperative cancellation: also re-checked at stage boundaries, but checking
        # here means a stop request interrupts long-running stages (e.g. TTS) within
        # a couple of progress ticks (~2s).
        if worker.is_stop_requested(self.task_id):
            raise PipelineStopped(STOPPED_MESSAGE)
        database.update_stage(self.task_id, stage, progress=bounded, last_message=message)
        self._progress_state[stage] = (bounded, now)

    def _stage_status(self, stage: str) -> str | None:
        task = database.get_task(self.task_id)
        for entry in task["stages"] if task else []:
            if entry["name"] == stage:
                return entry["status"]
        return None

    @contextmanager
    def _gpu_stage(self, stage: str):
        waiting = False

        def on_wait() -> None:
            nonlocal waiting
            waiting = True
            self.stage_message(stage, "等待 GPU（其他任务正在使用）。")

        def check_cancelled() -> None:
            if worker.is_stop_requested(self.task_id):
                raise PipelineStopped(STOPPED_MESSAGE)

        with gpu_slot(on_wait, check_cancelled):
            if waiting:
                self.stage_message(stage, "已获得 GPU，继续处理。")
            try:
                yield
            finally:
                # 模型和子进程由各适配器清理。交接前释放本进程的 CUDA 缓存。
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_initialized():
                    gc.collect()
                    try:
                        torch.cuda.empty_cache()
                    except RuntimeError as error:
                        self.log(f"释放 CUDA 缓存失败：{error}")

    @staticmethod
    def _stage_uses_gpu(stage: str, task: dict) -> bool:
        if stage == "separate":
            return resolve_device("demucs").selected.startswith("cuda")
        if stage == "merge_video":
            from .adapters.video_encoding import DEFAULT_VIDEO_ENCODER

            return (task.get("video_encoder") or DEFAULT_VIDEO_ENCODER).startswith("gpu_")
        # 识别及配音支持多种引擎，其中有直接使用 CUDA 的独立进程。
        return stage in {"asr", "tts"}

    def _run_stage(self, stage: str) -> None:
        if self._stage_status(stage) == "succeeded":
            database.update_task(self.task_id, current_stage=stage)
            database.update_stage(self.task_id, stage, progress=100)
            self._restore_cached_stage(stage, database.get_task(self.task_id))
            self.log(f"[{stage}] Reused cached output")
            return
        # Cooperative cancellation point: stop before starting a new stage.
        if worker.is_stop_requested(self.task_id):
            raise PipelineStopped(STOPPED_MESSAGE)
        self._progress_state.pop(stage, None)
        database.update_task(self.task_id, current_stage=stage)
        database.update_stage(
            self.task_id,
            stage,
            status="running",
            progress=0,
            started_at=database.now_iso(),
            completed_at=None,
            error_message=None,
        )
        self.stage_message(stage, "Started")
        task = database.get_task(self.task_id)
        with self._gpu_stage(stage) if self._stage_uses_gpu(stage, task) else nullcontext():
            self._stage_handlers[stage](task)
        database.update_stage(
            self.task_id,
            stage,
            status="succeeded",
            progress=100,
            completed_at=database.now_iso(),
            last_message="Completed",
        )
        self.log(f"[{stage}] Completed")

    def _restore_cached_stage(self, stage: str, task: dict | None) -> None:
        if not task:
            raise RuntimeError("Missing task while restoring cached pipeline artifacts.")
        session_path = task.get("session_path")
        if not session_path:
            raise RuntimeError("Missing cached pipeline artifact: session_path")

        session = _require_existing(Path(session_path), "session")
        self.artifacts.session = session

        if stage == "download":
            self.artifacts.video_file = _require_existing(session / "media" / "video_source.mp4", "video_file")
            return
        if stage == "separate":
            self.artifacts.vocals_file = _require_existing(session / "media" / "audio_vocals.wav", "vocals_file")
            self.artifacts.bgm_file = _require_existing(session / "media" / "audio_bgm.wav", "bgm_file")
            return
        if stage == "asr":
            self.artifacts.asr_file = _require_existing(session / "metadata" / "asr.json", "asr_file")
            return
        if stage == "asr_fix":
            self.artifacts.asr_fixed_file = _require_existing(session / "metadata" / "asr_fixed.json", "asr_fixed_file")
            return
        if stage == "translate":
            from .adapters.openai_translate import get_translation_file

            source = get_source_for_task(task)
            self.artifacts.translation_file = _require_existing(
                get_translation_file(session, source.target_language), "translation_file",
            )
            return
        if stage in ("split_audio", "tts"):
            from .adapters.dubbing_translation import dubbing_segment_dir

            translation = _require(self.artifacts.translation_file, "translation_file")
            if stage == "split_audio":
                self.artifacts.vocals_dir = _require_existing(
                    dubbing_segment_dir(session, translation, "vocals"), "vocals_dir",
                )
            else:
                from .adapters._emotion_recognition import normalize_emotion_engine
                from .adapters.breeze_tts import get_breeze_output_dir, is_breeze_mode
                from .adapters.cosyvoice3_tts import get_cosyvoice3_output_dir, is_cosyvoice3_mode
                from .adapters.drama3_tts import get_drama3_output_dir, is_drama3_mode
                from .adapters.indextts import get_indextts_output_dir, is_indextts_mode
                from .adapters.voxcpm import get_voxcpm_emotion_output_dir, is_voxcpm_emotion_mode

                mode = task.get("tts_mode")
                if is_breeze_mode(mode):
                    emotion_engine = (
                        normalize_emotion_engine(task.get("breeze_emotion_engine"))
                        if mode == "breeze_voice_direction"
                        else None
                    )
                    directory = get_breeze_output_dir(session, mode=mode, emotion_engine=emotion_engine)
                elif is_drama3_mode(mode):
                    emotion_engine = normalize_emotion_engine(task.get("breeze_emotion_engine"))
                    directory = get_drama3_output_dir(
                        session, mode=mode, emotion_engine=emotion_engine,
                        long_reference=bool(task.get("drama3_long_reference")),
                    )
                elif is_cosyvoice3_mode(mode):
                    emotion_engine = normalize_emotion_engine(task.get("breeze_emotion_engine"))
                    directory = get_cosyvoice3_output_dir(session, mode=mode, emotion_engine=emotion_engine)
                elif is_voxcpm_emotion_mode(mode):
                    emotion_engine = normalize_emotion_engine(task.get("breeze_emotion_engine"))
                    directory = get_voxcpm_emotion_output_dir(session, emotion_engine=emotion_engine)
                elif is_indextts_mode(mode):
                    directory = get_indextts_output_dir(session)
                else:
                    directory = dubbing_segment_dir(session, translation, "tts")
                self.artifacts.tts_dir = _require_existing(
                    directory, "tts_dir",
                )
            return
        if stage == "merge_audio":
            self.artifacts.dubbing_file = _require_existing(session / "tmp" / "audio_dubbing.wav", "dubbing_file")
            self.artifacts.timings_file = _require_existing(session / "metadata" / "timings.json", "timings_file")
            return
        if stage == "merge_video":
            self.artifacts.final_video = _require_existing(session / "media" / "video_final.mp4", "final_video")
            return
        raise RuntimeError(f"Unknown pipeline stage: {stage}")

    def _download(self, task: dict) -> None:
        source = get_source_for_task(task)
        if is_local_upload_url(task["url"]):
            from .adapters.local_video import import_local_video

            session, info = import_local_video(task["url"], WORKFOLDER, source)
        elif is_localdir_url(task["url"]):
            from .adapters.local_video import import_localdir_video

            session, info = import_localdir_video(task["url"], WORKFOLDER, source)
        else:
            from .adapters.ytdlp import download_video

            proxy_port = database.get_ytdlp_settings()["proxy_port"]
            if storage_workdir := task.get("storage_workdir"):
                shared_root = Path(storage_workdir)
                session, info = download_video(
                    task["url"], shared_root, source, proxy_port,
                    firefox_profile=Path(task["firefox_profile"]),
                    managed_task_id=self.task_id,
                    saved_session=Path(task["session_path"]) if task.get("session_path") else None,
                    on_session=lambda path: database.update_task(self.task_id, session_path=str(path)),
                )
            else:
                session, info = download_video(task["url"], WORKFOLDER, source, proxy_port)
        self.artifacts.session = session
        self.artifacts.video_file = session / "media" / "video_source.mp4"
        title = (info.get("title") or "").strip() or None
        duration = source_duration_seconds(session, info.get("duration"))
        database.update_task(self.task_id, session_path=str(session), title=title, duration_seconds=duration)
        self.stage_message("download", f"[{source.name}] {title or 'Downloaded'} -> {session}")
        if source.name == "youtube":
            from .adapters.youtube_assets import CAPTION, COVER

            if (session / CAPTION).is_file():
                self.stage_message("download", "已保存原视频英文字幕")
            if (session / COVER).is_file():
                self.stage_message("download", "已保存原视频封面")

    def _separate(self, task: dict) -> None:
        from .adapters.demucs import separate_audio

        session = _require(self.artifacts.session, "session")
        video_file = _require(self.artifacts.video_file, "video_file")
        demucs_model = task.get("demucs_model") or None
        demucs_shifts = task.get("demucs_shifts")
        if demucs_shifts is not None:
            demucs_shifts = int(demucs_shifts)
        self.artifacts.vocals_file, self.artifacts.bgm_file = separate_audio(
            video_file,
            session,
            progress_callback=lambda progress, message: self.stage_progress("separate", progress, message),
            demucs_model=demucs_model,
            shifts=demucs_shifts,
        )
        self.stage_message("separate", f"Vocals: {self.artifacts.vocals_file.name}, BGM: {self.artifacts.bgm_file.name}")

    def _asr(self, task: dict) -> None:
        import json as _json

        session = _require(self.artifacts.session, "session")
        vocals_file = _require(self.artifacts.vocals_file, "vocals_file")
        source = get_source_for_task(task)

        asr_model = task.get("asr_model") or ""
        if asr_model.startswith("parakeet:"):
            from .adapters.parakeet_asr import MODEL_ID, recognize_speech

            if asr_model != MODEL_ID:
                raise ValueError(f"Unknown Parakeet ASR model: {asr_model}")
            self.stage_message("asr", "Using Parakeet v3 INT8 (Sherpa-ONNX)")
            self.artifacts.asr_file = recognize_speech(vocals_file, session, language=source.asr_language)
        elif asr_model.startswith("granite:"):
            from .adapters.granite_asr import recognize_speech

            self.stage_message("asr", "Using Granite Speech 5.0 (audio.cpp)")
            self.artifacts.asr_file = recognize_speech(
                vocals_file, session, language=source.asr_language, model_id=asr_model
            )
        elif asr_model.startswith("cohere:"):
            from .adapters.cohere_asr import recognize_speech

            self.stage_message("asr", "Using Cohere Transcribe 2.0 (audio.cpp)")
            self.artifacts.asr_file = recognize_speech(
                vocals_file, session, language=source.asr_language, model_id=asr_model
            )
        elif asr_model.startswith("mossaudio:"):
            from .adapters.moss_audio_asr import recognize_speech, release_model

            self.stage_message("asr", "Using MOSS-Audio-4B (transformers backend)")
            try:
                self.artifacts.asr_file = recognize_speech(
                    vocals_file, session, language=source.asr_language
                )
            finally:
                release_model()
        elif asr_model.startswith("arkasr:"):
            from .adapters.ark_asr import recognize_speech, release_model

            self.stage_message("asr", "Using ARK-ASR-3B (transformers backend)")
            try:
                self.artifacts.asr_file = recognize_speech(
                    vocals_file, session, language=source.asr_language
                )
            finally:
                release_model()
        elif asr_model.startswith("qwen3asr:"):
            from .adapters.qwen3_asr import recognize_speech, release_model

            self.stage_message("asr", "Using Qwen3-ASR (transformers backend)")
            try:
                self.artifacts.asr_file = recognize_speech(
                    vocals_file, session, language=source.asr_language
                )
            finally:
                release_model()
        elif asr_model.startswith("funasr:"):
            from .adapters import remote_funasr_asr

            model_id = asr_model.split(":", 1)[1] if ":" in asr_model else None
            if remote_funasr_asr.is_configured() and remote_funasr_asr.requires_remote_vllm(model_id):
                self.stage_message("asr", "Using remote FunASR service")
                self.artifacts.asr_file = remote_funasr_asr.recognize_speech(
                    vocals_file, session, language=source.asr_language, model_id=model_id
                )
            else:
                from .adapters.funasr_asr import recognize_speech, release_model

                try:
                    self.artifacts.asr_file = recognize_speech(
                        vocals_file, session, language=source.asr_language, model_id=model_id
                    )
                finally:
                    release_model()
        else:
            from .adapters.whisper_asr import recognize_speech, release_model
            try:
                self.artifacts.asr_file = recognize_speech(vocals_file, session, language=source.asr_language)
            finally:
                release_model()

        data = _json.loads(self.artifacts.asr_file.read_text(encoding="utf-8"))
        utterances = data["result"]["utterances"]
        word_count = sum(len(u.get("words") or []) for u in utterances)
        self.stage_message(
            "asr",
            f"Recognized {len(utterances)} segments / {word_count} words -> {self.artifacts.asr_file.name}",
        )

    def _asr_fix(self, task: dict) -> None:
        import json as _json
        from .adapters.asr_sentence_fixer import fix_asr_sentences

        session = _require(self.artifacts.session, "session")
        asr_file = _require(self.artifacts.asr_file, "asr_file")
        before = len(_json.loads(asr_file.read_text(encoding="utf-8"))["result"]["utterances"])
        source = get_source_for_task(task)
        do_filter = bool(task.get("filter_fillers"))
        from .adapters.speaker_diarization import get_speaker_timeline

        speaker_timeline = None
        diarization_mode = _task_diarization_mode(task)
        if diarization_mode != "off":
            vocals = _require(self.artifacts.vocals_file, "vocals_file")
            engine_label = "Nemotron-3" if diarization_mode == "nemotron3" else "CAM++"
            self.stage_message("asr_fix", f"正在用 {engine_label} 从原人声区分说话人")

            def check_cancelled() -> None:
                if worker.is_stop_requested(self.task_id):
                    raise PipelineStopped(STOPPED_MESSAGE)

            with self._gpu_stage("asr_fix"):
                speaker_timeline = get_speaker_timeline(
                    vocals, session, mode=diarization_mode, check_cancelled=check_cancelled,
                )
            speakers = {turn.speaker for turn in speaker_timeline.turns if turn.speaker is not None}
            self.stage_message("asr_fix", f"音频分人（{engine_label}）：{len(speakers)} 人，{len(speaker_timeline.turns)} 个发言段")
        self.artifacts.asr_fixed_file = fix_asr_sentences(
            asr_file, session, language=source.asr_language,
            filter_fillers=do_filter,
            merge_short_sentences=task.get("merge_short_sentences") != 0,
            speaker_timeline=speaker_timeline,
            asr_model=task.get("asr_model") or "",
        )
        glossary_id = task.get("translation_glossary")
        if source.target_language == "zh":
            from .adapters.openai_translate import _read_meta, review_task_game
            from .adapters.youtube_assets import _save
            from .game_selection import DECISION_FILE, SUMMARY_FILE, read_game_decision

            decision = read_game_decision(session)
            if not decision or (glossary_id not in (None, "", "auto") and glossary_id != decision["game_id"]):
                meta = _read_meta(session)
                if not meta.get("title") and task.get("title"):
                    meta["title"] = task["title"]
                data = _json.loads(self.artifacts.asr_fixed_file.read_text(encoding="utf-8"))
                settings = database.get_translate_provider_settings(task.get("translate_provider_id"))
                decision, pre = review_task_game(data, meta, source, settings, glossary_id)
                review_summary = session / "metadata" / SUMMARY_FILE
                if pre and pre.summary.strip():
                    _save(review_summary, pre.model_dump_json(indent=2).encode("utf-8"))
                else:
                    review_summary.unlink(missing_ok=True)
                _save(session / "metadata" / DECISION_FILE, _json.dumps(decision, ensure_ascii=False, indent=2).encode("utf-8"))
            glossary_id = decision["game_id"]
            self.stage_message("asr_fix", f"已选择词表 {glossary_id}（{decision.get('source', 'rules')}，{decision.get('confidence', 'low')}）")
            if glossary_id and glossary_id not in {"auto", "none"}:
                from .glossary import GLOSSARY_DIR
                from .glossary_refresh import ensure_glossary_fresh

                # 触发词表每日按需更新，并在任务阶段信息中展示实际更新进度。
                refresh_result = ensure_glossary_fresh(
                    glossary_id,
                    glossary_dir=GLOSSARY_DIR,
                    on_start=lambda gid: self.stage_message("asr_fix", f"正在自动更新 {gid} 术语表..."),
                )
                if refresh_result.status == "updated":
                    self.stage_message(
                        "asr_fix",
                        f"已更新 {glossary_id} 术语表（{refresh_result.terms} 项译名、{refresh_result.effects} 条效果）",
                    )
                elif refresh_result.status == "failed":
                    self.stage_message("asr_fix", f"{glossary_id} 术语表自动更新失败，已沿用现有词库")
        if source.name == "youtube" and source.asr_language == "en":
            from .adapters.youtube_assets import CAPTION, apply_caption_corrections

            if (session / CAPTION).is_file():
                corrected = apply_caption_corrections(
                    self.artifacts.asr_fixed_file, session,
                    glossary_id, task.get("translation_terms") or "",
                )
                self.stage_message("asr_fix", f"原版英文字幕校对了 {corrected} 个转录词")
        if source.asr_language == "en" and source.target_language == "zh":
            from .adapters.game_term_correction import apply_game_term_corrections
            from .adapters.openai_translate import resolve_game_term_candidates

            def resolve_terms(cases):
                settings = database.get_translate_provider_settings(task.get("translate_provider_id"))
                return resolve_game_term_candidates(cases, settings)

            corrected, review = apply_game_term_corrections(
                self.artifacts.asr_fixed_file, session,
                glossary_id, task.get("translation_terms") or "",
                title=task.get("title") or "", use_captions=source.name == "youtube", resolve=resolve_terms,
            )
            if corrected or review:
                self.stage_message("asr_fix", f"游戏专名校对了 {corrected} 处，{review} 处待核对")
        sentences = _json.loads(self.artifacts.asr_fixed_file.read_text(encoding="utf-8"))["result"]["utterances"]
        filter_tag = " +fillers-filtered" if do_filter else ""
        self.stage_message(
            "asr_fix",
            f"Re-segmented {before} -> {len(sentences)} sentences{filter_tag} -> {self.artifacts.asr_fixed_file.name}",
        )

    def _translate(self, task: dict) -> None:
        import json as _json
        from .adapters.openai_translate import translate_asr

        session = _require(self.artifacts.session, "session")
        asr_file = _require(self.artifacts.asr_fixed_file, "asr_fixed_file")
        provider_id = task.get("translate_provider_id")
        settings = database.get_translate_provider_settings(provider_id)
        settings["translate_mode"] = task.get("translate_mode") or "sentence"
        settings["translation_glossary"] = task.get("translation_glossary") or "auto"
        settings["translation_terms"] = task.get("translation_terms") or ""
        settings["glossary_title"] = task.get("title") or ""
        settings["validation_enabled"] = "true" if task.get("validate_translation") else ""
        source = get_source_for_task(task)
        validation_tag = " +validation" if task.get("validate_translation") else ""
        self.stage_message(
            "translate",
            f"Using model {settings['model']} at {settings['base_url']} ({source.asr_language}->{source.target_language}) [mode={settings['translate_mode']}{validation_tag}])",
        )
        self.artifacts.translation_file = translate_asr(
            asr_file, session, settings, source,
            progress_callback=lambda p, m: self.stage_progress("translate", p, m),
        )
        items = _json.loads(self.artifacts.translation_file.read_text(encoding="utf-8"))["translation"]
        self.stage_message(
            "translate",
            f"Translated {len(items)} sentences -> {self.artifacts.translation_file.name}",
        )

        # For localdir tasks, copy SRT subtitle back to the source video directory
        if is_localdir_url(task["url"]):
            import shutil
            from .youtube import localdir_source_path
            try:
                src_path = Path(localdir_source_path(task["url"]))
                if src_path.is_file():
                    srt_file = session / "metadata" / f"subtitles.{source.target_language}.srt"
                    if srt_file.exists():
                        target_srt = src_path.with_suffix(".srt")
                        shutil.copy2(srt_file, target_srt)
                        self.stage_message("translate", f"SRT copied to {target_srt}")
            except Exception as exc:
                self.stage_message("translate", f"Warning: failed to copy SRT to source dir: {exc}")

    def _split_audio(self, task: dict) -> None:
        from .adapters.audio import split_audio_by_translation
        from .adapters.ffmpeg import normalize_dubbing_enhance_mode

        session = _require(self.artifacts.session, "session")
        vocals_file = _require(self.artifacts.vocals_file, "vocals_file")
        translation_file = _require(self.artifacts.translation_file, "translation_file")
        enhance_dubbing_audio = normalize_dubbing_enhance_mode(task.get("enhance_dubbing_audio"))
        from .adapters.speaker_diarization import read_speaker_timeline

        speaker_timeline = None
        if _task_diarization_mode(task) != "off":
            from .adapters.openai_translate import restore_translation_speakers

            speaker_timeline = read_speaker_timeline(session)
            if speaker_timeline is None:
                raise ValueError("缺少音频分人结果，请从句子划分阶段重跑。")
            asr_fixed = _require(self.artifacts.asr_fixed_file, "asr_fixed_file")
            restored = restore_translation_speakers(asr_fixed, translation_file)
            if restored:
                self.stage_message("split_audio", f"已从现有分句补回 {restored} 条说话人标记")
        self.artifacts.vocals_dir = split_audio_by_translation(
            vocals_file,
            translation_file,
            session,
            enhance_dubbing_audio=enhance_dubbing_audio,
            speaker_timeline=speaker_timeline,
        )
        polish_tag = "" if enhance_dubbing_audio == "off" else f" (+pre-polish:{enhance_dubbing_audio})"
        self.stage_message("split_audio", f"Created vocal reference segments{polish_tag}")

    def _tts(self, task: dict) -> None:
        from .adapters._emotion_recognition import EMOTION_ENGINE_LABELS, normalize_emotion_engine
        from .adapters.breeze_tts import BREEZE_SENTENCE_MODE, BREEZE_TTS_MODE, is_breeze_mode
        from .adapters.cosyvoice3_tts import COSYVOICE3_EMOTION_MODE, is_cosyvoice3_mode
        from .adapters.drama3_tts import DRAMA3_EMOTION_MODE, is_drama3_mode
        from .adapters.indextts import INDEXTTS_SOURCE_MODE, is_indextts_mode
        from .adapters.qwen3_tts import is_qwen3_tts_mode
        from .adapters.voxcpm import VOXCPM_EMOTION_MODE, is_voxcpm_emotion_mode

        session = _require(self.artifacts.session, "session")
        translation_file = _require(self.artifacts.translation_file, "translation_file")
        vocals_dir = _require(self.artifacts.vocals_dir, "vocals_dir")
        source = get_source_for_task(task)
        tts_mode = task.get("tts_mode")
        text_normalize = bool(task.get("tts_text_normalize"))

        def check_cancelled() -> None:
            if worker.is_stop_requested(self.task_id):
                raise PipelineStopped(STOPPED_MESSAGE)

        per_speaker = _task_diarization_mode(task) != "off"
        if tts_mode in {
            BREEZE_TTS_MODE,
            INDEXTTS_SOURCE_MODE,
            VOXCPM_EMOTION_MODE,
            DRAMA3_EMOTION_MODE,
            COSYVOICE3_EMOTION_MODE,
        }:
            import json

            items = json.loads(translation_file.read_text(encoding="utf-8"))["translation"]
            if any(not str(row.get("speaker", "")).startswith(("spk-", "unknown-")) for row in items):
                raise ValueError("原视频音色模式需要原声分人结果，请从句子划分阶段重跑。")

        emotion_engine = normalize_emotion_engine(task.get("breeze_emotion_engine"))
        emotion_label = EMOTION_ENGINE_LABELS.get(emotion_engine, emotion_engine)

        if is_breeze_mode(tts_mode):
            from .adapters.breeze_tts import generate_tts as generate_breeze

            voice_mode = ("逐句原声 + 标准普通话" if tts_mode == BREEZE_SENTENCE_MODE
                          else f"固定原声音色，逐句识别情绪（{emotion_label}）")
            self.stage_message("tts", f"使用 Breeze TTS 2：{voice_mode}")
            self.artifacts.tts_dir = generate_breeze(
                translation_file, vocals_dir, session, target_language=source.target_language,
                speaker_diarization=per_speaker, text_normalize=text_normalize, mode=tts_mode,
                emotion_engine=emotion_engine,
                progress_callback=lambda progress, message: self.stage_progress("tts", progress, message),
                check_cancelled=check_cancelled,
            )
        elif is_drama3_mode(tts_mode):
            from .adapters.drama3_tts import generate_tts as generate_drama3

            self.stage_message("tts", f"使用 Fish Drama-3：固定原声音色，逐句识别情绪（{emotion_label}）")
            self.artifacts.tts_dir = generate_drama3(
                translation_file, vocals_dir, session, target_language=source.target_language,
                speaker_diarization=per_speaker, text_normalize=text_normalize,
                emotion_engine=emotion_engine,
                long_reference=bool(task.get("drama3_long_reference")),
                progress_callback=lambda progress, message: self.stage_progress("tts", progress, message),
                check_cancelled=check_cancelled,
            )
        elif is_cosyvoice3_mode(tts_mode):
            from .adapters.cosyvoice3_tts import generate_tts as generate_cosyvoice3

            self.stage_message("tts", f"使用 Fun-CosyVoice3：固定原声音色，逐句识别情绪（{emotion_label}）")
            self.artifacts.tts_dir = generate_cosyvoice3(
                translation_file, vocals_dir, session, target_language=source.target_language,
                speaker_diarization=per_speaker, text_normalize=text_normalize,
                emotion_engine=emotion_engine,
                progress_callback=lambda progress, message: self.stage_progress("tts", progress, message),
                check_cancelled=check_cancelled,
            )
        elif is_indextts_mode(tts_mode):
            from .adapters.indextts import generate_tts as generate_indextts

            source_voice = tts_mode == INDEXTTS_SOURCE_MODE
            voice_mode = "使用原视频音色" if source_voice else ("按说话人选预设音色" if per_speaker else "全片使用同一固定音色")
            self.stage_message("tts", f"Using IndexTTS 2.5 (target={source.target_language})，{voice_mode}")
            self.artifacts.tts_dir = generate_indextts(
                translation_file, vocals_dir, session, target_language=source.target_language,
                speaker_diarization=per_speaker, source_voice=source_voice,
                text_normalize=text_normalize,
                progress_callback=lambda progress, message: self.stage_progress("tts", progress, message),
                check_cancelled=check_cancelled,
            )
        elif is_qwen3_tts_mode(tts_mode):
            from .adapters.qwen3_tts import generate_tts as generate_qwen3_tts, release_model as release_qwen3_tts

            self.stage_message("tts", f"Using Qwen3-TTS ({tts_mode}, target={source.target_language})")
            try:
                self.artifacts.tts_dir = generate_qwen3_tts(
                    translation_file,
                    vocals_dir,
                    session,
                    tts_mode=tts_mode,
                    target_language=source.target_language,
                    short_ref_window=task.get("tts_short_ref_window") != 0,
                    text_normalize=text_normalize,
                    progress_callback=lambda progress, message: self.stage_progress("tts", progress, message),
                )
            finally:
                release_qwen3_tts()
        else:
            from .adapters.voxcpm import generate_tts, release_model

            short_ref_window = task.get("tts_short_ref_window") != 0
            if is_voxcpm_emotion_mode(tts_mode):
                self.stage_message("tts", f"使用 VoxCPM2：固定原声音色，逐句识别情绪（{emotion_label}）")
            try:
                self.artifacts.tts_dir = generate_tts(
                    translation_file,
                    vocals_dir,
                    session,
                    tts_mode=tts_mode,
                    short_ref_window=short_ref_window,
                    text_normalize=text_normalize,
                    target_language=source.target_language,
                    speaker_diarization=per_speaker,
                    emotion_engine=emotion_engine,
                    progress_callback=lambda progress, message: self.stage_progress("tts", progress, message),
                    check_cancelled=check_cancelled,
                )
            finally:
                release_model()
        wav_count = len(list(self.artifacts.tts_dir.glob("*.wav")))
        self.stage_message("tts", f"Generated {wav_count} TTS clips -> {self.artifacts.tts_dir}")

    def _merge_audio(self, _: dict) -> None:
        from .adapters.audio import merge_tts_audio

        session = _require(self.artifacts.session, "session")
        translation_file = _require(self.artifacts.translation_file, "translation_file")
        tts_dir = _require(self.artifacts.tts_dir, "tts_dir")
        video_file = _require(self.artifacts.video_file, "video_file")
        dubbing, timings = merge_tts_audio(
            translation_file, tts_dir, session, video_file=video_file,
            progress_callback=lambda progress, message: self.stage_progress("merge_audio", progress, message),
        )
        self.artifacts.dubbing_file = dubbing
        self.artifacts.timings_file = timings
        self.stage_message("merge_audio", f"Dubbing -> {dubbing.name}, timings -> {timings.name}")

    def _merge_video(self, task: dict) -> None:
        from .adapters.ffmpeg import merge_video, normalize_dubbing_enhance_mode
        from .adapters.video_encoding import DEFAULT_VIDEO_ENCODER

        session = _require(self.artifacts.session, "session")
        video_file = _require(self.artifacts.video_file, "video_file")
        dubbing_file = _require(self.artifacts.dubbing_file, "dubbing_file")
        bgm_file = _require(self.artifacts.bgm_file, "bgm_file")
        timings_file = _require(self.artifacts.timings_file, "timings_file")
        add_subtitles = task.get("add_subtitles") != 0
        enhance_dubbing_audio = normalize_dubbing_enhance_mode(task.get("enhance_dubbing_audio"))
        self.artifacts.final_video = merge_video(
            video_file,
            dubbing_file,
            bgm_file,
            timings_file,
            session,
            add_subtitles=add_subtitles,
            enhance_dubbing_audio=enhance_dubbing_audio,
            video_encoder=task.get("video_encoder") or DEFAULT_VIDEO_ENCODER,
            log=lambda message: self.log(f"[merge_video] {message}"),
        )
        size_mb = self.artifacts.final_video.stat().st_size / (1024 * 1024)
        polish_tag = "" if enhance_dubbing_audio == "off" else f" +audio-polish:{enhance_dubbing_audio}"
        self.stage_message("merge_video", f"Final video: {self.artifacts.final_video} ({size_mb:.1f} MB{polish_tag})")


def run_task(task_id: str) -> None:
    PipelineRunner(task_id).run()


def run_task_single_stage(task_id: str, stage_name: str) -> None:
    PipelineRunner(task_id).run_single_stage(stage_name)
