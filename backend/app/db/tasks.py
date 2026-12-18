"""Task and task_stages CRUD operations."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from ..adapters.breeze_tts import DEFAULT_BREEZE_EMOTION_ENGINE, normalize_breeze_emotion_engine
from ..adapters.ffmpeg import DEFAULT_DUBBING_ENHANCE_MODE, normalize_dubbing_enhance_mode
from ..adapters.speaker_diarization import DEFAULT_SPEAKER_DIARIZATION_MODE, normalize_speaker_diarization_mode
from ..adapters.video_encoding import DEFAULT_VIDEO_ENCODER, VideoEncoder
from ..config import LOG_DIR
from ..languages import clean_language, normalize_language_pair
from ..stages import STAGES
from ..youtube import local_upload_direction, localdir_direction
from .connection import ACTIVE_STATUSES, connect, now_iso


def fail_stale_active_tasks() -> None:
    message = "Backend restarted before the task completed."
    completed_at = now_iso()
    updated_at = now_iso(timespec="microseconds")
    with connect() as conn:
        active_tasks = conn.execute(
            f"SELECT id, current_stage FROM tasks WHERE status IN ({','.join('?' for _ in ACTIVE_STATUSES)})",
            ACTIVE_STATUSES,
        ).fetchall()
        for task in active_tasks:
            conn.execute(
                """
                UPDATE tasks
                SET status = 'failed', error_message = ?, completed_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (message, completed_at, updated_at, task["id"]),
            )
            if task["current_stage"]:
                conn.execute(
                    """
                    UPDATE task_stages
                    SET status = 'failed', error_message = ?, completed_at = ?
                    WHERE task_id = ? AND name = ? AND status IN ('pending', 'running')
                    """,
                    (message, completed_at, task["id"], task["current_stage"]),
                )


def create_task(
    url: str,
    task_id: str | None = None,
    asr_language: str | None = None,
    target_language: str | None = None,
    add_subtitles: bool = True,
    enhance_dubbing_audio: bool | str | int | None = DEFAULT_DUBBING_ENHANCE_MODE,
    asr_model: str | None = None,
    translate_mode: str | None = None,
    validate_translation: bool = False,
    tts_mode: str | None = None,
    translate_provider_id: str | None = None,
    stop_after_translate: bool = False,
    filter_fillers: bool = False,
    demucs_model: str | None = None,
    demucs_shifts: int = 1,
    storage_workdir: str | None = None,
    firefox_profile: str | None = None,
    translation_glossary: str | None = None,
    translation_terms: str | None = None,
    merge_short_sentences: bool = True,
    speaker_diarization: bool | str | int | None = DEFAULT_SPEAKER_DIARIZATION_MODE,
    tts_short_ref_window: bool = True,
    tts_text_normalize: bool = False,
    breeze_emotion_engine: str | None = DEFAULT_BREEZE_EMOTION_ENGINE,
    video_encoder: VideoEncoder = DEFAULT_VIDEO_ENCODER,
    drama3_long_reference: bool = False,
) -> str:
    new_id = task_id or str(uuid.uuid4())
    created_at = now_iso()
    enhance_mode = normalize_dubbing_enhance_mode(enhance_dubbing_audio)
    diarization_mode = normalize_speaker_diarization_mode(speaker_diarization)
    emotion_engine = normalize_breeze_emotion_engine(breeze_emotion_engine)
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO tasks (id, url, status, current_stage, created_at, asr_language, target_language, add_subtitles, enhance_dubbing_audio, asr_model, translate_mode, validate_translation, tts_mode, translate_provider_id, stop_after_translate, filter_fillers, demucs_model, demucs_shifts, storage_workdir, firefox_profile, translation_glossary, translation_terms, merge_short_sentences, tts_short_ref_window, tts_text_normalize, breeze_emotion_engine, speaker_diarization, updated_at, video_encoder, drama3_long_reference)
            VALUES (?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (new_id, url, STAGES[0].name, created_at, asr_language, target_language, int(add_subtitles), enhance_mode, asr_model, translate_mode, int(validate_translation), tts_mode, translate_provider_id, int(stop_after_translate), int(filter_fillers), demucs_model, demucs_shifts, storage_workdir, firefox_profile, translation_glossary, translation_terms, int(merge_short_sentences), int(tts_short_ref_window), int(tts_text_normalize), emotion_engine, diarization_mode, now_iso(timespec="microseconds"), video_encoder, int(drama3_long_reference)),
        )
        conn.executemany(
            """
            INSERT INTO task_stages (task_id, name, label, status)
            VALUES (?, ?, ?, 'pending')
            """,
            [(new_id, stage.name, stage.label) for stage in STAGES],
        )
    return new_id


def find_task_by_video_id(video_id: str) -> str | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT id FROM tasks WHERE storage_workdir IS NULL AND (id = ? OR url LIKE ?) "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (video_id, f"%{video_id}%"),
        ).fetchone()
    return row["id"] if row else None


def has_active_task() -> bool:
    with connect() as conn:
        row = conn.execute(
            f"SELECT 1 FROM tasks WHERE status IN ({','.join('?' for _ in ACTIVE_STATUSES)}) LIMIT 1",
            ACTIVE_STATUSES,
        ).fetchone()
    return row is not None


def latest_task_id() -> str | None:
    with connect() as conn:
        row = conn.execute("SELECT id FROM tasks ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchone()
    return row["id"] if row else None


_TASK_SORTS = {
    "newest": "created_at DESC, rowid DESC",
    "updated": "updated_at DESC, created_at DESC, rowid DESC",
    "oldest": "created_at ASC, rowid ASC",
    "longest": "duration_seconds DESC NULLS LAST, created_at DESC, rowid DESC",
    "shortest": "duration_seconds ASC NULLS LAST, created_at DESC, rowid DESC",
    "finished": "completed_at DESC, created_at DESC, rowid DESC",
    "title": "COALESCE(NULLIF(title, ''), url) COLLATE NOCASE, created_at DESC, rowid DESC",
}


def _history_direction(asr: str | None, target: str | None, url: str) -> str | None:
    try:
        fallback = None
        if not clean_language(asr) and not clean_language(target):
            fallback = local_upload_direction(url) or localdir_direction(url)
        return "-".join(normalize_language_pair(asr, target, fallback_direction=fallback))
    except ValueError:
        return None


def task_history_page(
    limit: int, offset: int, *, q: str = "", status: str = "", stage: str = "",
    sort: str = "newest", direction: str = "",
) -> dict[str, Any]:
    conditions = []
    params = []
    if q.strip():
        conditions.append("(" + " OR ".join(
            f"instr(lower({column}), lower(?)) > 0" for column in ("title", "url", "id")
        ) + ")")
        params.extend([q.strip()] * 3)
    if status:
        conditions.append("status = ?")
        params.append(status)
    if stage:
        conditions.append("current_stage = ?")
        params.append(stage)
    if direction:
        conditions.append("history_direction(asr_language, target_language, url) = ?")
        params.append(direction)
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    order = _TASK_SORTS[sort]
    with connect() as conn:
        conn.create_function("history_direction", 3, _history_direction, deterministic=True)
        conn.execute("BEGIN")
        total = conn.execute("SELECT COUNT(*) FROM tasks" + where, params).fetchone()[0]
        active = conn.execute(
            f"SELECT COUNT(*) FROM tasks WHERE status IN ({','.join('?' for _ in ACTIVE_STATUSES)})",
            ACTIVE_STATUSES,
        ).fetchone()[0]
        rows = conn.execute(
            "SELECT id, url, title, duration_seconds, status, current_stage, final_video_path, error_message, "
            "history_direction(asr_language, target_language, url) AS direction, "
            "created_at, started_at, completed_at, COALESCE(updated_at, created_at) AS updated_at "
            f"FROM tasks{where} ORDER BY {order} LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
    return {"tasks": [dict(row) for row in rows], "total": total, "active_total": active}


def list_tasks(limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    return task_history_page(limit, offset)["tasks"]


def count_tasks() -> int:
    with connect() as conn:
        row = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()
    return row[0] if row else 0


def _stage_order_case_sql() -> str:
    """Build the ``CASE name WHEN ... THEN <n>`` clause from ``STAGES``.

    Keeps the ordering in sync with ``stages.STAGES`` so adding a stage
    doesn't require touching this SQL.
    """
    whens = " ".join(
        f"WHEN '{stage.name}' THEN {i + 1}" for i, stage in enumerate(STAGES)
    )
    return f"CASE name {whens} ELSE 99 END"


def get_task(task_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        task = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not task:
            return None
        stages = conn.execute(
            f"""
            SELECT * FROM task_stages
            WHERE task_id = ?
            ORDER BY {_stage_order_case_sql()}
            """,
            (task_id,),
        ).fetchall()
    result = dict(task)
    result["enhance_dubbing_audio"] = normalize_dubbing_enhance_mode(result.get("enhance_dubbing_audio"))
    result["breeze_emotion_engine"] = normalize_breeze_emotion_engine(result.get("breeze_emotion_engine"))
    result["stages"] = [dict(stage) for stage in stages]
    return result


def get_current_task() -> dict[str, Any] | None:
    task_id = latest_task_id()
    return get_task(task_id) if task_id else None


def delete_task(task_id: str) -> bool:
    with connect() as conn:
        cursor = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        conn.execute("DELETE FROM task_stages WHERE task_id = ?", (task_id,))
        return cursor.rowcount > 0


def reset_failed_for_resume(task_id: str) -> None:
    with connect() as conn:
        conn.execute(
            """
            UPDATE task_stages
            SET status = 'pending', started_at = NULL, completed_at = NULL,
                progress = NULL, last_message = NULL, error_message = NULL
            WHERE task_id = ? AND status IN ('failed', 'running')
            """,
            (task_id,),
        )
        conn.execute(
            """
            UPDATE tasks
            SET status = 'queued', error_message = NULL, completed_at = NULL,
                started_at = NULL, stop_requested = 0, updated_at = ?
            WHERE id = ?
            """,
            (now_iso(timespec="microseconds"), task_id),
        )


def reset_stage_for_rerun(task_id: str, stage_name: str) -> None:
    """Reset the given stage and all subsequent stages to pending."""
    from ..stages import STAGE_NAMES

    if stage_name not in STAGE_NAMES:
        raise ValueError(f"Unknown stage: {stage_name}")
    start_index = STAGE_NAMES.index(stage_name)
    stages_to_reset = STAGE_NAMES[start_index:]
    with connect() as conn:
        placeholders = ",".join("?" for _ in stages_to_reset)
        conn.execute(
            f"""
            UPDATE task_stages
            SET status = 'pending', started_at = NULL, completed_at = NULL,
                progress = NULL, last_message = NULL, error_message = NULL
            WHERE task_id = ? AND name IN ({placeholders})
            """,
            [task_id, *stages_to_reset],
        )
        conn.execute(
            """
            UPDATE tasks
            SET status = 'queued', error_message = NULL, completed_at = NULL,
                started_at = NULL, stop_requested = 0, current_stage = ?, updated_at = ?
            WHERE id = ?
            """,
            (stage_name, now_iso(timespec="microseconds"), task_id),
        )


def reset_single_stage_for_rerun(task_id: str, stage_name: str) -> None:
    """Reset only the given stage to pending, without affecting other stages or task status."""
    from ..stages import STAGE_NAMES

    if stage_name not in STAGE_NAMES:
        raise ValueError(f"Unknown stage: {stage_name}")
    with connect() as conn:
        conn.execute(
            """
            UPDATE task_stages
            SET status = 'pending', started_at = NULL, completed_at = NULL,
                progress = NULL, last_message = NULL, error_message = NULL
            WHERE task_id = ? AND name = ?
            """,
            (task_id, stage_name),
        )
        conn.execute(
            """
            UPDATE tasks
            SET status = 'queued', current_stage = ?, stop_requested = 0, updated_at = ?
            WHERE id = ?
            """,
            (stage_name, now_iso(timespec="microseconds"), task_id),
        )


# Whitelist of columns that may be written via update_task / update_stage.
# Prevents accidental injection of untrusted keys into the dynamic SQL.
_TASK_WRITABLE_FIELDS = frozenset({
    "url", "title", "duration_seconds", "status", "current_stage", "session_path", "final_video_path",
    "error_message", "started_at", "completed_at", "asr_language", "target_language",
    "add_subtitles", "video_encoder", "enhance_dubbing_audio", "asr_model", "stop_requested", "translate_mode",
    "validate_translation", "tts_mode", "tts_short_ref_window", "tts_text_normalize", "breeze_emotion_engine", "translate_provider_id", "translation_glossary", "translation_terms",
    "stop_after_translate", "filter_fillers", "merge_short_sentences", "speaker_diarization", "demucs_model", "demucs_shifts",
    "drama3_long_reference",
})
_STAGE_WRITABLE_FIELDS = frozenset({
    "label", "status", "progress", "started_at", "completed_at",
    "last_message", "error_message",
})


def update_task(task_id: str, **fields: Any) -> None:
    if not fields:
        return
    unknown = set(fields) - _TASK_WRITABLE_FIELDS
    if unknown:
        raise ValueError(f"Unknown task fields: {sorted(unknown)}")
    if "enhance_dubbing_audio" in fields:
        fields = dict(fields)
        fields["enhance_dubbing_audio"] = normalize_dubbing_enhance_mode(fields["enhance_dubbing_audio"])
    if "speaker_diarization" in fields:
        fields = dict(fields)
        fields["speaker_diarization"] = normalize_speaker_diarization_mode(fields["speaker_diarization"])
    if "breeze_emotion_engine" in fields:
        fields = dict(fields)
        fields["breeze_emotion_engine"] = normalize_breeze_emotion_engine(fields["breeze_emotion_engine"])
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with connect() as conn:
        conn.execute(f"UPDATE tasks SET {assignments}, updated_at = ? WHERE id = ?",
                     (*fields.values(), now_iso(timespec="microseconds"), task_id))


def update_stage(task_id: str, name: str, **fields: Any) -> None:
    if not fields:
        return
    unknown = set(fields) - _STAGE_WRITABLE_FIELDS
    if unknown:
        raise ValueError(f"Unknown stage fields: {sorted(unknown)}")
    assignments = ", ".join(f"{key} = ?" for key in fields)
    values = list(fields.values()) + [task_id, name]
    with connect() as conn:
        stage = conn.execute(f"UPDATE task_stages SET {assignments} WHERE task_id = ? AND name = ?", values)
        if stage.rowcount:
            conn.execute("UPDATE tasks SET updated_at = ? WHERE id = ?",
                         (now_iso(timespec="microseconds"), task_id))


def log_path(task_id: str) -> Path:
    return LOG_DIR / f"{task_id}.log"
