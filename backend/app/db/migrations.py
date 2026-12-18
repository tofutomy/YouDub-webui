"""Schema initialization and migrations."""

from __future__ import annotations

import json
from pathlib import Path

from ..adapters._emotion_recognition import DEFAULT_EMOTION_ENGINE
from ..adapters.ffmpeg import source_duration_seconds
from ..adapters.video_encoding import DEFAULT_VIDEO_ENCODER

from ..config import openai_defaults, ytdlp_defaults
from ..stages import STAGES
from .connection import connect, now_iso
from .translate_providers import _sync_openai_settings_from_default_provider


def init_db() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tasks (
              id TEXT PRIMARY KEY,
              url TEXT NOT NULL,
              title TEXT,
              status TEXT NOT NULL,
              current_stage TEXT,
              session_path TEXT,
              final_video_path TEXT,
              error_message TEXT,
              created_at TEXT NOT NULL,
              started_at TEXT,
              completed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS task_stages (
              task_id TEXT NOT NULL,
              name TEXT NOT NULL,
              label TEXT NOT NULL,
              status TEXT NOT NULL,
              progress INTEGER,
              started_at TEXT,
              completed_at TEXT,
              last_message TEXT,
              error_message TEXT,
              PRIMARY KEY (task_id, name),
              FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS settings (
              key TEXT PRIMARY KEY,
              value TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS translate_providers (
              id TEXT PRIMARY KEY,
              name TEXT NOT NULL,
              base_url TEXT NOT NULL DEFAULT '',
              api_key TEXT NOT NULL DEFAULT '',
              model TEXT NOT NULL DEFAULT '',
              is_default INTEGER NOT NULL DEFAULT 0,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );
            """
        )
        # Cache defaults once — used by both the provider seed and settings seed.
        defaults = openai_defaults()
        # Seed default provider from .env only when the table is empty (first run).
        provider_count = conn.execute("SELECT COUNT(*) AS cnt FROM translate_providers").fetchone()["cnt"]
        if provider_count == 0:
            now = now_iso()
            conn.execute(
                """
                INSERT INTO translate_providers (id, name, base_url, api_key, model, is_default, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                ("default", "Default", defaults["base_url"], defaults["api_key"], defaults["model"], now, now),
            )
        # Keep openai.* settings in sync with the default provider for backward compat.
        _sync_openai_settings_from_default_provider(conn)
        # Seed translate_concurrency from .env only if it doesn't exist yet.
        conn.execute(
            """
            INSERT INTO settings (key, value, updated_at)
            VALUES ('openai.translate_concurrency', ?, ?)
            ON CONFLICT(key) DO NOTHING
            """,
            (defaults["translate_concurrency"], now_iso()),
        )
        for key, value in ytdlp_defaults().items():
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (f"ytdlp.{key}", value, now_iso()),
            )
        task_columns = {row["name"] for row in conn.execute("PRAGMA table_info(tasks)").fetchall()}
        if "storage_workdir" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN storage_workdir TEXT")
        if "firefox_profile" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN firefox_profile TEXT")
        if "title" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN title TEXT")
        if "duration_seconds" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN duration_seconds REAL")
        if "asr_language" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN asr_language TEXT")
        if "target_language" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN target_language TEXT")
        if "add_subtitles" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN add_subtitles INTEGER DEFAULT 1")
        if "video_encoder" not in task_columns:
            conn.execute(f"ALTER TABLE tasks ADD COLUMN video_encoder TEXT NOT NULL DEFAULT '{DEFAULT_VIDEO_ENCODER}'")
        if "enhance_dubbing_audio" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN enhance_dubbing_audio TEXT DEFAULT 'standard'")
        # 迁移旧版整型/空值配音润色开关为档位字符串（0 -> off, 1/NULL -> standard, 2 -> strong）
        conn.execute(
            """
            UPDATE tasks
            SET enhance_dubbing_audio = CASE
              WHEN enhance_dubbing_audio = 0 THEN 'off'
              WHEN enhance_dubbing_audio = 2 THEN 'strong'
              ELSE 'standard'
            END
            WHERE enhance_dubbing_audio IS NULL OR typeof(enhance_dubbing_audio) = 'integer'
            """
        )
        if "asr_model" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN asr_model TEXT")
        if "stop_requested" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN stop_requested INTEGER DEFAULT 0")
        if "translate_mode" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN translate_mode TEXT")
        if "validate_translation" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN validate_translation INTEGER DEFAULT 0")
        if "tts_mode" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN tts_mode TEXT")
        if "translation_glossary" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN translation_glossary TEXT")
        if "translation_terms" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN translation_terms TEXT")
        if "translate_provider_id" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN translate_provider_id TEXT")
        if "stop_after_translate" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN stop_after_translate INTEGER DEFAULT 0")
        if "demucs_model" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN demucs_model TEXT")
        if "demucs_shifts" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN demucs_shifts INTEGER DEFAULT 1")
        if "filter_fillers" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN filter_fillers INTEGER DEFAULT 0")
        if "merge_short_sentences" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN merge_short_sentences INTEGER NOT NULL DEFAULT 1")
        if "speaker_diarization" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN speaker_diarization TEXT NOT NULL DEFAULT 'off'")
        # 兼容旧版布尔/整型开关（0 -> off, 1 -> campplus, 2 -> nemotron3）迁移为引擎字符串
        conn.execute(
            """
            UPDATE tasks
            SET speaker_diarization = CASE
              WHEN speaker_diarization = 1 THEN 'campplus'
              WHEN speaker_diarization = 2 THEN 'nemotron3'
              ELSE 'off'
            END
            WHERE speaker_diarization IS NULL OR typeof(speaker_diarization) = 'integer'
            """
        )
        if "drama3_long_reference" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN drama3_long_reference INTEGER NOT NULL DEFAULT 0")
        if "tts_short_ref_window" not in task_columns:
            # 短句参考音频扩窗默认开启，用于稳住短参考句的音色一致性
            conn.execute("ALTER TABLE tasks ADD COLUMN tts_short_ref_window INTEGER NOT NULL DEFAULT 1")
        if "tts_text_normalize" not in task_columns:
            # TTS 词条口语化前置规范化默认关闭（主要面向游戏数值/词条场景）
            conn.execute("ALTER TABLE tasks ADD COLUMN tts_text_normalize INTEGER NOT NULL DEFAULT 0")
        if "breeze_emotion_engine" not in task_columns:
            # 旧任务没有引擎字段时使用当前默认引擎。
            conn.execute(
                "ALTER TABLE tasks ADD COLUMN breeze_emotion_engine TEXT NOT NULL "
                f"DEFAULT '{DEFAULT_EMOTION_ENGINE}'"
            )
        stage_columns = {row["name"] for row in conn.execute("PRAGMA table_info(task_stages)").fetchall()}
        if "progress" not in stage_columns:
            conn.execute("ALTER TABLE task_stages ADD COLUMN progress INTEGER")
        if "updated_at" not in task_columns:
            conn.execute("ALTER TABLE tasks ADD COLUMN updated_at TEXT")
            # 旧任务用已记录的最后一次任务或阶段活动作为初始更新时间。
            conn.execute(
                """
                UPDATE tasks SET updated_at = MAX(
                    created_at,
                    COALESCE(started_at, created_at),
                    COALESCE(completed_at, created_at),
                    COALESCE((
                        SELECT MAX(COALESCE(completed_at, started_at))
                        FROM task_stages WHERE task_id = tasks.id
                    ), created_at)
                )
                """
            )


def backfill_task_metadata() -> None:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, session_path, duration_seconds FROM tasks WHERE session_path IS NOT NULL "
            "AND (title IS NULL OR title = '' OR duration_seconds IS NULL)"
        ).fetchall()
    for row in rows:
        session = Path(row["session_path"])
        try:
            info = json.loads((session / "metadata" / "ytdlp_info.json").read_text(encoding="utf-8"))
        except (ValueError, OSError):
            info = {}
        if not isinstance(info, dict):
            info = {}
        title = info.get("title")
        title = title.strip() if isinstance(title, str) else None
        duration = row["duration_seconds"]
        if duration is None:
            duration = source_duration_seconds(session, info.get("duration"))
        if duration is not None or title:
            with connect() as conn:
                conn.execute(
                    "UPDATE tasks SET title = COALESCE(NULLIF(title, ''), ?), "
                    "duration_seconds = COALESCE(duration_seconds, ?) WHERE id = ? AND session_path = ?",
                    (title, duration, row["id"], row["session_path"]),
                )


backfill_titles_from_metadata = backfill_task_metadata
