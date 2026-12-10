"""Runtime settings endpoints (OpenAI / yt-dlp / FunASR)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import database
from ..adapters.openai_translate import list_models as list_openai_models
from ..schemas import (
    FunasrSettingsUpdate,
    OpenAIModelsRequest,
    OpenAISettingsUpdate,
    YtdlpSettingsUpdate,
)
from ._common import (
    mask_secret,
    normalize_funasr_use_vllm,
    normalize_proxy_port,
    normalize_translate_concurrency,
)

router = APIRouter(prefix="/api/settings", tags=["settings"])


@router.get("/openai")
def get_openai_settings() -> dict:
    settings = database.get_openai_settings()
    return {
        "base_url": settings["base_url"],
        "api_key": mask_secret(settings["api_key"]),
        "has_api_key": bool(settings["api_key"]),
        "model": settings["model"],
        "translate_concurrency": settings["translate_concurrency"],
    }


@router.post("/openai")
def save_openai_settings(payload: OpenAISettingsUpdate) -> dict:
    database.save_openai_settings(
        payload.base_url,
        payload.api_key,
        payload.model,
        normalize_translate_concurrency(payload.translate_concurrency),
        clear_api_key=payload.clear_api_key,
    )
    return get_openai_settings()


@router.post("/openai/models")
def get_openai_models(payload: OpenAIModelsRequest) -> dict:
    settings = database.get_openai_settings()
    base_url = payload.base_url.strip() or settings["base_url"]
    api_key = payload.api_key.strip() or settings["api_key"]
    try:
        models = list_openai_models(base_url=base_url, api_key=api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch models: {exc}") from exc
    return {"models": models}


@router.get("/ytdlp")
def get_ytdlp_settings() -> dict:
    return database.get_ytdlp_settings()


@router.post("/ytdlp")
def save_ytdlp_settings(payload: YtdlpSettingsUpdate) -> dict:
    database.save_ytdlp_settings(normalize_proxy_port(payload.proxy_port))
    return get_ytdlp_settings()


@router.get("/funasr")
def get_funasr_settings() -> dict:
    return database.get_funasr_settings()


@router.post("/funasr")
def save_funasr_settings(payload: FunasrSettingsUpdate) -> dict:
    database.save_funasr_settings(normalize_funasr_use_vllm(payload.use_vllm))
    return get_funasr_settings()


class IndexVoiceSettingsUpdate(BaseModel):
    fixed_voice: str
    male: list[str] = Field(max_length=256)
    female: list[str] = Field(max_length=256)


@router.get("/indextts/voices")
def get_indextts_voices() -> dict:
    from ..adapters.indextts import list_voice_settings

    return list_voice_settings()


@router.put("/indextts/voices")
def update_indextts_voices(payload: IndexVoiceSettingsUpdate) -> dict:
    from ..adapters.indextts import save_voice_settings

    try:
        return save_voice_settings(payload.fixed_voice, payload.male, payload.female)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/indextts/voices/{voice_id}/preview")
def prepare_indextts_voice_preview(voice_id: str) -> dict:
    from ..adapters.indextts import PreviewBusy, prepare_voice_previews

    try:
        path = prepare_voice_previews([voice_id])[voice_id]
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到此音色，请刷新列表。") from exc
    except PreviewBusy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"version": path.stem}


@router.get("/indextts/voices/{voice_id}/preview")
def get_indextts_voice_preview(voice_id: str) -> FileResponse:
    from ..adapters.indextts import voice_preview_path

    try:
        path = voice_preview_path(voice_id)
    except (KeyError, OSError) as exc:
        raise HTTPException(status_code=404, detail="找不到此音色的试听。") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="此音色尚未生成试听。")
    return FileResponse(path, media_type="audio/wav")


@router.get("/indextts/voice-library")
def get_indextts_voice_library() -> dict:
    from ..index_voice_library import list_sources

    return {"sources": list_sources()}


@router.post("/indextts/voice-library/{catalog_id}/reference")
def add_indextts_library_reference(catalog_id: str, file: UploadFile | None = None) -> dict:
    from ..adapters.indextts import _runtime_dir
    from ..index_voice_library import MAX_REFERENCE_BYTES, OfficialSampleUnavailable, add_local_reference

    try:
        content = file.file.read(MAX_REFERENCE_BYTES + 1) if file is not None else None
        return add_local_reference(_runtime_dir(), catalog_id, content)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到此目录音色，请刷新音色库。") from exc
    except OfficialSampleUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=503, detail="无法保存本地音色参考。") from exc
