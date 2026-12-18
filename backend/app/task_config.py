from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from .adapters.breeze_tts import BreezeEmotionEngine, normalize_breeze_emotion_engine
from .adapters.ffmpeg import DubbingEnhanceMode, normalize_dubbing_enhance_mode
from .adapters.speaker_diarization import SpeakerDiarizationMode, normalize_speaker_diarization_mode
from .adapters.video_encoding import DEFAULT_VIDEO_ENCODER, VideoEncoder
from .glossary import GlossaryId, parse_custom_terms

_CLEAR_ON_NULL = frozenset({"asr_model", "tts_mode", "translate_provider_id", "demucs_model",
                            "translation_glossary", "translation_terms"})
_EMPTY_TO_NONE = frozenset({"asr_model", "translate_mode", "tts_mode", "translate_provider_id", "demucs_model"})
_BOOL_TO_INT = frozenset({
    "add_subtitles",
    "validate_translation",
    "stop_after_translate",
    "filter_fillers",
    "merge_short_sentences",
    "drama3_long_reference",
    "tts_short_ref_window",
    "tts_text_normalize",
})


class TaskConfig(BaseModel):
    asr_model: str | None = None
    asr_language: str | None = None
    target_language: str | None = None
    add_subtitles: bool | None = None
    video_encoder: VideoEncoder | None = None
    enhance_dubbing_audio: DubbingEnhanceMode | None = None
    translate_mode: str | None = None
    validate_translation: bool | None = None
    tts_mode: str | None = None
    breeze_emotion_engine: BreezeEmotionEngine | None = None
    drama3_long_reference: bool | None = None
    tts_short_ref_window: bool | None = None
    tts_text_normalize: bool | None = None
    translate_provider_id: str | None = None
    translation_glossary: GlossaryId | None = None
    translation_terms: str | None = Field(default=None, max_length=12000)
    stop_after_translate: bool | None = None
    filter_fillers: bool | None = None
    merge_short_sentences: bool | None = None
    speaker_diarization: SpeakerDiarizationMode | None = None
    demucs_model: str | None = None
    demucs_shifts: int | None = None

    @field_validator("enhance_dubbing_audio", mode="before")
    @classmethod
    def validate_enhance_dubbing_audio(cls, value: Any) -> DubbingEnhanceMode | None:
        # 兼容旧版布尔/整型开关（True/1 -> standard, False/0 -> off）与新版档位字符串
        if value is None:
            return None
        return normalize_dubbing_enhance_mode(value, strict=True)

    @field_validator("speaker_diarization", mode="before")
    @classmethod
    def validate_speaker_diarization(cls, value: Any) -> SpeakerDiarizationMode | None:
        # 兼容旧版布尔/整型开关（True/1 -> campplus, False/0 -> off）与新版引擎模式字符串
        if value is None:
            return None
        return normalize_speaker_diarization_mode(value, strict=True)

    @field_validator("breeze_emotion_engine", mode="before")
    @classmethod
    def validate_breeze_emotion_engine(cls, value: Any) -> BreezeEmotionEngine | None:
        # 校验并规整 Breeze 自动情绪识别引擎选项
        if value is None:
            return None
        return normalize_breeze_emotion_engine(value, strict=True)

    @field_validator("translation_terms")
    @classmethod
    def validate_translation_terms(cls, value: str | None) -> str | None:
        if value:
            parse_custom_terms(value)
        return value

    def to_db_fields(self, only_set: bool = False) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if only_set:
            keys = self.model_fields_set
        else:
            keys = set(self.model_dump().keys())
        for key in keys:
            value = getattr(self, key, None)
            if value is None:
                if only_set and key in _CLEAR_ON_NULL:
                    fields[key] = None
                continue
            if key in _BOOL_TO_INT:
                fields[key] = int(value)
            elif key in _EMPTY_TO_NONE:
                fields[key] = value or None
            else:
                fields[key] = value
        return fields

    @classmethod
    def from_task_dict(cls, task: dict[str, Any]) -> "TaskConfig":
        return cls(
            asr_model=task.get("asr_model"),
            asr_language=task.get("asr_language"),
            target_language=task.get("target_language"),
            add_subtitles=task.get("add_subtitles") != 0,
            video_encoder=task.get("video_encoder") or DEFAULT_VIDEO_ENCODER,
            enhance_dubbing_audio=normalize_dubbing_enhance_mode(task.get("enhance_dubbing_audio")),
            translate_mode=task.get("translate_mode"),
            validate_translation=bool(task.get("validate_translation")),
            tts_mode=task.get("tts_mode"),
            breeze_emotion_engine=normalize_breeze_emotion_engine(task.get("breeze_emotion_engine")),
            drama3_long_reference=bool(task.get("drama3_long_reference")),
            tts_short_ref_window=task.get("tts_short_ref_window") != 0,
            tts_text_normalize=bool(task.get("tts_text_normalize")),
            translate_provider_id=task.get("translate_provider_id"),
            translation_glossary=task.get("translation_glossary"),
            translation_terms=task.get("translation_terms"),
            stop_after_translate=bool(task.get("stop_after_translate")),
            filter_fillers=bool(task.get("filter_fillers")),
            merge_short_sentences=task.get("merge_short_sentences") != 0,
            speaker_diarization=normalize_speaker_diarization_mode(task.get("speaker_diarization")),
            demucs_model=task.get("demucs_model"),
            demucs_shifts=task.get("demucs_shifts"),
        )
