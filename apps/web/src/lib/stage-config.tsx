"use client"

import type { ReactNode } from "react"
import { DEFAULT_BREEZE_EMOTION_ENGINE, DEFAULT_VIDEO_ENCODER } from "@/lib/api"
import type { BreezeEmotionEngine, DubbingEnhanceMode, SpeakerDiarizationMode, StageConfig, Task, TaskConfigSchema, TranslateProvider } from "@/lib/api"
import {
  AsrModelSelect,
  DirectionSelect,
  SeparateModeSelect,
  TranslateModeSelect,
  GlossaryFields,
  TranslateProviderSelect,
  ValidateTranslationCheckbox,
  StopAfterTranslateCheckbox,
  TtsModeSelect,
  BreezeEmotionEngineSelect,
  TtsShortRefWindowCheckbox,
  TtsTextNormalizeCheckbox,
  AddSubtitlesCheckbox,
  VideoEncoderSelect,
  EnhanceDubbingAudioSelect,
  FilterFillersCheckbox,
  MergeShortSentencesCheckbox,
  SpeakerDiarizationSelect,
} from "@/components/stage-config-fields"
import {
  DEFAULT_ASR_LANGUAGE,
  DEFAULT_TARGET_LANGUAGE,
  directionFromConfig,
  directionToLanguages,
} from "@/lib/directions"

export type { StageConfig }

/** 将任务或本地缓存中的配音润色字段规整为 off / standard / strong 档位。 */
export function normalizeDubbingEnhanceMode(value: unknown): DubbingEnhanceMode {
  if (value === false || value === 0 || value === "off" || value === "false" || value === "0") {
    return "off"
  }
  if (value === 2 || value === "strong" || value === "2") {
    return "strong"
  }
  return "standard"
}

/** 将任务或本地缓存中的原声分人字段规整为 off / campplus / nemotron3 引擎模式。 */
export function normalizeSpeakerDiarizationMode(value: unknown): SpeakerDiarizationMode {
  if (value === 2 || value === "nemotron3" || value === "nemotron-3" || value === "nemotron" || value === "2") {
    return "nemotron3"
  }
  if (value === true || value === 1 || value === "campplus" || value === "cam++" || value === "true" || value === "1" || value === "on") {
    return "campplus"
  }
  return "off"
}

/** 将任务或本地缓存中的 Breeze 自动情绪识别引擎字段规整为合法枚举值。 */
export function normalizeBreezeEmotionEngine(value: unknown): BreezeEmotionEngine {
  if (
    value === "emotion2vec" ||
    value === "bude_whisper" ||
    value === "bude_whisper_v12" ||
    value === "midashenglm" ||
    value === "qwen25_omni"
  ) {
    return value
  }
  return DEFAULT_BREEZE_EMOTION_ENGINE
}

export const DEFAULT_STAGE_CONFIG: StageConfig = {
  asr_model: "",
  asr_language: DEFAULT_ASR_LANGUAGE,
  target_language: DEFAULT_TARGET_LANGUAGE,
  add_subtitles: true,
  video_encoder: DEFAULT_VIDEO_ENCODER,
  enhance_dubbing_audio: "standard",
  translate_mode: "sentence",
  validate_translation: false,
  stop_after_translate: false,
  filter_fillers: false,
  merge_short_sentences: true,
  speaker_diarization: "off",
  tts_mode: "controllable_clone",
  breeze_emotion_engine: DEFAULT_BREEZE_EMOTION_ENGINE,
  drama3_long_reference: false,
  tts_short_ref_window: true,
  tts_text_normalize: false,
  translate_provider_id: "",
  translation_glossary: "auto",
  translation_terms: "",
  demucs_model: "",
  demucs_shifts: 1,
}

export function configFromTask(task: Task, schema?: TaskConfigSchema | null): StageConfig {
  const al = task.asr_language || DEFAULT_ASR_LANGUAGE
  const tl = task.target_language || DEFAULT_TARGET_LANGUAGE
  const base: StageConfig = {
    asr_model: task.asr_model || "",
    asr_language: al,
    target_language: tl,
    add_subtitles: task.add_subtitles !== 0,
    video_encoder: task.video_encoder ?? DEFAULT_VIDEO_ENCODER,
    enhance_dubbing_audio: normalizeDubbingEnhanceMode(task.enhance_dubbing_audio),
    translate_mode: task.translate_mode || "sentence",
    validate_translation: task.validate_translation === 1,
    stop_after_translate: task.stop_after_translate === 1,
    filter_fillers: task.filter_fillers === 1,
    merge_short_sentences: task.merge_short_sentences !== 0,
    speaker_diarization: normalizeSpeakerDiarizationMode(task.speaker_diarization),
    tts_mode: task.tts_mode || "controllable_clone",
    breeze_emotion_engine: normalizeBreezeEmotionEngine(task.breeze_emotion_engine),
    drama3_long_reference: task.drama3_long_reference === 1,
    tts_short_ref_window: task.tts_short_ref_window !== 0,
    tts_text_normalize: task.tts_text_normalize === 1,
    translate_provider_id: task.translate_provider_id || "",
    translation_glossary: task.translation_glossary || "auto",
    translation_terms: task.translation_terms || "",
    demucs_model: task.demucs_model || "",
    demucs_shifts: task.demucs_shifts ?? 1,
  }
  // 兼容后端 Schema 新增的未来扩展字段
  if (schema?.defaults) {
    const taskRecord = task as unknown as Record<string, unknown>
    const targetRecord = base as unknown as Record<string, unknown>
    for (const [key, fallback] of Object.entries(schema.defaults)) {
      if (key in targetRecord) continue
      const raw = taskRecord[key]
      if (typeof fallback === "boolean") {
        targetRecord[key] = raw === undefined || raw === null ? fallback : Boolean(raw)
      } else {
        targetRecord[key] = raw ?? fallback
      }
    }
  }
  return base
}

export function configForStage(
  stage: string,
  config: StageConfig,
  schema?: TaskConfigSchema | null,
): Partial<StageConfig> {
  const stageSchema = schema?.stages.find((item) => item.stage === stage)
  const keys = stageSchema
    ? stageSchema.fields.flatMap((field) => field.keys)
    : (STAGE_FIELDS[stage] || []).flatMap((def) => def.keys)
  const patch: Record<string, unknown> = {}
  const record = config as unknown as Record<string, unknown>
  for (const key of keys) {
    if (key in record) {
      patch[key] = record[key]
    }
  }
  return patch as Partial<StageConfig>
}

export function configurableStages(schema?: TaskConfigSchema | null): string[] {
  if (schema?.stages?.length) {
    return schema.stages.filter((item) => item.fields.length > 0).map((item) => item.stage)
  }
  return CONFIGURABLE_STAGES
}

export interface FieldRenderProps {
  config: StageConfig
  onChange: (patch: Partial<StageConfig>) => void
  providerOptions: TranslateProvider[]
}

export interface StageFieldDef {
  keys: (keyof StageConfig)[]
  render: (props: FieldRenderProps) => ReactNode
}

export const STAGE_FIELDS: Record<string, StageFieldDef[]> = {
  separate: [
    {
      keys: ["demucs_model", "demucs_shifts"],
      render: ({ config, onChange }) => (
        <SeparateModeSelect
          demucs_shifts={config.demucs_shifts}
          onChange={onChange}
        />
      ),
    },
  ],
  asr: [
    {
      keys: ["asr_model"],
      render: ({ config, onChange }) => (
        <AsrModelSelect
          value={config.asr_model}
          onChange={(v) => onChange({ asr_model: v })}
        />
      ),
    },
  ],
  asr_fix: [
    {
      keys: ["filter_fillers"],
      render: ({ config, onChange }) => (
        <FilterFillersCheckbox
          checked={config.filter_fillers}
          onChange={(v) => onChange({ filter_fillers: v })}
        />
      ),
    },
    {
      keys: ["speaker_diarization"],
      render: ({ config, onChange }) => (
        <SpeakerDiarizationSelect
          value={config.speaker_diarization}
          onChange={(v) => onChange({ speaker_diarization: v })}
        />
      ),
    },
    {
      keys: ["merge_short_sentences"],
      render: ({ config, onChange }) => (
        <MergeShortSentencesCheckbox
          checked={config.merge_short_sentences}
          onChange={(v) => onChange({ merge_short_sentences: v })}
        />
      ),
    },
  ],
  translate: [
    {
      keys: ["translation_glossary", "translation_terms"],
      render: ({ config, onChange }) => (
        <GlossaryFields value={config.translation_glossary} terms={config.translation_terms} onChange={onChange} />
      ),
    },
    {
      keys: ["translate_provider_id"],
      render: ({ config, onChange, providerOptions }) => (
        <TranslateProviderSelect
          value={config.translate_provider_id}
          options={providerOptions}
          onChange={(v) => onChange({ translate_provider_id: v })}
        />
      ),
    },
    {
      keys: ["asr_language", "target_language"],
      render: ({ config, onChange }) => (
        <DirectionSelect
          value={directionFromConfig(config)}
          onChange={(d) => {
            const { asr_language, target_language } = directionToLanguages(d)
            onChange({ asr_language, target_language })
          }}
        />
      ),
    },
    {
      keys: ["translate_mode"],
      render: ({ config, onChange }) => (
        <TranslateModeSelect
          value={config.translate_mode}
          onChange={(v) => onChange({ translate_mode: v })}
        />
      ),
    },
    {
      keys: ["validate_translation"],
      render: ({ config, onChange }) => (
        <ValidateTranslationCheckbox
          checked={config.validate_translation}
          onChange={(v) => onChange({ validate_translation: v })}
        />
      ),
    },
    {
      keys: ["stop_after_translate"],
      render: ({ config, onChange }) => (
        <StopAfterTranslateCheckbox
          checked={config.stop_after_translate}
          onChange={(v) => onChange({ stop_after_translate: v })}
        />
      ),
    },
  ],
  tts: [
    {
      keys: ["tts_mode"],
      render: ({ config, onChange }) => (
        <TtsModeSelect
          value={config.tts_mode}
          onChange={(v) => onChange({ tts_mode: v })}
        />
      ),
    },
    {
      keys: ["breeze_emotion_engine"],
      render: ({ config, onChange }) => (
        <BreezeEmotionEngineSelect
          value={config.breeze_emotion_engine}
          onChange={(v) => onChange({ breeze_emotion_engine: v })}
        />
      ),
    },
    {
      keys: ["tts_short_ref_window"],
      render: ({ config, onChange }) => (
        <TtsShortRefWindowCheckbox
          checked={config.tts_short_ref_window}
          onChange={(v) => onChange({ tts_short_ref_window: v })}
        />
      ),
    },
    {
      keys: ["tts_text_normalize"],
      render: ({ config, onChange }) => (
        <TtsTextNormalizeCheckbox
          checked={config.tts_text_normalize}
          onChange={(v) => onChange({ tts_text_normalize: v })}
        />
      ),
    },
  ],
  merge_video: [
    {
      keys: ["video_encoder"],
      render: ({ config, onChange }) => (
        <VideoEncoderSelect
          value={config.video_encoder}
          onChange={(value) => onChange({ video_encoder: value })}
        />
      ),
    },
    {
      keys: ["add_subtitles"],
      render: ({ config, onChange }) => (
        <AddSubtitlesCheckbox
          checked={config.add_subtitles}
          onChange={(v) => onChange({ add_subtitles: v })}
        />
      ),
    },
    {
      keys: ["enhance_dubbing_audio"],
      render: ({ config, onChange }) => (
        <EnhanceDubbingAudioSelect
          value={config.enhance_dubbing_audio}
          onChange={(v) => onChange({ enhance_dubbing_audio: v })}
        />
      ),
    },
  ],
}

export const CONFIGURABLE_STAGES = Object.keys(STAGE_FIELDS)
