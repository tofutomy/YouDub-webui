"use client"

import { useId } from "react"
import { DEFAULT_BREEZE_EMOTION_ENGINE, type BreezeEmotionEngine, type VideoEncoder } from "@/lib/api"
import { useI18n } from "@/lib/i18n"
import { SUPPORTED_DIRECTIONS, directionLabelKeys, type Direction } from "@/lib/directions"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"

/* ── ASR Model Select ── */

interface AsrModelSelectProps {
  id?: string
  value: string
  onChange: (value: string) => void
}

export function AsrModelSelect({ id = "asr-model", value, onChange }: AsrModelSelectProps) {
  const { t } = useI18n()
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{t.home.asrModelLabel}</Label>
      <Select value={value} onValueChange={(v) => onChange(v ?? "")}>
        <SelectTrigger id={id} className="h-10">
          <SelectValue placeholder={t.home.asrWhisperTurbo} />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="">{t.home.asrWhisperTurbo}</SelectItem>
          <SelectItem value="whisper:large-v3">{t.home.asrWhisperLarge}</SelectItem>
          <SelectItem value="funasr:iic/SenseVoiceSmall">{t.home.asrSenseVoice}</SelectItem>
          <SelectItem value="funasr:FunAudioLLM/Fun-ASR-Nano-2512">{t.home.asrFunAsrNano}</SelectItem>
          <SelectItem value="qwen3asr:Qwen/Qwen3-ASR-1.7B">{t.home.asrQwen3Asr}</SelectItem>
          <SelectItem value="arkasr:AutoArk-AI/ARK-ASR-3B">{t.home.asrArkAsr}</SelectItem>
          <SelectItem value="mossaudio:MOSS-Audio-4B-Instruct">{t.home.asrMossAudio}</SelectItem>
          <SelectItem value="parakeet:tdt-0.6b-v3-int8">{t.home.asrParakeet}</SelectItem>
          <SelectItem value="granite:5.0-470m-turboctc">{t.home.asrGranite470m}</SelectItem>
          <SelectItem value="granite:5.0-2b">{t.home.asrGranite2b}</SelectItem>
          <SelectItem value="cohere:transcribe-2.0">{t.home.asrCohere2}</SelectItem>
          <SelectItem value="cohere:transcribe-2.0-nano">{t.home.asrCohere2Nano}</SelectItem>
        </SelectContent>
      </Select>
    </div>
  )
}

/* ── Direction Select ── */

interface DirectionSelectProps {
  id?: string
  value: Direction
  onChange: (value: Direction) => void
}

export type { Direction }

export function DirectionSelect({ id = "direction", value, onChange }: DirectionSelectProps) {
  const { t } = useI18n()
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{t.home.localDirectionLabel}</Label>
      <Select value={value} onValueChange={(v) => onChange(v as Direction)}>
        <SelectTrigger id={id} className="h-10">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {SUPPORTED_DIRECTIONS.map((direction) => (
            <SelectItem key={direction} value={direction}>{t.home[directionLabelKeys[direction]]}</SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}

/* ── Translate Mode Select ── */

interface TranslateModeSelectProps {
  id?: string
  value: string
  onChange: (value: string) => void
}

export function TranslateModeSelect({ id = "translate-mode", value, onChange }: TranslateModeSelectProps) {
  const { t } = useI18n()
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{t.home.translateModeLabel}</Label>
      <Select value={value} onValueChange={(v) => onChange(v ?? "sentence")}>
        <SelectTrigger id={id} className="h-10">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="sentence">{t.home.translateModeSentence}</SelectItem>
          <SelectItem value="batch">{t.home.translateModeBatch}</SelectItem>
        </SelectContent>
      </Select>
    </div>
  )
}


export function GlossaryFields({ value, terms, onChange }: {
  value: string
  terms: string
  onChange: (values: { translation_glossary?: string; translation_terms?: string }) => void
}) {
  const { t } = useI18n()
  const id = useId()
  const options = [
    ["auto", t.home.glossaryAuto], ["poe1", "Path of Exile 1 / 流放之路 1"],
    ["poe2", "Path of Exile 2 / 流放之路 2"], ["last_epoch", "Last Epoch / 最后纪元"],
    ["diablo4", "Diablo IV / 暗黑破坏神 IV"],
    ["diablo2", "Diablo II / 暗黑破坏神 II"],
    ["diablo3", "Diablo III / 暗黑破坏神 III"],
    ["diablo_immortal", "Diablo Immortal / 暗黑破坏神：不朽"],
    ["grim_dawn", "Grim Dawn / 恐怖黎明"],
    ["torchlight_infinite", "Torchlight: Infinite / 火炬之光：无限"],
    ["hero_siege", "Hero Siege / 英雄攻城"],
    ["slormancer", "The Slormancer"],
    ["titan_quest2", "Titan Quest II / 泰坦之旅 II"],
    ["torchlight2", "Torchlight II / 火炬之光 II"],
    ["chronicon", "Chronicon / 像素黑暗史"],
    ["none", t.home.glossaryNone],
  ]
  return (
    <div className="space-y-3">
      <div className="space-y-2">
        <Label htmlFor={id}>{t.home.glossaryLabel}</Label>
        <Select value={value} onValueChange={(v) => onChange({ translation_glossary: v ?? "auto" })}>
          <SelectTrigger id={id} className="h-10"><SelectValue /></SelectTrigger>
          <SelectContent>
            {options.map(([key, label]) => <SelectItem key={key} value={key}>{label}</SelectItem>)}
          </SelectContent>
        </Select>
      </div>
      <div className="space-y-2">
        <Label htmlFor={id + "-terms"}>{t.home.glossaryCustom}</Label>
        <textarea id={id + "-terms"} rows={3} maxLength={12000} value={terms}
          className="w-full rounded-md border bg-background p-2 text-sm"
          onChange={(event) => onChange({ translation_terms: event.target.value })} />
        <p className="text-xs text-muted-foreground">{t.home.glossaryHint}</p>
      </div>
    </div>
  )
}

/* ── Validate Translation Checkbox ── */

interface ValidateTranslationCheckboxProps {
  checked: boolean
  onChange: (checked: boolean) => void
}

export function ValidateTranslationCheckbox({ checked, onChange }: ValidateTranslationCheckboxProps) {
  const { t } = useI18n()
  return (
    <label className="flex cursor-pointer items-center gap-2 text-sm">
      <input
        type="checkbox"
        className="size-4 rounded border-gray-300"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      {t.home.validateTranslation}
    </label>
  )
}

/* ── Stop After Translate Checkbox ── */

interface StopAfterTranslateCheckboxProps {
  checked: boolean
  onChange: (checked: boolean) => void
}

export function StopAfterTranslateCheckbox({ checked, onChange }: StopAfterTranslateCheckboxProps) {
  const { t } = useI18n()
  return (
    <label className="flex cursor-pointer items-center gap-2 text-sm">
      <input
        type="checkbox"
        className="size-4 rounded border-gray-300"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      {t.home.stopAfterTranslate}
    </label>
  )
}

/* ── Filter Fillers Checkbox ── */

interface FilterFillersCheckboxProps {
  checked: boolean
  onChange: (checked: boolean) => void
}

export function FilterFillersCheckbox({ checked, onChange }: FilterFillersCheckboxProps) {
  const { t } = useI18n()
  return (
    <label className="flex cursor-pointer items-center gap-2 text-sm">
      <input
        type="checkbox"
        className="size-4 rounded border-gray-300"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      {t.home.filterFillers}
    </label>
  )
}

export function MergeShortSentencesCheckbox({ checked, onChange }: FilterFillersCheckboxProps) {
  const { t } = useI18n()
  return (
    <label className="flex cursor-pointer items-center gap-2 text-sm">
      <input
        type="checkbox"
        className="size-4 rounded border-gray-300"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      {t.home.mergeShortSentences}
    </label>
  )
}

/* ── Speaker Diarization Select ── */

interface SpeakerDiarizationSelectProps {
  id?: string
  value: string
  onChange: (value: "off" | "campplus" | "nemotron3") => void
}

/** 原声说话人区分引擎选择（兜底渲染器，Schema 未加载时使用）。 */
export function SpeakerDiarizationSelect({
  id = "speaker-diarization",
  value,
  onChange,
}: SpeakerDiarizationSelectProps) {
  const { t } = useI18n()
  // 根据当前分人引擎展示对应的适用场景说明
  const desc =
    value === "nemotron3"
      ? t.home.speakerDiarizationNemotron3Desc
      : value === "campplus"
        ? t.home.speakerDiarizationCampplusDesc
        : t.home.speakerDiarizationOffDesc
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{t.home.speakerDiarization}</Label>
      <Select
        value={value}
        onValueChange={(v) => {
          const next = v === "campplus" || v === "nemotron3" ? v : "off"
          onChange(next)
        }}
      >
        <SelectTrigger id={id} className="h-10">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="off">{t.home.speakerDiarizationOff}</SelectItem>
          <SelectItem value="campplus">{t.home.speakerDiarizationCampplus}</SelectItem>
          <SelectItem value="nemotron3">{t.home.speakerDiarizationNemotron3}</SelectItem>
        </SelectContent>
      </Select>
      <p className="text-xs text-muted-foreground">{desc}</p>
    </div>
  )
}

/* ── TTS Mode Select ── */

interface TtsModeSelectProps {
  id?: string
  value: string
  onChange: (value: string) => void
}

export function TtsModeSelect({ id = "tts-mode", value, onChange }: TtsModeSelectProps) {
  const { t } = useI18n()
  // 根据当前选中的 TTS 模式展示对应说明文案
  const desc =
    value === "hifi_clone"
      ? t.home.ttsModeHifiDesc
      : value === "voxcpm_emotion"
        ? t.home.ttsModeVoxcpmEmotionDesc
        : value === "drama3_emotion"
          ? t.home.ttsModeDrama3EmotionDesc
          : value === "cosyvoice3_emotion"
            ? t.home.ttsModeCosyVoice3EmotionDesc
            : value === "qwen3_xvec"
              ? t.home.ttsModeQwen3XvecDesc
              : value === "qwen3_icl"
                ? t.home.ttsModeQwen3IclDesc
                : value === "indextts25"
                  ? t.home.ttsModeIndexTtsDesc
                  : value === "indextts25_source"
                    ? t.home.ttsModeIndexTtsSourceDesc
                    : value === "breeze_voice_direction"
                      ? t.home.ttsModeBreezeDesc
                      : value === "breeze_sentence_reference"
                        ? t.home.ttsModeBreezeSentenceDesc
                        : t.home.ttsModeControllableDesc
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{t.home.ttsModeLabel}</Label>
      <Select value={value} onValueChange={(v) => onChange(v ?? "controllable_clone")}>
        <SelectTrigger id={id} className="h-10">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="controllable_clone">{t.home.ttsModeControllable}</SelectItem>
          <SelectItem value="hifi_clone">{t.home.ttsModeHifi}</SelectItem>
          <SelectItem value="voxcpm_emotion">{t.home.ttsModeVoxcpmEmotion}</SelectItem>
          <SelectItem value="drama3_emotion">{t.home.ttsModeDrama3Emotion}</SelectItem>
          <SelectItem value="cosyvoice3_emotion">{t.home.ttsModeCosyVoice3Emotion}</SelectItem>
          <SelectItem value="qwen3_xvec">{t.home.ttsModeQwen3Xvec}</SelectItem>
          <SelectItem value="qwen3_icl">{t.home.ttsModeQwen3Icl}</SelectItem>
          <SelectItem value="indextts25">{t.home.ttsModeIndexTts}</SelectItem>
          <SelectItem value="indextts25_source">{t.home.ttsModeIndexTtsSource}</SelectItem>
          <SelectItem value="breeze_voice_direction">{t.home.ttsModeBreeze}</SelectItem>
          <SelectItem value="breeze_sentence_reference">{t.home.ttsModeBreezeSentence}</SelectItem>
        </SelectContent>
      </Select>
      <p className="text-xs text-muted-foreground">{desc}</p>
    </div>
  )
}

interface BreezeEmotionEngineSelectProps {
  id?: string
  value: BreezeEmotionEngine
  onChange: (value: BreezeEmotionEngine) => void
}

/** Breeze 自动情绪识别引擎选择器（兜底渲染器，Schema 未加载时使用）。 */
export function BreezeEmotionEngineSelect({
  id = "breeze-emotion-engine",
  value,
  onChange,
}: BreezeEmotionEngineSelectProps) {
  const { t } = useI18n()
  const desc =
    value === "bude_whisper"
      ? t.home.breezeEmotionEngineBudeWhisperDesc
      : value === "bude_whisper_v12"
        ? t.home.breezeEmotionEngineBudeWhisperV12Desc
        : value === "midashenglm"
          ? t.home.breezeEmotionEngineMiDashengLMDesc
          : value === "qwen25_omni"
            ? t.home.breezeEmotionEngineQwen25OmniDesc
            : t.home.breezeEmotionEngineEmotion2VecDesc
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{t.home.breezeEmotionEngineLabel}</Label>
      <Select value={value} onValueChange={(v) => onChange((v ?? DEFAULT_BREEZE_EMOTION_ENGINE) as BreezeEmotionEngine)}>
        <SelectTrigger id={id} className="h-10">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="emotion2vec">{t.home.breezeEmotionEngineEmotion2Vec}</SelectItem>
          <SelectItem value="bude_whisper">{t.home.breezeEmotionEngineBudeWhisper}</SelectItem>
          <SelectItem value="bude_whisper_v12">{t.home.breezeEmotionEngineBudeWhisperV12}</SelectItem>
          <SelectItem value="midashenglm">{t.home.breezeEmotionEngineMiDashengLM}</SelectItem>
          <SelectItem value="qwen25_omni">{t.home.breezeEmotionEngineQwen25Omni}</SelectItem>
        </SelectContent>
      </Select>
      <p className="text-xs text-muted-foreground">{desc}</p>
      <p className="text-xs text-muted-foreground">{t.home.breezeEmotionEngineHint}</p>
    </div>
  )
}

/** 短句参考音频扩窗开关（兜底渲染器，Schema 未加载时使用）。 */
export function TtsShortRefWindowCheckbox({ checked, onChange }: FilterFillersCheckboxProps) {
  const { t } = useI18n()
  return (
    <label className="flex cursor-pointer items-center gap-2 text-sm">
      <input
        type="checkbox"
        className="size-4 rounded border-gray-300"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      {t.home.ttsShortRefWindow}
    </label>
  )
}

/** TTS 词条口语化预处理开关（兜底渲染器，Schema 未加载时使用）。 */
export function TtsTextNormalizeCheckbox({ checked, onChange }: FilterFillersCheckboxProps) {
  const { t } = useI18n()
  return (
    <label className="flex cursor-pointer items-center gap-2 text-sm">
      <input
        type="checkbox"
        className="size-4 rounded border-gray-300"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      {t.home.ttsTextNormalize}
    </label>
  )
}

/* ── Add Subtitles Checkbox ── */

interface AddSubtitlesCheckboxProps {
  checked: boolean
  onChange: (checked: boolean) => void
}

export function AddSubtitlesCheckbox({ checked, onChange }: AddSubtitlesCheckboxProps) {
  const { t } = useI18n()
  return (
    <label className="flex cursor-pointer items-center gap-2 text-sm">
      <input
        type="checkbox"
        className="size-4 rounded border-gray-300"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      {t.home.addSubtitles}
    </label>
  )
}

export function VideoEncoderSelect({
  value,
  onChange,
}: {
  value: VideoEncoder
  onChange: (value: VideoEncoder) => void
}) {
  const id = useId()
  const { t } = useI18n()
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{t.home.videoEncoder}</Label>
      <Select value={value} onValueChange={(next) => {
        if (next === "gpu_h264" || next === "gpu_av1" || next === "cpu_h264") onChange(next)
      }}>
        <SelectTrigger id={id} className="h-10">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="gpu_h264">{t.home.videoEncoderGpuH264}</SelectItem>
          <SelectItem value="gpu_av1">GPU AV1</SelectItem>
          <SelectItem value="cpu_h264">CPU H.264 (CRF 23)</SelectItem>
        </SelectContent>
      </Select>
    </div>
  )
}

/* ── Enhance Dubbing Audio Select ── */

interface EnhanceDubbingAudioSelectProps {
  id?: string
  value: string
  onChange: (value: "off" | "standard" | "strong") => void
}

/** 混入背景音前的配音圆润与防炸修复档位选择（兜底渲染器，Schema 未加载时使用）。 */
export function EnhanceDubbingAudioSelect({
  id = "enhance-dubbing-audio",
  value,
  onChange,
}: EnhanceDubbingAudioSelectProps) {
  const { t } = useI18n()
  // 根据当前档位展示对应的听感与适用场景说明
  const desc =
    value === "off"
      ? t.home.enhanceDubbingAudioOffDesc
      : value === "strong"
        ? t.home.enhanceDubbingAudioStrongDesc
        : t.home.enhanceDubbingAudioStandardDesc
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{t.home.enhanceDubbingAudio}</Label>
      <Select
        value={value}
        onValueChange={(v) => {
          const next = v === "off" || v === "strong" ? v : "standard"
          onChange(next)
        }}
      >
        <SelectTrigger id={id} className="h-10">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="off">{t.home.enhanceDubbingAudioOff}</SelectItem>
          <SelectItem value="standard">{t.home.enhanceDubbingAudioStandard}</SelectItem>
          <SelectItem value="strong">{t.home.enhanceDubbingAudioStrong}</SelectItem>
        </SelectContent>
      </Select>
      <p className="text-xs text-muted-foreground">{desc}</p>
    </div>
  )
}

/* ── Separate Mode Select ── */

interface SeparateModeSelectProps {
  id?: string
  demucs_shifts: number
  onChange: (patch: { demucs_model?: string; demucs_shifts?: number }) => void
}

export function SeparateModeSelect({ id = "separate-mode", demucs_shifts, onChange }: SeparateModeSelectProps) {
  const { t } = useI18n()
  const preset = demucs_shifts >= 3 ? "high_quality" : "balanced"
  return (
    <div className="space-y-3">
      <div className="space-y-2">
        <Label htmlFor={id}>{t.home.separateModeLabel}</Label>
        <Select
          value={preset}
          onValueChange={(v) => {
            if (v === "high_quality") {
              onChange({ demucs_model: "", demucs_shifts: 3 })
            } else {
              onChange({ demucs_model: "", demucs_shifts: 1 })
            }
          }}
        >
          <SelectTrigger id={id} className="h-10">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="balanced">{t.home.separateModeBalanced}</SelectItem>
            <SelectItem value="high_quality">{t.home.separateModeHighQuality}</SelectItem>
          </SelectContent>
        </Select>
        <p className="text-xs text-muted-foreground">
          {preset === "high_quality" ? t.home.separateModeHighQualityDesc : t.home.separateModeBalancedDesc}
        </p>
      </div>
    </div>
  )
}

/* ── Translate Provider Select ── */

interface TranslateProviderOption {
  id: string
  name: string
  model: string
  is_default: boolean
}

interface TranslateProviderSelectProps {
  id?: string
  value: string
  options: TranslateProviderOption[]
  onChange: (value: string) => void
}

export function TranslateProviderSelect({ id = "translate-provider", value, options, onChange }: TranslateProviderSelectProps) {
  const { t } = useI18n()
  const selected = options.find((p) => p.id === value)
  const display = selected
    ? `${selected.name} (${selected.model})${selected.is_default ? " ★" : ""}`
    : value || t.home.translateProviderDefault
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{t.home.translateProviderLabel}</Label>
      <Select value={value} onValueChange={(v) => onChange(v ?? "")}>
        <SelectTrigger id={id} className="h-10">
          <SelectValue>{display}</SelectValue>
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="">{t.home.translateProviderDefault}</SelectItem>
          {options.map((p) => (
            <SelectItem key={p.id} value={p.id}>
              {p.name} ({p.model}){p.is_default ? " ★" : ""}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}
