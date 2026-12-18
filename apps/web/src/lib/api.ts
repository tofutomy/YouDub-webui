/**
 * YouDub REST API client.
 *
 * Every exported function maps 1-to-1 to a backend endpoint defined in
 * ``backend/app/routers/``.  Errors are thrown as ``ApiError`` instances
 * that preserve the HTTP status code for upstream handling.
 */

// ---------------------------------------------------------------------------
// API base URL — resolved from NEXT_PUBLIC_API_BASE_URL (client + server)
// or defaults to the FastAPI dev server at 127.0.0.1:8000.
// ---------------------------------------------------------------------------

import type { Direction } from "@/lib/directions"

function configuredApiBase(): string {
  const configured = process.env.NEXT_PUBLIC_API_BASE_URL?.trim()
  if (configured) return configured.replace(/\/$/, "")

  if (typeof window === "undefined") return "http://127.0.0.1:8000"
  return ""
}

export const API_BASE = configuredApiBase()

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

/**
 * An API error that preserves the HTTP status code.
 *
 * Callers can inspect ``status`` to distinguish between e.g. 409 (conflict —
 * task is running) and 404 (not found) without parsing the message string.
 */
export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message)
    this.name = "ApiError"
  }
}

// ---------------------------------------------------------------------------
// Domain types — mirror the Pydantic models returned by the backend.
// ---------------------------------------------------------------------------

export type StageStatus = "pending" | "running" | "succeeded" | "failed"
export type TaskStatus = "queued" | "running" | "succeeded" | "failed"
export type DubbingEnhanceMode = "off" | "standard" | "strong"
export type VideoEncoder = "gpu_h264" | "gpu_av1" | "cpu_h264"
export const DEFAULT_VIDEO_ENCODER: VideoEncoder = "gpu_h264"
export type SpeakerDiarizationMode = "off" | "campplus" | "nemotron3"
export const DEFAULT_BREEZE_EMOTION_ENGINE = "bude_whisper"
export type BreezeEmotionEngine = "emotion2vec" | "bude_whisper" | "bude_whisper_v12" | "midashenglm" | "qwen25_omni"

export type TaskStage = {
  task_id: string
  name: string
  label: string
  status: StageStatus
  progress: number | null
  started_at: string | null
  completed_at: string | null
  last_message: string | null
  error_message: string | null
}

export type Task = {
  id: string
  url: string
  title: string | null
  status: TaskStatus
  current_stage: string | null
  session_path: string | null
  final_video_path: string | null
  error_message: string | null
  created_at: string
  started_at: string | null
  completed_at: string | null
  stages: TaskStage[]
  asr_model: string | null
  asr_language: string | null
  target_language: string | null
  add_subtitles: number | null
  video_encoder?: VideoEncoder | null
  enhance_dubbing_audio: DubbingEnhanceMode | number | null
  stop_requested: number | null
  translate_mode: string | null
  validate_translation: number | null
  tts_mode: string | null
  breeze_emotion_engine: BreezeEmotionEngine | null
  drama3_long_reference?: number | null
  tts_short_ref_window: number | null
  tts_text_normalize: number | null
  translate_provider_id: string | null
  translation_glossary: string | null
  glossary_selection?: {
    game_id: string
    label: string
    source: "manual" | "model" | "rules" | null
    confidence: "high" | "low" | null
  } | null
  translation_terms: string | null
  stop_after_translate: number | null
  filter_fillers: number | null
  merge_short_sentences: number | null
  speaker_diarization: SpeakerDiarizationMode | number | null
  demucs_model: string | null
  demucs_shifts: number | null
}

export type CookieInfo = {
  exists: boolean
  size: number
  updated_at: number | null
  content: string
}

export type OpenAISettings = {
  base_url: string
  api_key: string
  has_api_key: boolean
  model: string
  translate_concurrency: string
}

export type OpenAIModels = {
  models: string[]
}

export type YtdlpSettings = {
  proxy_port: string
}

export type FunasrSettings = {
  use_vllm: "auto" | "on" | "off"
}

export type TranslateProvider = {
  id: string
  name: string
  base_url: string
  api_key: string
  has_api_key: boolean
  model: string
  is_default: boolean
  created_at: string
  updated_at: string
}

export type LocalDirection = "en-zh" | "zh-en" | "ja-zh"

export type StageConfig = {
  asr_model: string
  asr_language: string
  target_language: string
  add_subtitles: boolean
  video_encoder: VideoEncoder
  enhance_dubbing_audio: DubbingEnhanceMode
  translate_mode: string
  validate_translation: boolean
  tts_mode: string
  breeze_emotion_engine: BreezeEmotionEngine
  drama3_long_reference: boolean
  tts_short_ref_window: boolean
  tts_text_normalize: boolean
  translate_provider_id: string
  translation_glossary: string
  translation_terms: string
  stop_after_translate: boolean
  filter_fillers: boolean
  merge_short_sentences: boolean
  speaker_diarization: SpeakerDiarizationMode
  demucs_model: string
  demucs_shifts: number
}

// 任务配置 Schema 元数据类型（由后端 /api/task-config/schema 提供）
export type LocalizedText = {
  zh: string
  en: string
}

export type TaskConfigOption = {
  value: string
  label: LocalizedText
  description?: LocalizedText
  patch?: Record<string, unknown>
  is_default?: boolean
}

export type TaskConfigFieldSchema = {
  id: string
  key?: string
  keys: string[]
  type: string
  scope: string
  visible_when?: Partial<StageConfig>
  label: LocalizedText
  hint?: LocalizedText
  default: unknown
  options?: TaskConfigOption[]
  rows?: number
  max_length?: number
  min?: number
  max?: number
  step?: number
}

export type TaskConfigStageSchema = {
  stage: string
  label: LocalizedText
  fields: TaskConfigFieldSchema[]
}

export type TaskConfigSchema = {
  version: number
  defaults: Record<string, unknown>
  stages: TaskConfigStageSchema[]
}

/**
 * Low-level HTTP helper.
 *
 * Throws an ``ApiError`` (with ``status``) on non-2xx responses so callers
 * can branch on the status code when needed.
 */
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      ...(options?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(options?.headers || {}),
    },
    cache: "no-store",
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new ApiError(
      body.detail || `Request failed: ${response.status}`,
      response.status,
    )
  }
  if (response.status === 204) {
    return undefined as T
  }
  return response.json()
}

export type TaskSummary = {
  direction: Direction | null
  duration_seconds: number | null
  id: string
  url: string
  title: string | null
  status: TaskStatus
  current_stage: string | null
  final_video_path: string | null
  error_message: string | null
  created_at: string
  started_at: string | null
  completed_at: string | null
  updated_at: string
}

export function getCurrentTask() {
  return request<Task | null>("/api/tasks/current")
}

export async function getTaskLog(taskId: string): Promise<string> {
  const response = await fetch(`${API_BASE}/api/tasks/${taskId}/log`, { cache: "no-store" })
  if (!response.ok) {
    throw new ApiError(`Failed to load log: ${response.status}`, response.status)
  }
  return response.text()
}

export function listTasks(limit = 10, offset = 0, filters: Record<string, string> = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset), ...filters })
  return request<{ tasks: TaskSummary[]; total: number; active_total: number }>(`/api/tasks?${params}`)
}

export function getTask(taskId: string) {
  return request<Task>(`/api/tasks/${taskId}`)
}

export function deleteTask(taskId: string) {
  return request<void>(`/api/tasks/${taskId}`, { method: "DELETE" })
}

export function rerunTask(taskId: string) {
  return request<Task>(`/api/tasks/${taskId}/rerun`, { method: "POST" })
}

export function resumeTask(taskId: string) {
  return request<Task>(`/api/tasks/${taskId}/resume`, { method: "POST" })
}

export function stopTask(taskId: string) {
  return request<Task>(`/api/tasks/${taskId}/stop`, { method: "POST" })
}

export function rerunStage(taskId: string, stageName: string) {
  return request<Task>(`/api/tasks/${taskId}/rerun-stage/${stageName}`, { method: "POST" })
}

export function rerunSingleStage(taskId: string, stageName: string) {
  return request<Task>(`/api/tasks/${taskId}/rerun-single-stage/${stageName}`, { method: "POST" })
}

export function updateTaskConfig(taskId: string, config: Partial<StageConfig>) {
  return request<Task>(`/api/tasks/${taskId}/config`, {
    method: "PATCH",
    body: JSON.stringify(config),
  })
}

export function clearStageOutput(taskId: string, stageName: string) {
  return request<Task>(`/api/tasks/${taskId}/clear-stage/${stageName}`, { method: "POST" })
}

export function createTask(url: string, config: StageConfig) {
  return request<Task>("/api/tasks", {
    method: "POST",
    body: JSON.stringify({ url, config }),
  })
}

export async function uploadLocalTask(file: File, config: StageConfig) {
  const form = new FormData()
  form.append("config", JSON.stringify(config))
  form.append("file", file)

  const response = await fetch(`${API_BASE}/api/tasks/upload`, {
    method: "POST",
    body: form,
    cache: "no-store",
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new ApiError(body.detail || `Request failed: ${response.status}`, response.status)
  }
  return response.json() as Promise<Task>
}

export function createLocaldirTask(filePath: string, config: StageConfig) {
  return request<Task>("/api/tasks/localdir", {
    method: "POST",
    body: JSON.stringify({ file_path: filePath, config }),
  })
}

export function getCookieInfo() {
  return request<CookieInfo>("/api/cookies/youtube")
}

export function saveCookie(content: string) {
  return request<CookieInfo>("/api/cookies/youtube", {
    method: "POST",
    body: JSON.stringify({ content }),
  })
}

export function getOpenAISettings() {
  return request<OpenAISettings>("/api/settings/openai")
}

export function saveOpenAISettings(settings: {
  base_url: string
  api_key: string
  clear_api_key?: boolean
  model: string
  translate_concurrency: string
}) {
  return request<OpenAISettings>("/api/settings/openai", {
    method: "POST",
    body: JSON.stringify(settings),
  })
}

export function getOpenAIModels(settings: {
  base_url: string
  api_key: string
}) {
  return request<OpenAIModels>("/api/settings/openai/models", {
    method: "POST",
    body: JSON.stringify(settings),
  })
}

export function getYtdlpSettings() {
  return request<YtdlpSettings>("/api/settings/ytdlp")
}

export function saveYtdlpSettings(settings: YtdlpSettings) {
  return request<YtdlpSettings>("/api/settings/ytdlp", {
    method: "POST",
    body: JSON.stringify(settings),
  })
}

export function getFunasrSettings() {
  return request<FunasrSettings>("/api/settings/funasr")
}

export function saveFunasrSettings(settings: FunasrSettings) {
  return request<FunasrSettings>("/api/settings/funasr", {
    method: "POST",
    body: JSON.stringify(settings),
  })
}

// ---------------------------------------------------------------------------
// Translate Providers
// ---------------------------------------------------------------------------

export function getTranslateProviders() {
  return request<{ providers: TranslateProvider[] }>("/api/translate-providers")
}

export function createTranslateProvider(provider: {
  name: string
  base_url?: string
  api_key?: string
  model?: string
  is_default?: boolean
}) {
  return request<TranslateProvider>("/api/translate-providers", {
    method: "POST",
    body: JSON.stringify(provider),
  })
}

export function updateTranslateProvider(id: string, provider: {
  name?: string
  base_url?: string
  api_key?: string
  clear_api_key?: boolean
  model?: string
  is_default?: boolean
}) {
  return request<TranslateProvider>(`/api/translate-providers/${id}`, {
    method: "PATCH",
    body: JSON.stringify(provider),
  })
}

export function deleteTranslateProvider(id: string) {
  return request<void>(`/api/translate-providers/${id}`, { method: "DELETE" })
}

export function getTranslateProviderModels(id: string) {
  return request<{ models: string[] }>(`/api/translate-providers/${id}/models`, {
    method: "POST",
  })
}

export function getTaskConfigSchema() {
  return request<TaskConfigSchema>("/api/task-config/schema")
}

export function finalVideoUrl(taskId: string) {
  return `${API_BASE}/api/tasks/${taskId}/artifact/final-video`
}

export function finalVideoDownloadUrl(taskId: string) {
  return `${API_BASE}/api/tasks/${taskId}/artifact/final-video?download=1`
}


export interface IndexVoice {
  id: string
  group: "default" | "male" | "female"
  name: string
  catalog_id?: string
}

export interface IndexVoiceSettings {
  fixed_voice: string
  voices: IndexVoice[]
}

export function getIndexVoiceSettings(): Promise<IndexVoiceSettings> {
  return request("/api/settings/indextts/voices")
}

export function saveIndexVoiceSettings(settings: IndexVoiceSettings): Promise<IndexVoiceSettings> {
  const groups = {
    fixed_voice: settings.fixed_voice,
    male: settings.voices.filter((voice) => voice.group === "male").map((voice) => voice.id),
    female: settings.voices.filter((voice) => voice.group === "female").map((voice) => voice.id),
  }
  return request("/api/settings/indextts/voices", { method: "PUT", body: JSON.stringify(groups) })
}

export async function prepareIndexVoicePreview(id: string): Promise<string> {
  const path = `/api/settings/indextts/voices/${encodeURIComponent(id)}/preview`
  const result = await request<{ version: string }>(path, { method: "POST" })
  return `${API_BASE}${path}?v=${encodeURIComponent(result.version)}`
}


export interface IndexLibraryVoice {
  id: string
  catalog_id: string
  name: string
  group: "male" | "female"
  categories: string[]
  language: string
  style?: string
  description?: string
  tags?: string[]
  sample_url: string
}

export interface IndexVoiceSource {
  id: string
  name: string
  url: string
  voices: IndexLibraryVoice[]
}

export function getIndexVoiceLibrary(): Promise<{ sources: IndexVoiceSource[] }> {
  return request("/api/settings/indextts/voice-library")
}

export function addIndexVoiceReference(catalogId: string, file?: File): Promise<IndexVoice> {
  const body = file ? new FormData() : undefined
  if (file) body?.set("file", file)
  return request(`/api/settings/indextts/voice-library/${encodeURIComponent(catalogId)}/reference`, {
    method: "POST",
    body,
  })
}
