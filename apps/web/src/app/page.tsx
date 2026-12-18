"use client"

import Link from "next/link"
import { useSearchParams } from "next/navigation"
import { ChangeEvent, FormEvent, Suspense, useEffect, useRef, useState } from "react"
import { Tabs } from "@base-ui/react/tabs"
import { ChevronRight, Play, Save, Upload } from "lucide-react"

import {
  TaskSummary,
  TranslateProvider,
  createLocaldirTask,
  createTask,
  getTranslateProviders,
  listTasks,
  uploadLocalTask,
} from "@/lib/api"
import { useI18n } from "@/lib/i18n"
import { SUPPORTED_DIRECTIONS, directionLabelKeys } from "@/lib/directions"
import { statusBadgeClass } from "@/lib/status"
import { AppHeader } from "@/components/app-header"
import {
  TaskConfigSchemaField,
  localizedText,
} from "@/components/task-config-schema-field"
import { useTaskConfigSchema } from "@/hooks/use-task-config-schema"
import {
  DEFAULT_STAGE_CONFIG,
  STAGE_FIELDS,
  normalizeBreezeEmotionEngine,
  normalizeDubbingEnhanceMode,
  normalizeSpeakerDiarizationMode,
} from "@/lib/stage-config"
import type { StageConfig } from "@/lib/api"
import { Badge } from "@/components/ui/badge"
import { Button, buttonVariants } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Separator } from "@/components/ui/separator"

const CREATE_SECTION_STAGES = ["separate", "translate", "asr", "asr_fix", "tts", "merge_video"] as const
const DEFAULT_TASK_CONFIG_STORAGE_KEY = "youdub-default-task-config-v1"
const STRING_CONFIG_KEYS: (keyof StageConfig)[] = [
  "asr_model",
  "asr_language",
  "target_language",
  "translate_mode",
  "tts_mode",
  "translate_provider_id",
  "translation_glossary",
  "translation_terms",
  "demucs_model",
]
const BOOLEAN_CONFIG_KEYS: (keyof StageConfig)[] = [
  "add_subtitles",
  "validate_translation",
  "stop_after_translate",
  "filter_fillers",
  "merge_short_sentences",
  "tts_short_ref_window",
  "tts_text_normalize",
]

const PAGE_SIZE = 10
const DEFAULT_FILTERS = { q: "", status: "", stage: "", direction: "", sort: "newest" }
const TASK_STATUSES = ["queued", "running", "succeeded", "failed"]

function formatTime(value: string | null) {
  if (!value) return ""
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString()
}

function formatDuration(seconds: number) {
  const total = Math.round(seconds)
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor(total / 60) % 60
  const remainder = String(total % 60).padStart(2, "0")
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${remainder}` : `${minutes}:${remainder}`
}

function shortUrl(url: string) {
  return url.replace(/^https?:\/\/(www\.)?/, "")
}

function defaultConfigFromStorage(
  value: string | null,
  schemaDefaults?: Record<string, unknown>,
): StageConfig | null {
  if (!value) return null
  try {
    const parsed: unknown = JSON.parse(value)
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null
    const record = parsed as Record<string, unknown>
    const next: StageConfig = {
      ...(schemaDefaults || {}),
      ...DEFAULT_STAGE_CONFIG,
    } as StageConfig
    const nextRecord = next as unknown as Record<string, unknown>
    for (const key of STRING_CONFIG_KEYS) {
      const field = record[key]
      if (typeof field === "string") nextRecord[key] = field
    }
    for (const key of BOOLEAN_CONFIG_KEYS) {
      const field = record[key]
      if (typeof field === "boolean") nextRecord[key] = field
    }
    const videoEncoder = record.video_encoder
    if (videoEncoder === "gpu_h264" || videoEncoder === "gpu_av1" || videoEncoder === "cpu_h264") {
      next.video_encoder = videoEncoder
    }
    // 兼容旧版 localStorage 中保存的布尔值开关（true -> standard, false -> off）
    if ("enhance_dubbing_audio" in record) {
      next.enhance_dubbing_audio = normalizeDubbingEnhanceMode(record.enhance_dubbing_audio)
    }
    // 兼容旧版 localStorage 中保存的原声分人布尔开关（true -> campplus, false -> off）
    if ("speaker_diarization" in record) {
      next.speaker_diarization = normalizeSpeakerDiarizationMode(record.speaker_diarization)
    }
    if ("breeze_emotion_engine" in record) {
      next.breeze_emotion_engine = normalizeBreezeEmotionEngine(record.breeze_emotion_engine)
    }
    const demucsShifts = record.demucs_shifts
    next.demucs_shifts = typeof demucsShifts === "number" && Number.isFinite(demucsShifts)
      ? demucsShifts
      : 1
    // 兼容后端 Schema 新增的扩展字段：按默认值的类型校验并恢复
    if (schemaDefaults) {
      for (const [key, fallback] of Object.entries(schemaDefaults)) {
        if (key in DEFAULT_STAGE_CONFIG) continue
        const field = record[key]
        if (typeof fallback === "string" && typeof field === "string") {
          nextRecord[key] = field
        } else if (typeof fallback === "boolean" && typeof field === "boolean") {
          nextRecord[key] = field
        } else if (typeof fallback === "number" && typeof field === "number" && Number.isFinite(field)) {
          nextRecord[key] = field
        }
      }
    }
    return next
  } catch {
    return null
  }
}

function getPageNumbers(current: number, totalPages: number): (number | "...")[] {
  if (totalPages <= 7) return Array.from({ length: totalPages }, (_, i) => i + 1)
  const pages: (number | "...")[] = [1]
  if (current > 3) pages.push("...")
  const start = Math.max(2, current - 1)
  const end = Math.min(totalPages - 1, current + 1)
  for (let i = start; i <= end; i++) pages.push(i)
  if (current < totalPages - 2) pages.push("...")
  pages.push(totalPages)
  return pages
}

export default function Home() {
  return (
    <Suspense>
      <TaskTabs />
    </Suspense>
  )
}

function TaskTabs() {
  const { activeTasksText, language, stageLabel, statusLabel, t, paginationTotalText, paginationPageInfoText } = useI18n()
  const searchParams = useSearchParams()
  const activeTab = searchParams.get("tab") === "manage" ? "manage" : "create"
  const { schema } = useTaskConfigSchema()
  const fileInputRef = useRef<HTMLInputElement>(null)
  const manageTabRef = useRef<HTMLButtonElement>(null)
  const [userEdited, setUserEdited] = useState(false)
  const [youtubeUrl, setYoutubeUrl] = useState("")
  const [bilibiliUrl, setBilibiliUrl] = useState("")
  const [localFile, setLocalFile] = useState<File | null>(null)
  const [localPath, setLocalPath] = useState("")
  // 初始值统一用默认配置，避免 SSR 与客户端不一致导致 hydration 报错
  const [config, setConfig] = useState<StageConfig>(DEFAULT_STAGE_CONFIG)
  const [providerOptions, setProviderOptions] = useState<TranslateProvider[]>([])

  // 首次渲染完成后在客户端恢复本机保存的配置（仅在用户尚未手动修改表单时合并）
  useEffect(() => {
    if (userEdited) return
    const restore = window.setTimeout(() => {
      try {
        const saved = defaultConfigFromStorage(
          window.localStorage.getItem(DEFAULT_TASK_CONFIG_STORAGE_KEY),
          schema?.defaults,
        )
        if (saved) {
          setConfig(saved)
        } else if (schema?.defaults) {
          setConfig((prev) => ({ ...schema.defaults, ...prev } as StageConfig))
        }
      } catch {
        // localStorage 不可用时忽略
      }
    }, 0)
    return () => window.clearTimeout(restore)
  }, [schema, userEdited])
  const [filters, setFilters] = useState(DEFAULT_FILTERS)
  const [refresh, setRefresh] = useState(0)
  const [history, setHistory] = useState<{ key: string; tasks: TaskSummary[]; total: number; active: number } | null>(null)
  const [historyError, setHistoryError] = useState<{ key: string; message: string } | null>(null)
  const [error, setError] = useState<{ message: string; position: "top" | "bottom" } | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [defaultConfigSaved, setDefaultConfigSaved] = useState(false)
  const [page, setPage] = useState(1)
  const historyKey = JSON.stringify([filters, page])
  const result = history?.key === historyKey ? history : null
  const listError = historyError?.key === historyKey ? historyError.message : ""
  const total = result?.total ?? 0
  const tasks = result?.tasks ?? []
  const hasFilters = Boolean(filters.q || filters.stage || filters.status || filters.direction)

  function changeTab(value: Tabs.Tab.Value) {
    const url = new URL(window.location.href)
    const currentTab = url.searchParams.get("tab") === "manage" ? "manage" : "create"
    if (value === currentTab) return false
    if (value === "manage") {
      url.searchParams.set("tab", "manage")
    } else {
      url.searchParams.delete("tab")
    }
    // 同步地址栏，刷新或从详情返回时可直接进入任务列表。
    window.history.replaceState(null, "", url)
    window.scrollTo(0, 0)
    return true
  }

  function changeFilters(patch: Partial<typeof filters>) {
    setFilters((current) => ({ ...current, ...patch }))
    setPage(1)
  }

  function updateConfig(patch: Partial<StageConfig>) {
    setUserEdited(true)
    setDefaultConfigSaved(false)
    setConfig((prev) => ({ ...prev, ...patch }))
  }

  useEffect(() => {
    let cancelled = false

    let timer: number
    const loadPage = async () => {
      try {
        const data = await listTasks(PAGE_SIZE, (page - 1) * PAGE_SIZE, filters)
        if (cancelled) return
        const lastPage = Math.max(1, Math.ceil(data.total / PAGE_SIZE))
        if (page > lastPage) {
          setPage(lastPage)
          return
        }
        setHistory({ key: historyKey, tasks: data.tasks, total: data.total, active: data.active_total })
        setHistoryError(null)
      } catch (err) {
        if (cancelled) return
        setHistoryError({ key: historyKey, message: err instanceof Error ? err.message : t.home.loadError })
      }
      timer = window.setTimeout(loadPage, 2000)
    }
    timer = window.setTimeout(loadPage, filters.q ? 200 : 0)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [filters, historyKey, page, refresh, t.home.loadError])

  useEffect(() => {
    let cancelled = false
    getTranslateProviders()
      .then((resp) => { if (!cancelled) setProviderOptions(resp.providers) })
      .catch(() => {})
    return () => { cancelled = true }
  }, [])

  function selectLocalFile(event: ChangeEvent<HTMLInputElement>) {
    setError(null)
    setLocalFile(event.target.files?.[0] || null)
  }

  function saveDefaultConfig() {
    setError(null)
    try {
      window.localStorage.setItem(
        DEFAULT_TASK_CONFIG_STORAGE_KEY,
        JSON.stringify({ ...config, drama3_long_reference: DEFAULT_STAGE_CONFIG.drama3_long_reference }),
      )
      setDefaultConfigSaved(true)
    } catch (err) {
      setDefaultConfigSaved(false)
      setError({ message: err instanceof Error ? err.message : t.home.defaultConfigSaveError, position: "bottom" })
    }
  }

  async function submitTask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (submitting) return
    const submitter = (event.nativeEvent as SubmitEvent).submitter
    const position = submitter?.getAttribute("data-submit-position") === "top" ? "top" : "bottom"
    setError(null)
    setDefaultConfigSaved(false)
    const submittedUrl = youtubeUrl.trim() || bilibiliUrl.trim()
    const submittedPath = localPath.trim().replace(/^["']|["']$/g, "")
    if (!submittedUrl && !localFile && !submittedPath) return
    setSubmitting(true)
    try {
      if (localFile) {
        await uploadLocalTask(localFile, config)
      } else if (submittedPath) {
        await createLocaldirTask(submittedPath, config)
      } else {
        await createTask(submittedUrl, config)
      }
      setPage(1)
      setRefresh((value) => value + 1)
      if (changeTab("manage")) {
        manageTabRef.current?.focus({ preventScroll: true })
      }
    } catch (err) {
      setError({ message: err instanceof Error ? err.message : t.home.createError, position })
    } finally {
      setSubmitting(false)
    }
  }

  const queued = history?.active ?? 0
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE))
  const hasUrl = Boolean(youtubeUrl.trim() || bilibiliUrl.trim())
  const hasLocalFile = Boolean(localFile)
  const hasLocalPath = Boolean(localPath.trim())
  const canSubmit = Boolean((hasUrl || hasLocalFile || hasLocalPath) && !submitting)

  function renderSubmitButton(position: "top" | "bottom") {
    return (
      <Button type="submit" data-submit-position={position} disabled={!canSubmit}>
        {(hasLocalFile || hasLocalPath) ? <Upload className="size-4" /> : <Play className="size-4" />}
        {submitting ? t.home.submitting : t.home.createTask}
      </Button>
    )
  }

  const errorNotice = error?.message && (
    <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
      {error.message}
    </div>
  )

  const sectionLabelKey: Record<string, string> = {
    separate: t.home.separateModeLabel,
    translate: t.home.groupTranslate,
    asr: t.home.groupAsr,
    asr_fix: t.home.groupAsrFix,
    tts: t.home.groupTts,
    merge_video: t.home.groupMergeVideo,
  }

  return (
    <main className="min-h-screen bg-[linear-gradient(135deg,#fff5f5_0%,#f2fbff_48%,#fff4fa_100%)] text-foreground">
      <Tabs.Root value={activeTab} onValueChange={changeTab} className="mx-auto flex w-full max-w-4xl flex-col gap-6 px-4 py-6 sm:px-6 lg:px-8">
        <AppHeader />

        <Tabs.List aria-label={t.home.taskTabs} className="inline-flex w-fit gap-1 rounded-xl bg-muted p-1">
          <Tabs.Tab value="create" className={buttonVariants({ variant: activeTab === "create" ? "default" : "ghost", size: "lg" })}>
            {t.home.createTitle}
          </Tabs.Tab>
          <Tabs.Tab ref={manageTabRef} value="manage" className={buttonVariants({ variant: activeTab === "manage" ? "default" : "ghost", size: "lg" })}>
            {t.home.manageTasks}
          </Tabs.Tab>
        </Tabs.List>

        {/* 保留表单节点，切换页签时已选择的本地文件仍可继续提交。 */}
        <Tabs.Panel value="create" keepMounted render={<Card />}>
          <CardContent>
            <form onSubmit={submitTask} className="space-y-6">
              <div className="space-y-2">
                <div className="flex justify-end">{renderSubmitButton("top")}</div>
                {error?.position === "top" && errorNotice}
              </div>

              {/* Input source */}
              <div className="space-y-4">
                <div className="space-y-2">
                  <Label htmlFor="youtube-url">{t.home.youtubeLabel}</Label>
                  <Input
                    id="youtube-url"
                    value={youtubeUrl}
                    onChange={(event) => setYoutubeUrl(event.target.value)}
                    placeholder="https://www.youtube.com/watch?v=..."
                    disabled={Boolean(bilibiliUrl.trim()) || hasLocalFile || hasLocalPath}
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="bilibili-url">{t.home.bilibiliLabel}</Label>
                  <Input
                    id="bilibili-url"
                    value={bilibiliUrl}
                    onChange={(event) => setBilibiliUrl(event.target.value)}
                    placeholder="https://www.bilibili.com/video/BV..."
                    disabled={Boolean(youtubeUrl.trim()) || hasLocalFile || hasLocalPath}
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="local-video">{t.home.localVideoLabel}</Label>
                  <Input
                    ref={fileInputRef}
                    id="local-video"
                    type="file"
                    accept="video/*,.mp4,.mov,.m4v,.mkv,.webm,.avi,.flv,.wmv"
                    onChange={selectLocalFile}
                    disabled={hasUrl || hasLocalPath}
                  />
                </div>
                <div className="space-y-2">
                  <Label htmlFor="local-path">{t.home.localDirLabel}</Label>
                  <Input
                    id="local-path"
                    value={localPath}
                    onChange={(event) => setLocalPath(event.target.value)}
                    placeholder={t.home.localDirPlaceholder}
                    disabled={hasUrl || hasLocalFile}
                  />
                </div>
              </div>

              {/* 阶段配置分区：优先由后端 Schema 动态渲染，加载前或离线时回退本地注册表 */}
              {schema?.stages?.length ? (
                schema.stages.map((section) => {
                  if (!section.fields.length) return null
                  return (
                    <div key={section.stage} className="space-y-3">
                      <div className="flex items-center gap-2">
                        <Separator className="flex-1" />
                        <span className="text-xs font-medium text-muted-foreground">
                          {localizedText(section.label, language)}
                        </span>
                        <Separator className="flex-1" />
                      </div>
                      {section.fields.map((field) => (
                        <TaskConfigSchemaField
                          key={field.id}
                          field={field}
                          config={config}
                          onChange={updateConfig}
                        />
                      ))}
                    </div>
                  )
                })
              ) : (
                CREATE_SECTION_STAGES.map((stage) => {
                  const fields = STAGE_FIELDS[stage]
                  if (!fields || fields.length === 0) return null
                  return (
                    <div key={stage} className="space-y-3">
                      <div className="flex items-center gap-2">
                        <Separator className="flex-1" />
                        <span className="text-xs font-medium text-muted-foreground">
                          {sectionLabelKey[stage]}
                        </span>
                        <Separator className="flex-1" />
                      </div>
                      {fields.map((field, i) => (
                        <div key={i}>
                          {field.render({ config, onChange: updateConfig, providerOptions })}
                        </div>
                      ))}
                    </div>
                  )
                })
              )}

              <div className="flex items-center justify-between gap-3">
                <div className="min-h-5 text-xs text-muted-foreground">
                  {defaultConfigSaved ? (
                    <span className="text-emerald-700">{t.home.defaultConfigSaved}</span>
                  ) : queued > 0 ? (
                    <span>{activeTasksText(queued)}</span>
                  ) : null}
                </div>
                <div className="flex flex-wrap justify-end gap-2">
                  <Button type="button" variant="outline" onClick={saveDefaultConfig}>
                    <Save className="size-4" />
                    {t.home.saveDefaultConfig}
                  </Button>
                  {renderSubmitButton("bottom")}
                </div>
              </div>
            </form>

            {error?.position === "bottom" && <div className="mt-4">{errorNotice}</div>}
          </CardContent>
        </Tabs.Panel>

        <Tabs.Panel value="manage" render={<Card />}>
          <CardHeader>
            <CardTitle>{t.home.taskHistory}{result && ` (${total})`}</CardTitle>
            <div className="mt-2 space-y-3">
              <Input type="search" aria-label={t.home.searchTasks} placeholder={t.home.searchTasks}
                value={filters.q} onChange={(event) => changeFilters({ q: event.target.value })} />
              <div className="flex flex-wrap items-end gap-3">
                {[
                  { key: "status", label: t.home.filterStatus, options: [
                    ["", t.home.allStatuses], ...TASK_STATUSES.map((s) => [s, statusLabel(s)]),
                  ] },
                  { key: "stage", label: t.home.filterStage, options: [
                    ["", t.home.allStages], ...Object.entries(t.stages),
                  ] },
                  { key: "direction", label: t.home.localDirectionLabel, options: [
                    ["", t.home.allDirections],
                    ...SUPPORTED_DIRECTIONS.map((d) => [d, t.home[directionLabelKeys[d]]]),
                  ] },
                  { key: "sort", label: t.home.sortTasks, options: [
                    ["newest", t.home.newest], ["updated", t.home.recentlyUpdated], ["oldest", t.home.oldest],
                    ["finished", t.home.lastFinished], ["title", t.home.byTitle],
                    ["longest", t.home.longest], ["shortest", t.home.shortest],
                  ] },
                ].map(({ key, label, options }) => (
                  <div key={key} className="flex flex-col gap-1 text-xs text-muted-foreground">
                    <label htmlFor={`history-${key}`}>{label}</label>
                    <select id={`history-${key}`} className="h-8 rounded-lg border border-input bg-background px-2 text-sm text-foreground"
                      value={filters[key as keyof typeof filters]}
                      onChange={(event) => changeFilters({ [key]: event.target.value })}>
                      {options.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
                    </select>
                  </div>
                ))}
                {(hasFilters || filters.sort !== "newest") && (
                  <Button variant="ghost" size="sm" onClick={() => changeFilters(DEFAULT_FILTERS)}>{t.home.resetView}</Button>
                )}
              </div>
            </div>
          </CardHeader>
          <CardContent className="px-0">
            {listError && <p role="alert" className="px-6 py-2 text-sm text-red-700">{listError}</p>}
            {!result && listError ? null : tasks.length === 0 ? (
              <div className="px-6 py-12 text-center text-sm text-muted-foreground">
                {!result ? t.common.loading : hasFilters ? t.home.noMatches : t.home.empty}
              </div>
            ) : (
              <ul className="flex flex-col">
                {tasks.map((item) => (
                  <li key={item.id} className="border-b border-border/60 last:border-b-0">
                    <Link
                      href={`/tasks/${item.id}`}
                      className="flex w-full items-center gap-3 px-6 py-3 text-sm transition-colors hover:bg-muted/60"
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-left font-medium text-zinc-900">
                          {item.title || shortUrl(item.url)}
                        </p>
                        <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                          <Badge className={statusBadgeClass(item.status)}>{statusLabel(item.status)}</Badge>
                          {item.direction && <span>{t.home[directionLabelKeys[item.direction]]}</span>}
                          <span>{item.duration_seconds != null
                            ? `${t.home.videoDuration} ${formatDuration(item.duration_seconds)}`
                            : t.home.unknownDuration}</span>
                          <span>{filters.sort === "updated"
                            ? `${t.home.updatedAt} · ${formatTime(item.updated_at)}`
                            : filters.sort === "finished" && item.completed_at
                              ? `${t.task.completed} · ${formatTime(item.completed_at)}`
                              : formatTime(item.created_at)}</span>
                          {item.current_stage && item.current_stage !== "done" ? (
                            <span>· {stageLabel(item.current_stage)}</span>
                          ) : null}
                        </div>
                      </div>
                      <ChevronRight className="size-4 shrink-0 text-muted-foreground" />
                    </Link>
                  </li>
                ))}
              </ul>
            )}
            {totalPages > 1 && (
              <div className="flex flex-wrap items-center justify-center gap-1 border-t border-border/60 px-6 py-3">
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={page <= 1}
                  onClick={() => setPage(page - 1)}
                >
                  {t.home.paginationPrev}
                </Button>
                {getPageNumbers(page, totalPages).map((p, i) =>
                  p === "..." ? (
                    <span key={`dots-${i}`} className="px-2 text-xs text-muted-foreground">...</span>
                  ) : (
                    <Button
                      key={p}
                      variant={p === page ? "default" : "ghost"}
                      size="sm"
                      className="min-w-[2.25rem]"
                      onClick={() => setPage(p)}
                    >
                      {p}
                    </Button>
                  )
                )}
                <Button
                  variant="ghost"
                  size="sm"
                  disabled={page >= totalPages}
                  onClick={() => setPage(page + 1)}
                >
                  {t.home.paginationNext}
                </Button>
              </div>
            )}
            {total > 0 && (
              <div className="px-6 py-2 text-center text-xs text-muted-foreground">
                {paginationTotalText(total)} · {paginationPageInfoText(page, totalPages || 1)}
              </div>
            )}
          </CardContent>
        </Tabs.Panel>
      </Tabs.Root>
    </main>
  )
}
