"use client"

import { type PointerEvent, useEffect, useLayoutEffect, useRef, useState } from "react"
import { ExternalLink, GripVertical, Loader2, Play, Plus, Upload } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  addIndexVoiceReference,
  getIndexVoiceLibrary,
  getIndexVoiceSettings,
  prepareIndexVoicePreview,
  saveIndexVoiceSettings,
  type IndexLibraryVoice,
  type IndexVoice,
  type IndexVoiceSettings,
  type IndexVoiceSource,
} from "@/lib/api"
import { useI18n } from "@/lib/i18n"

const PAGE_SIZE = 18
const selectStyle = "h-9 min-w-0 rounded-md border bg-background px-2 text-sm focus-visible:outline-2 focus-visible:outline-ring"

type VoiceRow = {
  key: string
  reference?: IndexVoice
  voice?: IndexLibraryVoice
  source?: IndexVoiceSource
}

type VoiceView = "all" | "male" | "female"

type Preview = { key: string; kind: "official" | "index"; url?: string; error?: string }

type VoiceDrag = {
  id: string
  group: IndexVoice["group"]
  pointerId: number
  startX: number
  startY: number
  x: number
  y: number
  over: string | null
  frame: number | null
  rect: DOMRect
}

function dropTarget(drag: VoiceDrag) {
  const card = document.elementFromPoint(drag.x, drag.y)?.closest<HTMLElement>("[data-priority-voice]")
  const id = card?.dataset.priorityVoice
  return id && card?.dataset.priorityGroup === drag.group ? id : null
}


function reordered<T>(items: T[], from: number, to: number): T[] {
  if (from < 0 || to < 0 || from === to) return items
  const result = [...items]
  const [item] = result.splice(from, 1)
  result.splice(to, 0, item)
  return result
}

function positionDraggedCard(card: HTMLDivElement, drag: VoiceDrag) {
  card.style.transform = "translate3d(" + (drag.x - drag.startX) + "px, " + (drag.y - drag.startY) + "px, 0)"
}

export function IndexVoiceManager() {
  const { t } = useI18n()
  const strings = t.voices
  const [settings, setSettings] = useState<IndexVoiceSettings | null>(null)
  const [sources, setSources] = useState<IndexVoiceSource[] | null>(null)
  const [settingsError, setSettingsError] = useState<string | null>(null)
  const [libraryError, setLibraryError] = useState<string | null>(null)
  const [view, setView] = useState<VoiceView>("all")
  const [sourceId, setSourceId] = useState("")
  const [group, setGroup] = useState("")
  const [category, setCategory] = useState("")
  const [query, setQuery] = useState("")
  const [limit, setLimit] = useState(PAGE_SIZE)
  const [preview, setPreview] = useState<Preview | null>(null)
  const [preparing, setPreparing] = useState(false)
  const [referenceRequest, setReferenceRequest] = useState<{ id: string; pending: boolean; error?: string } | null>(null)
  const [dirty, setDirty] = useState(false)
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const [saveError, setSaveError] = useState("")
  const [activeDrag, setActiveDrag] = useState<{ id: string; over: string | null; rect: DOMRect } | null>(null)
  const drag = useRef<VoiceDrag | null>(null)
  const list = useRef<HTMLUListElement>(null)
  const floatingCard = useRef<HTMLDivElement>(null)
  const previousPositions = useRef<Map<string, DOMRect> | null>(null)
  const picker = useRef<HTMLInputElement>(null)
  const uploadTarget = useRef<IndexLibraryVoice | null>(null)
  const localNames: Record<string, string> = {
    default: strings.defaultVoice,
    "speaker-male.wav": strings.maleOne,
    "speaker-male-2.wav": strings.maleTwo,
    "speaker-female.wav": strings.femaleOne,
  }

  useEffect(() => {
    let ignore = false
    getIndexVoiceSettings().then((result) => {
      if (!ignore) setSettings(result)
    }).catch((error) => {
      if (!ignore) setSettingsError(error instanceof Error ? error.message : "")
    })
    getIndexVoiceLibrary().then((result) => {
      if (!ignore) setSources(result.sources)
    }).catch((error) => {
      if (!ignore) setLibraryError(error instanceof Error ? error.message : "")
    })
    return () => {
      ignore = true
      const current = drag.current
      if (current?.frame != null) cancelAnimationFrame(current.frame)
      drag.current = null
    }
  }, [])

  useLayoutEffect(() => {
    const previous = previousPositions.current
    previousPositions.current = null
    if (previous && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      for (const card of list.current?.querySelectorAll<HTMLElement>("[data-voice-card]") ?? []) {
        const before = previous.get(card.dataset.voiceCard ?? "")
        if (!before || card === floatingCard.current) continue
        card.getAnimations().forEach((animation) => animation.cancel())
        const after = card.getBoundingClientRect()
        const x = before.left - after.left
        const y = before.top - after.top
        if (Math.abs(x) < 1 && Math.abs(y) < 1) continue
        card.animate(
          [{ transform: "translate3d(" + x + "px, " + y + "px, 0)" }, { transform: "translate3d(0, 0, 0)" }],
          { duration: 220, easing: "cubic-bezier(0.22, 0.61, 0.36, 1)" },
        )
      }
    }
    const current = drag.current
    if (floatingCard.current && current) positionDraggedCard(floatingCard.current, current)
  })

  const references = settings?.voices ?? []
  const referencesByCatalog = new Map(references.map((reference) => [reference.catalog_id, reference]))
  const officialRows: VoiceRow[] = (sources ?? []).flatMap((source) => source.voices.map((voice) => ({
    key: voice.catalog_id, source, voice, reference: referencesByCatalog.get(voice.catalog_id),
  })))
  const officialById = new Map(officialRows.map((row) => [row.key, row]))
  const priorityRows = references.map((reference): VoiceRow =>
    officialById.get(reference.catalog_id ?? "") ?? { key: reference.id, reference })
  const rows = view === "all"
    ? [...priorityRows.filter((row) => !row.voice), ...officialRows]
    : priorityRows.filter(({ reference }) => reference?.group === view)
  const sourceRows = rows.filter((row) => !sourceId || (row.source?.id ?? "local") === sourceId)
  const categories = Array.from(new Set(sourceRows.flatMap(({ voice }) => voice?.categories ?? [])))
  const search = query.trim().toLocaleLowerCase()
  const matches = sourceRows.filter(({ voice, reference, source }) => {
    if (view === "all" && group && (reference?.group ?? voice?.group) !== group) return false
    if (category && !voice?.categories.includes(category)) return false
    const fields = voice ? [voice.name, voice.id, source?.name, voice.style, voice.description,
      voice.language, ...voice.categories, ...(voice.tags ?? [])] : [
      reference?.name, reference ? localNames[reference.id] : "", reference?.id, strings.localSource,
    ]
    return fields.join(" ").toLocaleLowerCase().includes(search)
  })

  const slots = matches.slice(0, limit)
  const displayRows = activeDrag
    ? reordered(slots, slots.findIndex(({ reference }) => reference?.id === activeDrag.id),
        slots.findIndex(({ reference }) => reference?.id === activeDrag.over))
    : slots
  const displayReferences = activeDrag
    ? reordered(references, references.findIndex(({ id }) => id === activeDrag.id),
        references.findIndex(({ id }) => id === activeDrag.over))
    : references

  async function addReference(voice: IndexLibraryVoice, file?: File) {
    setReferenceRequest({ id: voice.catalog_id, pending: true })
    try {
      const added = await addIndexVoiceReference(voice.catalog_id, file)
      setSettings((current) => {
        if (!current || current.voices.some(({ id }) => id === added.id)) return current
        const voices = [...current.voices]
        const femaleStart = voices.findIndex(({ group }) => group === "female")
        const position = added.group === "male" && femaleStart >= 0 ? femaleStart : voices.length
        voices.splice(position, 0, added)
        return { ...current, voices }
      })
      setReferenceRequest(null)
    } catch (error) {
      setReferenceRequest({
        id: voice.catalog_id,
        pending: false,
        error: error instanceof Error ? error.message : strings.addError,
      })
    }
  }

  function changeSettings(next: IndexVoiceSettings) {
    setSettings(next)
    setDirty(true)
    setSaved(false)
    setSaveError("")
  }

  function rememberCardPositions() {
    // 记录重排前的位置，让被挤开的卡片从旧位置平滑移到新位置。
    const cards = list.current?.querySelectorAll<HTMLElement>("[data-voice-card]") ?? []
    previousPositions.current = new Map(Array.from(cards, (card) => [
      card.dataset.voiceCard ?? "", card.getBoundingClientRect(),
    ]))
  }

  function moveVoice(from: number, to: number) {
    if (!settings || saving || from === to) return
    const voice = settings.voices[from]
    if (!voice || voice.group === "default" || settings.voices[to]?.group !== voice.group) return
    changeSettings({ ...settings, voices: reordered(settings.voices, from, to) })
  }

  function beginVoiceDrag(event: PointerEvent<HTMLButtonElement>, voice: IndexVoice) {
    if (!event.isPrimary || event.button !== 0 || saving || drag.current) return
    const card = event.currentTarget.closest("[data-voice-card]")
    if (!card || !list.current) return
    const { clientX: x, clientY: y, pointerId } = event
    // 捕获放在网格上，卡片挪动 DOM 位置时也不会中断拖动。
    list.current.setPointerCapture(pointerId)
    drag.current = {
      id: voice.id, group: voice.group, pointerId, startX: x, startY: y, x, y,
      over: null, frame: null, rect: card.getBoundingClientRect(),
    }
  }

  function trackVoiceDrag(event: PointerEvent<HTMLUListElement>) {
    const current = drag.current
    if (!current || current.pointerId !== event.pointerId) return
    current.x = event.clientX
    current.y = event.clientY
    if (current.frame !== null || Math.hypot(current.x - current.startX, current.y - current.startY) < 5) return

    setActiveDrag({ id: current.id, over: null, rect: current.rect })
    function updateTarget() {
      if (!current || drag.current !== current) return
      if (floatingCard.current) positionDraggedCard(floatingCard.current, current)

      const edge = 56
      const speed = current.y < edge
        ? -Math.min(16, (edge - current.y) / 3)
        : Math.min(16, Math.max(0, (current.y - window.innerHeight + edge) / 3))
      if (speed) window.scrollBy(0, speed)

      const target = dropTarget(current)
      const over = target === current.id ? null : target
      // 槽位 ID 固定，避免卡片换位之后反复命中被挤开的卡片。
      if (target && over !== current.over) {
        rememberCardPositions()
        current.over = over
        setActiveDrag({ id: current.id, over, rect: current.rect })
      }
      current.frame = requestAnimationFrame(updateTarget)
    }
    current.frame = requestAnimationFrame(updateTarget)
  }

  function finishVoiceDrag(event: PointerEvent<HTMLUListElement>, drop: boolean) {
    const current = drag.current
    if (!current || current.pointerId !== event.pointerId) return
    drag.current = null
    if (current.frame === null) return
    cancelAnimationFrame(current.frame)
    rememberCardPositions()
    setActiveDrag(null)
    if (!drop) return
    current.x = event.clientX
    current.y = event.clientY
    const target = dropTarget(current)
    if (target) moveVoice(references.findIndex(({ id }) => id === current.id), references.findIndex(({ id }) => id === target))
  }

  async function save() {
    if (!settings || !dirty) return
    setSaving(true)
    setSaved(false)
    setSaveError("")
    try {
      setSettings(await saveIndexVoiceSettings(settings))
      setDirty(false)
      setSaved(true)
    } catch (error) {
      setSaveError(error instanceof Error ? error.message : strings.saveError)
    } finally {
      setSaving(false)
    }
  }

  async function listenIndex(row: VoiceRow) {
    if (!row.reference) return
    if (preview?.key === row.key && preview.kind === "index") {
      setPreview(null)
      return
    }
    setPreparing(true)
    setPreview({ key: row.key, kind: "index" })
    try {
      const url = await prepareIndexVoicePreview(row.reference.id)
      setPreview((current) => current?.key === row.key && current.kind === "index" ? { ...current, url } : current)
    } catch (error) {
      setPreview((current) => current?.key === row.key && current.kind === "index"
        ? { ...current, error: error instanceof Error ? error.message : strings.indexPreviewError }
        : current)
    } finally {
      setPreparing(false)
    }
  }

  function selectView(next: VoiceView) {
    setView(next)
    setSourceId("")
    setCategory("")
    setLimit(PAGE_SIZE)
    setPreview(null)
  }

  return (
    <>
      <section aria-label={strings.dubbing} className="grid gap-3 rounded-xl border bg-card p-4 sm:p-5">
        <h2 className="font-medium">{strings.dubbing}</h2>
        {settings ? (
          <>
            <div className="flex flex-wrap items-end gap-3">
              <div className="grid w-full gap-2 sm:max-w-xs">
                <Label htmlFor="voice-manager-fixed">{strings.fixed}</Label>
                <select id="voice-manager-fixed" className={selectStyle} disabled={saving} value={settings.fixed_voice}
                  onChange={(event) => changeSettings({ ...settings, fixed_voice: event.target.value })}>
                  {!references.some((voice) => voice.id === "default") && (
                    <option value="default">{strings.defaultVoice}</option>
                  )}
                  {references.map((voice) => (
                    <option key={voice.id} value={voice.id}>{localNames[voice.id] ?? voice.name}</option>
                  ))}
                </select>
              </div>
              <Button type="button" size="lg" disabled={!dirty || saving || !!activeDrag || referenceRequest?.pending} onClick={() => void save()}>
                {saving && <Loader2 className="animate-spin" />}
                {strings.save}
              </Button>
              {saved && <span role="status" className="text-sm text-muted-foreground">{strings.saved}</span>}
            </div>
            <p className="text-xs text-muted-foreground">{strings.help}</p>
            {saveError && <p role="alert" className="text-sm text-destructive">{saveError}</p>}
          </>
        ) : settingsError !== null ? (
          <p role="alert" className="text-sm text-destructive">{settingsError || strings.settingsError}</p>
        ) : (
          <p role="status" className="text-sm text-muted-foreground">{strings.loading}</p>
        )}
      </section>

      <section aria-label={strings.title} className="grid gap-4 rounded-xl border bg-card p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex flex-wrap gap-1 rounded-lg bg-muted p-1">
            <Button type="button" size="sm" variant={view === "all" ? "outline" : "ghost"} aria-pressed={view === "all"}
              onClick={() => selectView("all")}>{strings.allVoices}</Button>
            <Button type="button" size="sm" variant={view === "male" ? "outline" : "ghost"} aria-pressed={view === "male"}
              onClick={() => selectView("male")}>{strings.malePriority}</Button>
            <Button type="button" size="sm" variant={view === "female" ? "outline" : "ghost"} aria-pressed={view === "female"}
              onClick={() => selectView("female")}>{strings.femalePriority}</Button>
          </div>
          <span role="status" className="text-xs tabular-nums text-muted-foreground">{matches.length} {strings.matches}</span>
        </div>
        <div className={view === "all"
          ? "grid gap-2 sm:grid-cols-2 lg:grid-cols-[1.5fr_1fr_.7fr_1fr]"
          : "grid gap-2 sm:grid-cols-[1.5fr_1fr_1fr]"}>
          <Input aria-label={strings.search} placeholder={strings.search} value={query}
            onChange={(event) => { setQuery(event.target.value); setLimit(PAGE_SIZE) }} />
          <select aria-label={strings.source} className={selectStyle} value={sourceId}
            onChange={(event) => { setSourceId(event.target.value); setCategory(""); setLimit(PAGE_SIZE) }}>
            <option value="">{strings.allSources}</option>
            <option value="local">{strings.localSource}</option>
            {sources?.map((source) => <option key={source.id} value={source.id}>{source.name}</option>)}
          </select>
          {view === "all" && (
            <select aria-label={strings.gender} className={selectStyle} value={group}
              onChange={(event) => { setGroup(event.target.value); setLimit(PAGE_SIZE) }}>
              <option value="">{strings.allGenders}</option>
              <option value="male">{strings.male}</option>
              <option value="female">{strings.female}</option>
            </select>
          )}
          <select aria-label={strings.category} className={selectStyle} value={category}
            onChange={(event) => { setCategory(event.target.value); setLimit(PAGE_SIZE) }}>
            <option value="">{strings.allCategories}</option>
            {categories.map((name) => <option key={name}>{name}</option>)}
          </select>
        </div>
        {view !== "all" && matches.length > 1 && (
          <p className="text-xs text-muted-foreground">{strings.dragSortHint}</p>
        )}
        {libraryError !== null && <p role="alert" className="text-sm text-destructive">{libraryError || strings.libraryError}</p>}
        {!sources && libraryError === null && view === "all" && <p role="status" className="text-sm text-muted-foreground">{strings.loading}</p>}
        {matches.length === 0 && (view === "all" ? !!sources : !!settings) && (
          <p className="text-sm text-muted-foreground">{strings.empty}</p>
        )}
        {matches.length > 0 && (
          <ul ref={list} className="grid grid-cols-1 items-stretch gap-3 sm:grid-cols-2 lg:grid-cols-3"
            onPointerMove={trackVoiceDrag}
            onPointerUp={(event) => finishVoiceDrag(event, true)}
            onPointerCancel={(event) => finishVoiceDrag(event, false)}
            onLostPointerCapture={(event) => finishVoiceDrag(event, false)}>
            {displayRows.map((row, slot) => {
              const { key, voice, reference, source } = row
              const label = voice?.name ?? (reference ? localNames[reference.id] ?? reference.name : key)
              const kind = reference?.group ?? voice?.group
              const groupLabel = kind === "male" ? strings.male : kind === "female" ? strings.female : strings.defaultVoice
              const index = reference ? references.findIndex(({ id }) => id === reference.id) : -1
              const displayIndex = reference ? displayReferences.findIndex(({ id }) => id === reference.id) : -1
              const rank = kind === "default" || displayIndex < 0 ? 0 : displayReferences.slice(0, displayIndex + 1).filter((voice) => voice.group === kind).length
              const activePreview = preview?.key === key ? preview : null
              const request = referenceRequest?.id === key ? referenceRequest : null
              const sortable = view !== "all" && reference && rank > 0 &&
                (references[index - 1]?.group === kind || references[index + 1]?.group === kind)
              const floating = activeDrag?.id === reference?.id ? activeDrag?.rect : undefined
              return (
                <li
                  key={key}
                  data-priority-voice={sortable ? slots[slot].reference?.id : undefined}
                  data-priority-group={sortable ? kind : undefined}
                  className={floating ? "flex min-w-0 flex-col rounded-xl bg-sky-50 outline outline-dashed outline-sky-300" : "flex min-w-0 flex-col"}
                  style={floating ? { minHeight: floating.height } : undefined}
                >
                  <div data-voice-card={key} ref={floating ? floatingCard : undefined}
                    className={"relative flex min-w-0 flex-1 flex-col gap-3 rounded-xl border border-border bg-card p-4 shadow-xs " +
                      (floating ? "z-40 select-none ring-2 ring-sky-400 shadow-xl " : "") +
                      (activeDrag ? "pointer-events-none" : "")}
                    style={floating ? {
                      position: "fixed",
                      top: floating.top,
                      left: floating.left,
                      width: floating.width,
                      minHeight: floating.height,
                      transform: "translate3d(0, 0, 0)",
                    } : undefined}
                  >
                    {sortable && (
                      <Button
                        type="button"
                        size="icon"
                        variant="ghost"
                        className="absolute right-3 top-3 touch-none cursor-grab select-none text-muted-foreground active:cursor-grabbing"
                        disabled={saving}
                        aria-label={strings.dragVoice + " " + label}
                        aria-keyshortcuts="ArrowUp ArrowDown"
                        title={strings.dragVoiceHelp}
                        onPointerDown={(event) => beginVoiceDrag(event, reference)}
                        onKeyDown={(event) => {
                          if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return
                          event.preventDefault()
                          moveVoice(index, index + (event.key === "ArrowUp" ? -1 : 1))
                        }}
                      >
                        <GripVertical />
                      </Button>
                    )}
                    <div className={sortable ? "min-w-0 pr-8" : "min-w-0"}>
                      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                        <h3 className="text-base font-semibold" title={voice?.id}>{label}</h3>
                        {view !== "all" && rank > 0 ? (
                          <span className="rounded bg-muted px-1.5 py-0.5 text-xs tabular-nums text-muted-foreground">{groupLabel} #{rank}</span>
                        ) : reference && view === "all" ? (
                          <span className="rounded bg-muted px-1.5 py-0.5 text-xs text-muted-foreground">{strings.added}</span>
                        ) : null}
                        {reference && settings?.fixed_voice === reference.id && (
                          <span className="rounded bg-primary/10 px-1.5 py-0.5 text-xs text-foreground">{strings.fixed}</span>
                        )}
                      </div>
                      {kind !== "default" && (
                        <p className="mt-1 break-words text-xs text-muted-foreground">
                          {[groupLabel, ...(voice?.categories ?? []), voice?.language, voice?.style].filter(Boolean).join(" · ")}
                        </p>
                      )}
                    </div>
                    {kind === "default" ? (
                      <p className="text-sm leading-relaxed text-muted-foreground">{strings.defaultUsage}</p>
                    ) : voice?.description ? (
                      <p className="text-sm leading-relaxed text-muted-foreground">{voice.description}</p>
                    ) : null}
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
                      {source ? (
                        <a href={source.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 underline-offset-4 hover:underline">
                          {source.name}<ExternalLink className="size-3" />
                        </a>
                      ) : <span>{strings.localSource}</span>}
                      {!!voice?.tags?.length && <span>{voice.tags.join(" · ")}</span>}
                    </div>
                    <div className="mt-auto flex flex-wrap items-center gap-1.5 border-t pt-3">
                      {voice && (
                        <Button type="button" variant="ghost" size="sm" aria-label={strings.officialPreview + " " + label}
                          aria-pressed={activePreview?.kind === "official"}
                          onClick={() => setPreview(activePreview?.kind === "official" ? null : { key, kind: "official", url: voice.sample_url })}>
                          <Play />{strings.officialPreview}
                        </Button>
                      )}
                      {reference ? (
                        <Button type="button" variant="outline" size="sm" disabled={preparing}
                          aria-label={strings.indexPreview + " " + label} aria-pressed={activePreview?.kind === "index"}
                          onClick={() => void listenIndex(row)}>
                          {preparing && activePreview?.kind === "index" ? <Loader2 className="animate-spin" /> : <Play />}
                          {strings.indexPreview}
                        </Button>
                      ) : voice ? (
                        <>
                          <Button type="button" variant="outline" size="sm" disabled={!settings || saving || referenceRequest?.pending}
                            aria-label={strings.useSample + " " + label} onClick={() => void addReference(voice)}>
                            {request?.pending ? <><Loader2 className="animate-spin" />{strings.adding}</> : <><Plus />{strings.useSample}</>}
                          </Button>
                          <Button type="button" variant="ghost" size="icon-sm" disabled={!settings || saving || referenceRequest?.pending}
                            aria-label={strings.addLocal + " " + label} title={strings.addLocal}
                            onClick={() => { uploadTarget.current = voice; picker.current?.click() }}>
                            <Upload />
                          </Button>
                        </>
                      ) : null}
                    </div>
                    {request?.error && <p role="alert" className="text-xs text-destructive">{request.error}</p>}
                    {activePreview?.url && !activePreview.error && (
                      <audio key={activePreview.url} src={activePreview.url} controls autoPlay
                        controlsList={activePreview.kind === "official" ? "nodownload" : undefined}
                        aria-label={(activePreview.kind === "official" ? strings.officialPreview : strings.indexPreview) + " " + label}
                        className="w-full min-w-0"
                        onError={() => setPreview((current) => current === activePreview
                          ? { ...current, error: current.kind === "official" ? strings.sampleError : strings.indexPreviewError }
                          : current)} />
                    )}
                    {activePreview?.error && <p role="alert" className="text-xs text-destructive">{activePreview.error}</p>}
                    {preparing && activePreview?.kind === "index" && !activePreview.url && !activePreview.error && (
                      <p role="status" className="text-xs text-muted-foreground">{strings.preparing}</p>
                    )}
                  </div>
                </li>
              )
            })}
          </ul>
        )}
        {matches.length > limit && (
          <Button type="button" variant="outline" className="justify-self-start" onClick={() => setLimit(limit + PAGE_SIZE)}>
            {strings.more}
          </Button>
        )}
        <input ref={picker} hidden type="file" accept=".wav,.mp3,audio/wav,audio/mpeg" onChange={(event) => {
          const file = event.target.files?.[0]
          const voice = uploadTarget.current
          uploadTarget.current = null
          event.target.value = ""
          if (file && voice) void addReference(voice, file)
        }} />
      </section>
    </>
  )
}
