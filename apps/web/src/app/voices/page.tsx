"use client"

import { AppHeader } from "@/components/app-header"
import { IndexVoiceManager } from "@/components/index-voice-manager"
import { useI18n } from "@/lib/i18n"

export default function VoicesPage() {
  const { t } = useI18n()

  return (
    <main className="min-h-screen bg-[linear-gradient(135deg,#fff5f5_0%,#f2fbff_48%,#fff4fa_100%)] text-foreground">
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-6 px-4 py-6 sm:px-6 lg:px-8">
        <AppHeader backHref="/" />
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">{t.voices.title}</h1>
        <IndexVoiceManager />
      </div>
    </main>
  )
}
