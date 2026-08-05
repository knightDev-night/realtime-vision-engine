/**
 * Dashboard root — owns the app state and wires the hooks to the panels.
 *
 * Data flows in one direction:
 *
 *   useWebcam  ──frame──▶ useDetectionStream ──WebSocket──▶ FastAPI
 *                                │
 *                          DetectionResponse
 *                                │
 *                    ┌───────────┴────────────┐
 *              VideoStage                StatsPanels
 *
 * `useStats` polls the database endpoints separately, on a slower cadence.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'
import { Header } from './components/Header'
import { ControlPanel, type ControlState } from './components/ControlPanel'
import { VideoStage } from './components/VideoStage'
import {
  LineCounterPanel,
  ObjectCountPanel,
  PerformancePanel,
} from './components/StatsPanels'
import {
  ActivityPanel,
  ClassSummaryPanel,
  DetectionHistoryPanel,
} from './components/HistoryPanels'
import { useDetectionStream } from './hooks/useDetectionStream'
import { useStats } from './hooks/useStats'
import { useWebcam } from './hooks/useWebcam'
import { clearHistory, getHealth } from './lib/api'
import { getSessionId } from './lib/config'
import type { LineConfig } from './types/api'

const DEFAULT_LINE: LineConfig = {
  start: { x: 0.05, y: 0.55 },
  end: { x: 0.95, y: 0.55 },
  enabled: true,
}

const DEFAULT_CONTROLS: ControlState = {
  confidence: 0.35,
  iou: 0.45,
  maxFps: 15,
  classes: [],
  renderMode: 'client',
  showLabels: true,
  line: DEFAULT_LINE,
}

export default function App() {
  const sessionId = useMemo(getSessionId, [])
  const [controls, setControls] = useState<ControlState>(DEFAULT_CONTROLS)
  const [backendReachable, setBackendReachable] = useState<boolean | null>(null)

  const webcam = useWebcam()

  const stream = useDetectionStream({
    sessionId,
    captureFrame: webcam.captureDataUrl,
    returnImage: controls.renderMode === 'server',
    confidence: controls.confidence,
    iou: controls.iou,
    classes: controls.classes,
    line: controls.line,
    maxFps: controls.maxFps,
  })

  const stats = useStats(sessionId)

  /* ------------------------------------------------------- health check --- */

  useEffect(() => {
    let cancelled = false
    getHealth()
      .then((health) => !cancelled && setBackendReachable(health.model_loaded))
      .catch(() => !cancelled && setBackendReachable(false))
    return () => {
      cancelled = true
    }
  }, [])

  /* ------------------------------------------------------------ actions --- */

  const updateControls = useCallback(
    (patch: Partial<ControlState>) => {
      setControls((previous) => ({ ...previous, ...patch }))

      // Push settings that the server owns; frames carry them too, but sending
      // them immediately means a paused stream still reflects the change.
      if (patch.confidence !== undefined || patch.iou !== undefined || patch.line) {
        stream.sendConfig({
          confidence: patch.confidence,
          iou: patch.iou,
          line: patch.line,
        })
      }
    },
    [stream],
  )

  const handleToggleCamera = useCallback(async () => {
    if (webcam.isActive) {
      stream.stopStreaming()
      webcam.stop()
    } else {
      await webcam.start(webcam.selectedDeviceId ?? undefined)
    }
  }, [stream, webcam])

  const handleToggleDetection = useCallback(() => {
    if (stream.isStreaming) {
      stream.stopStreaming()
    } else {
      stream.startStreaming()
    }
  }, [stream])

  const handleClearHistory = useCallback(async () => {
    await clearHistory(sessionId)
    await stats.refresh()
  }, [sessionId, stats])

  const handleResetCounters = useCallback(() => {
    stream.resetCounters()
  }, [stream])

  // Keyboard shortcuts, skipped while the user is typing in a control.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null
      if (target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName)) return

      if (event.code === 'Space') {
        event.preventDefault()
        if (webcam.isActive) handleToggleDetection()
      } else if (event.key === 'c' || event.key === 'C') {
        void handleToggleCamera()
      } else if (event.key === 'r' || event.key === 'R') {
        handleResetCounters()
      }
    }

    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [handleResetCounters, handleToggleCamera, handleToggleDetection, webcam.isActive])

  /* ------------------------------------------------------------- render --- */

  const result = stream.result
  const frameSize = result ? { width: result.width, height: result.height } : null

  return (
    <div className="min-h-screen">
      <Header
        connection={stream.state}
        isStreaming={stream.isStreaming}
        cameraActive={webcam.isActive}
        cameraStarting={webcam.isStarting}
        devices={webcam.devices}
        selectedDeviceId={webcam.selectedDeviceId}
        onSelectDevice={(deviceId) => void webcam.selectDevice(deviceId)}
        onToggleCamera={() => void handleToggleCamera()}
        onToggleDetection={handleToggleDetection}
        modelName={stream.serverInfo?.model ?? null}
        device={stream.serverInfo?.device ?? null}
        resolution={webcam.resolution}
      />

      <main className="mx-auto max-w-[1600px] px-5 py-5">
        {backendReachable === false && (
          <Alert tone="bad">
            Cannot reach the backend. Start it with{' '}
            <code className="rounded bg-surface-800 px-1 py-0.5 font-mono text-[0.7rem]">
              uvicorn app.main:app --reload
            </code>{' '}
            from the <code className="font-mono text-[0.7rem]">backend/</code> directory.
          </Alert>
        )}
        {webcam.error && <Alert tone="bad">{webcam.error}</Alert>}
        {stream.error && <Alert tone="warn">{stream.error}</Alert>}

        <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_20rem]">
          {/* ---------------------------------------------- main column --- */}
          <div className="space-y-4">
            <VideoStage
              videoRef={webcam.videoRef}
              detections={result?.detections ?? []}
              frameSize={frameSize}
              annotatedImage={result?.annotated_image ?? null}
              renderMode={controls.renderMode}
              line={controls.line}
              onLineChange={(line) => updateControls({ line })}
              showLabels={controls.showLabels}
              isActive={webcam.isActive}
              isStreaming={stream.isStreaming}
            />

            <div className="grid gap-4 md:grid-cols-3">
              <PerformancePanel
                performance={result?.performance ?? null}
                latencyMs={stream.latencyMs}
                droppedFrames={stream.droppedFrames}
                activeObjects={result?.detections.length ?? 0}
              />
              <ObjectCountPanel
                counts={result?.counts ?? []}
                detections={result?.detections ?? []}
              />
              <LineCounterPanel
                lineCounts={
                  result?.line_counts ?? { up: {}, down: {}, total: {}, grand_total: 0 }
                }
                enabled={controls.line.enabled}
              />
            </div>

            <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
              <DetectionHistoryPanel
                records={stats.history}
                total={stats.historyTotal}
                loading={stats.loading}
                onClear={() => void handleClearHistory()}
              />
              <div className="space-y-4">
                <ActivityPanel buckets={stats.timeline} />
                <ClassSummaryPanel summary={stats.summary?.by_class ?? []} />
              </div>
            </div>
          </div>

          {/* -------------------------------------------------- sidebar --- */}
          <aside className="space-y-4">
            <ControlPanel
              state={controls}
              onChange={updateControls}
              onResetCounters={handleResetCounters}
              disabled={!stream.isStreaming}
            />
            <ShortcutsCard />
          </aside>
        </div>

        <footer className="mt-8 border-t border-surface-800 pt-4 text-center text-[0.65rem] text-slate-600">
          Session <span className="font-mono text-slate-500">{sessionId}</span> · Detections are
          stored locally in SQLite · Video is processed by your own backend and never leaves your
          machine
        </footer>
      </main>
    </div>
  )
}

function Alert({ tone, children }: { tone: 'bad' | 'warn'; children: React.ReactNode }) {
  const toneClass =
    tone === 'bad'
      ? 'border-bad/40 bg-bad/10 text-bad'
      : 'border-warn/40 bg-warn/10 text-warn'

  return (
    <div className={`mb-4 rounded-lg border px-4 py-2.5 text-xs ${toneClass}`} role="alert">
      {children}
    </div>
  )
}

function ShortcutsCard() {
  const shortcuts: [string, string][] = [
    ['Space', 'Start / stop detection'],
    ['C', 'Toggle camera'],
    ['R', 'Reset counters'],
  ]

  return (
    <section className="panel p-4">
      <h2 className="panel-title mb-3">Shortcuts</h2>
      <ul className="space-y-1.5">
        {shortcuts.map(([key, description]) => (
          <li key={key} className="flex items-center justify-between text-xs">
            <span className="text-slate-500">{description}</span>
            <kbd
              className="rounded border border-surface-600 bg-surface-800 px-1.5 py-0.5
                         font-mono text-[0.65rem] text-slate-400"
            >
              {key}
            </kbd>
          </li>
        ))}
      </ul>
    </section>
  )
}
