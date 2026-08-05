/** Live statistics panels: performance, per-class counts, and line crossings. */

import { COUNTING_CLASSES } from '../lib/config'
import {
  classColor,
  formatCompact,
  formatFps,
  formatMs,
  formatPercent,
  fpsTone,
  titleCase,
} from '../lib/format'
import type { ClassCount, Detection, LineCounts, PerformanceStats } from '../types/api'
import { Badge, EmptyState, Panel, Stat } from './ui'

/* ---------------------------------------------------------- performance -- */

export function PerformancePanel({
  performance,
  latencyMs,
  droppedFrames,
  activeObjects,
}: {
  performance: PerformanceStats | null
  latencyMs: number
  droppedFrames: number
  activeObjects: number
}) {
  const fps = performance?.fps ?? 0
  const tone = { good: 'good', fair: 'warn', poor: 'bad' }[fpsTone(fps)] as
    | 'good'
    | 'warn'
    | 'bad'

  return (
    <Panel
      title="Performance"
      action={
        droppedFrames > 0 ? <Badge tone="warn">{droppedFrames} dropped</Badge> : undefined
      }
      bodyClassName="p-3"
    >
      <div className="grid grid-cols-2 gap-2">
        <Stat label="Server FPS" value={formatFps(fps)} tone={tone} hint="30-frame average" />
        <Stat
          label="Objects"
          value={activeObjects}
          tone="accent"
          hint="in the current frame"
        />
        <Stat
          label="Inference"
          value={performance ? formatMs(performance.inference_ms) : '—'}
          hint="model forward pass"
        />
        <Stat
          label="Round trip"
          value={latencyMs ? `${latencyMs} ms` : '—'}
          hint="capture → result"
        />
      </div>

      {performance && (
        <>
          <TimingBreakdown performance={performance} />
          <div className="mt-2 flex items-center justify-between text-[0.65rem] text-slate-600">
            <span>Frames processed</span>
            <span className="stat-value text-slate-500">
              {formatCompact(performance.frames_processed)}
            </span>
          </div>
        </>
      )}
    </Panel>
  )
}

/** Stacked bar showing where each millisecond of server time went. */
function TimingBreakdown({ performance }: { performance: PerformanceStats }) {
  const segments = [
    { label: 'Pre-process', value: performance.preprocess_ms, color: '#60a5fa' },
    { label: 'Inference', value: performance.inference_ms, color: '#38bdf8' },
    { label: 'Post-process (NMS)', value: performance.postprocess_ms, color: '#818cf8' },
    { label: 'Annotate + encode', value: performance.annotate_ms, color: '#a78bfa' },
  ]
  const total = segments.reduce((sum, segment) => sum + segment.value, 0)
  if (total <= 0) return null

  return (
    <div className="mt-3">
      <div className="mb-1.5 flex items-center justify-between text-[0.65rem] text-slate-500">
        <span>Server time breakdown</span>
        <span className="stat-value">{formatMs(total)}</span>
      </div>
      <div className="flex h-1.5 overflow-hidden rounded-full bg-surface-800">
        {segments.map((segment) => (
          <div
            key={segment.label}
            title={`${segment.label}: ${formatMs(segment.value)}`}
            style={{
              width: `${(segment.value / total) * 100}%`,
              backgroundColor: segment.color,
            }}
          />
        ))}
      </div>
      <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-0.5">
        {segments.map((segment) => (
          <span
            key={segment.label}
            className="flex items-center gap-1 text-[0.6rem] text-slate-500"
          >
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{ backgroundColor: segment.color }}
            />
            {segment.label}
          </span>
        ))}
      </div>
    </div>
  )
}

/* ------------------------------------------------------- object counting -- */

export function ObjectCountPanel({
  counts,
  detections,
}: {
  counts: ClassCount[]
  detections: Detection[]
}) {
  const maximum = Math.max(1, ...counts.map((count) => count.count))

  /** Best confidence seen per class in this frame, for the secondary readout. */
  const bestConfidence = new Map<string, number>()
  for (const detection of detections) {
    const current = bestConfidence.get(detection.class_name) ?? 0
    if (detection.confidence > current) {
      bestConfidence.set(detection.class_name, detection.confidence)
    }
  }

  const totalObjects = counts.reduce((sum, count) => sum + count.count, 0)

  return (
    <Panel
      title="Objects in frame"
      action={<Badge tone="accent">{totalObjects}</Badge>}
      bodyClassName="p-3"
    >
      {counts.length === 0 ? (
        <EmptyState icon="🔍" message="No objects detected in the current frame" />
      ) : (
        <ul className="space-y-2">
          {counts.map((count) => {
            const classId =
              detections.find((d) => d.class_name === count.class_name)?.class_id ?? 0
            const confidence = bestConfidence.get(count.class_name) ?? 0

            return (
              <li key={count.class_name}>
                <div className="mb-1 flex items-baseline justify-between gap-2">
                  <span className="flex items-center gap-1.5 truncate text-xs text-slate-300">
                    <span
                      className="h-2 w-2 shrink-0 rounded-full"
                      style={{ backgroundColor: classColor(classId) }}
                    />
                    {titleCase(count.class_name)}
                  </span>
                  <span className="flex shrink-0 items-baseline gap-1.5">
                    <span className="text-[0.65rem] text-slate-600">
                      {formatPercent(confidence)}
                    </span>
                    <span className="stat-value text-sm text-slate-100">{count.count}</span>
                  </span>
                </div>
                <div className="h-1 overflow-hidden rounded-full bg-surface-800">
                  <div
                    className="h-full rounded-full transition-[width] duration-200"
                    style={{
                      width: `${(count.count / maximum) * 100}%`,
                      backgroundColor: classColor(classId),
                    }}
                  />
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </Panel>
  )
}

/* ------------------------------------------------------------- crossings -- */

export function LineCounterPanel({
  lineCounts,
  enabled,
}: {
  lineCounts: LineCounts
  enabled: boolean
}) {
  return (
    <Panel
      title="Line crossings"
      action={
        enabled ? (
          <Badge tone="accent">{lineCounts.grand_total} total</Badge>
        ) : (
          <Badge>disabled</Badge>
        )
      }
      bodyClassName="p-3"
    >
      {!enabled ? (
        <EmptyState icon="⏸" message="Enable the counting line to start counting crossings" />
      ) : (
        <>
          <div className="grid grid-cols-3 gap-2">
            {COUNTING_CLASSES.map((className) => (
              <div
                key={className}
                className="rounded-lg border border-surface-700/50 bg-surface-850/60 px-2 py-2 text-center"
              >
                <div className="truncate text-[0.6rem] uppercase tracking-wider text-slate-500">
                  {className === 'motorcycle' ? 'moto' : className}
                </div>
                <div className="stat-value mt-0.5 text-lg text-slate-100">
                  {lineCounts.total[className] ?? 0}
                </div>
                <div className="mt-0.5 flex justify-center gap-2 text-[0.6rem] text-slate-600">
                  <span title="Crossed in direction A">↑{lineCounts.up[className] ?? 0}</span>
                  <span title="Crossed in direction B">↓{lineCounts.down[className] ?? 0}</span>
                </div>
              </div>
            ))}
          </div>

          <p className="mt-3 text-[0.65rem] leading-snug text-slate-600">
            Each object is counted once, the moment its tracked path crosses the line. Direction
            comes from which side it approached from.
          </p>
        </>
      )}
    </Panel>
  )
}
