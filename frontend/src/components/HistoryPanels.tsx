/** Database-backed panels: detection history table and the activity chart. */

import { classColor, formatCompact, formatPercent, formatTime, titleCase } from '../lib/format'
import type { ClassSummary, DetectionRecord, TimeBucket } from '../types/api'
import { EmptyState, Panel, Spinner } from './ui'

/* --------------------------------------------------------------- history -- */

export function DetectionHistoryPanel({
  records,
  total,
  loading,
  onClear,
}: {
  records: DetectionRecord[]
  total: number
  loading: boolean
  onClear: () => void
}) {
  return (
    <Panel
      title="Detection history"
      action={
        <div className="flex items-center gap-2">
          {loading && <Spinner />}
          <span className="text-[0.65rem] text-slate-500">
            {formatCompact(total)} rows in SQLite
          </span>
          <button
            type="button"
            onClick={onClear}
            className="rounded px-2 py-1 text-[0.65rem] text-slate-500 transition-colors hover:bg-surface-800 hover:text-bad"
          >
            Clear
          </button>
        </div>
      }
      bodyClassName="p-0"
    >
      {records.length === 0 ? (
        <EmptyState
          icon="🗄"
          message="No detections stored yet. Start detection — anything above the confidence floor is persisted."
        />
      ) : (
        <div className="max-h-72 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 z-10 bg-surface-900/95 backdrop-blur">
              <tr className="text-[0.65rem] uppercase tracking-wider text-slate-500">
                <th className="px-4 py-2 font-medium">Time</th>
                <th className="px-4 py-2 font-medium">Object</th>
                <th className="px-4 py-2 text-right font-medium">Confidence</th>
                <th className="px-4 py-2 text-right font-medium">Track</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-surface-800/70">
              {records.map((record) => (
                <tr key={record.id} className="transition-colors hover:bg-surface-850/50">
                  <td className="px-4 py-1.5 font-mono text-[0.7rem] text-slate-500">
                    {formatTime(record.timestamp)}
                  </td>
                  <td className="px-4 py-1.5">
                    <span className="flex items-center gap-1.5 text-slate-300">
                      <span
                        className="h-1.5 w-1.5 rounded-full"
                        style={{ backgroundColor: colorForName(record.object_name) }}
                      />
                      {titleCase(record.object_name)}
                    </span>
                  </td>
                  <td className="px-4 py-1.5 text-right">
                    <ConfidenceBar value={record.confidence} />
                  </td>
                  <td className="px-4 py-1.5 text-right font-mono text-[0.7rem] text-slate-600">
                    {record.track_id !== null ? `#${record.track_id}` : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  )
}

function ConfidenceBar({ value }: { value: number }) {
  const tone = value >= 0.8 ? 'bg-good' : value >= 0.6 ? 'bg-warn' : 'bg-slate-500'
  return (
    <span className="inline-flex items-center justify-end gap-2">
      <span className="h-1 w-10 overflow-hidden rounded-full bg-surface-800">
        <span className={`block h-full rounded-full ${tone}`} style={{ width: `${value * 100}%` }} />
      </span>
      <span className="stat-value w-8 text-[0.7rem] text-slate-400">{formatPercent(value)}</span>
    </span>
  )
}

/* -------------------------------------------------------------- activity -- */

export function ActivityPanel({ buckets }: { buckets: TimeBucket[] }) {
  const maximum = Math.max(1, ...buckets.map((bucket) => bucket.count))

  return (
    <Panel
      title="Activity"
      action={<span className="text-[0.65rem] text-slate-500">last 15 min</span>}
      bodyClassName="p-4"
    >
      {buckets.length === 0 ? (
        <EmptyState message="No activity recorded in the last 15 minutes" />
      ) : (
        <>
          <div className="flex h-24 items-end gap-[2px]" role="img" aria-label="Detections over time">
            {buckets.map((bucket) => (
              <div
                key={bucket.bucket}
                title={`${formatTime(bucket.bucket)} — ${bucket.count} detections`}
                className="flex-1 rounded-t-sm bg-accent/60 transition-colors hover:bg-accent"
                style={{ height: `${Math.max(3, (bucket.count / maximum) * 100)}%` }}
              />
            ))}
          </div>
          <div className="mt-2 flex justify-between text-[0.65rem] text-slate-600">
            <span>{formatTime(buckets[0].bucket)}</span>
            <span className="stat-value">peak {maximum}</span>
            <span>{formatTime(buckets[buckets.length - 1].bucket)}</span>
          </div>
        </>
      )}
    </Panel>
  )
}

/* --------------------------------------------------------------- summary -- */

export function ClassSummaryPanel({ summary }: { summary: ClassSummary[] }) {
  const maximum = Math.max(1, ...summary.map((entry) => entry.total))

  return (
    <Panel
      title="All-time totals"
      action={<span className="text-[0.65rem] text-slate-500">{summary.length} classes</span>}
      bodyClassName="p-4"
    >
      {summary.length === 0 ? (
        <EmptyState message="Nothing recorded yet" />
      ) : (
        <ul className="space-y-2.5">
          {summary.slice(0, 8).map((entry) => (
            <li key={entry.object_name}>
              <div className="mb-1 flex items-baseline justify-between gap-2">
                <span className="truncate text-xs text-slate-300">
                  {titleCase(entry.object_name)}
                </span>
                <span className="flex shrink-0 items-baseline gap-2">
                  <span className="text-[0.65rem] text-slate-600">
                    avg {formatPercent(entry.avg_confidence)}
                  </span>
                  <span className="stat-value text-sm text-slate-100">
                    {formatCompact(entry.total)}
                  </span>
                </span>
              </div>
              <div className="h-1 overflow-hidden rounded-full bg-surface-800">
                <div
                  className="h-full rounded-full"
                  style={{
                    width: `${(entry.total / maximum) * 100}%`,
                    backgroundColor: colorForName(entry.object_name),
                  }}
                />
              </div>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  )
}

/**
 * Colour for a class we only know by name.
 *
 * The history table comes from the database and carries no class id, so derive
 * a stable index by hashing the name. Same name always gets the same colour.
 */
function colorForName(name: string): string {
  let hash = 0
  for (let index = 0; index < name.length; index += 1) {
    hash = (hash * 31 + name.charCodeAt(index)) | 0
  }
  return classColor(Math.abs(hash))
}
