/** Small presentation helpers shared across components. */

/**
 * Stable colour per class id, matching the backend palette in
 * `app/services/annotator.py`. The backend works in BGR (OpenCV), so these are
 * the same tuples with the channels reversed to RGB.
 */
const PALETTE: readonly [number, number, number][] = [
  [255, 56, 56], [255, 157, 151], [255, 112, 31], [255, 178, 29],
  [207, 210, 49], [72, 249, 10], [146, 204, 23], [61, 219, 134],
  [26, 147, 52], [0, 212, 187], [44, 153, 168], [0, 194, 255],
  [52, 69, 147], [100, 115, 255], [0, 24, 236], [132, 56, 255],
  [82, 0, 133], [203, 56, 255], [255, 149, 200], [255, 55, 199],
]

export function classColor(classId: number): string {
  const [r, g, b] = PALETTE[Math.abs(classId) % PALETTE.length]
  return `rgb(${r}, ${g}, ${b})`
}

export function classColorAlpha(classId: number, alpha: number): string {
  const [r, g, b] = PALETTE[Math.abs(classId) % PALETTE.length]
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}

/** 0.874 -> "87%" */
export const formatPercent = (value: number, digits = 0): string =>
  `${(value * 100).toFixed(digits)}%`

/** Milliseconds with a sensible number of digits for the magnitude. */
export const formatMs = (value: number): string =>
  value >= 100 ? `${value.toFixed(0)} ms` : `${value.toFixed(1)} ms`

export const formatFps = (value: number): string => value.toFixed(1)

/** ISO timestamp -> local wall-clock time. */
export function formatTime(iso: string): string {
  const date = new Date(iso)
  return Number.isNaN(date.getTime())
    ? '--:--:--'
    : date.toLocaleTimeString(undefined, { hour12: false })
}

export function formatRelativeTime(iso: string): string {
  const then = new Date(iso).getTime()
  if (Number.isNaN(then)) return '—'

  const seconds = Math.max(0, Math.round((Date.now() - then) / 1000))
  if (seconds < 60) return `${seconds}s ago`
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`
  if (seconds < 86_400) return `${Math.floor(seconds / 3600)}h ago`
  return `${Math.floor(seconds / 86_400)}d ago`
}

/** 1234 -> "1.2k" */
export function formatCompact(value: number): string {
  if (value < 1000) return String(value)
  if (value < 1_000_000) return `${(value / 1000).toFixed(1)}k`
  return `${(value / 1_000_000).toFixed(1)}M`
}

export const titleCase = (value: string): string =>
  value.replace(/\b\w/g, (character) => character.toUpperCase())

/** Green / amber / red banding for an FPS reading. */
export function fpsTone(fps: number): 'good' | 'fair' | 'poor' {
  if (fps >= 15) return 'good'
  if (fps >= 7) return 'fair'
  return 'poor'
}

export const clamp = (value: number, min: number, max: number): number =>
  Math.min(max, Math.max(min, value))
