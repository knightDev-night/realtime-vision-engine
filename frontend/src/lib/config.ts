/**
 * Runtime configuration and shared constants.
 *
 * In development, Vite proxies `/api` and `/ws` to the backend (see
 * vite.config.ts), so the defaults below are relative paths and no CORS
 * configuration is needed. Set `VITE_API_BASE` to point at a different host.
 */

/** Base URL for REST calls. Empty string = same origin (proxied). */
export const API_BASE: string = import.meta.env.VITE_API_BASE ?? ''

/**
 * WebSocket URL for the detection stream.
 *
 * Built from the page's own origin so it automatically picks `wss://` on an
 * HTTPS deployment — a hard-coded `ws://` breaks silently under HTTPS because
 * browsers block mixed content.
 */
export function websocketUrl(sessionId: string): string {
  const explicit = import.meta.env.VITE_WS_BASE
  if (explicit) return `${explicit}/ws/detect?session_id=${encodeURIComponent(sessionId)}`

  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${protocol}//${window.location.host}/ws/detect?session_id=${encodeURIComponent(sessionId)}`
}

/** COCO classes the virtual line counts. Must match COUNTING_CLASSES on the backend. */
export const COUNTING_CLASSES = ['person', 'car', 'motorcycle'] as const

/**
 * Frequently-useful COCO ids for the quick class filter.
 * The full 80-class list comes from `GET /api/model` at runtime.
 */
export const CLASS_PRESETS: Record<string, number[]> = {
  'All classes': [],
  'People only': [0],
  'Vehicles': [1, 2, 3, 5, 7],
  'Traffic (people + vehicles)': [0, 1, 2, 3, 5, 7],
  'Animals': [14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
}

/** JPEG quality used when capturing a webcam frame to send upstream. */
export const CAPTURE_QUALITY = 0.7

/** Longest edge of an outgoing frame, in pixels. */
export const CAPTURE_MAX_EDGE = 640

/** Rows shown in the detection history table. */
export const HISTORY_PAGE_SIZE = 25

/** How often the dashboard refreshes database-backed panels, in ms. */
export const STATS_POLL_INTERVAL = 4000

/** A stable per-tab session id, so a reload does not orphan server state. */
export function getSessionId(): string {
  const KEY = 'yolo-dashboard-session-id'
  const existing = sessionStorage.getItem(KEY)
  if (existing) return existing

  const generated =
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID().slice(0, 8)
      : Math.random().toString(36).slice(2, 10)

  sessionStorage.setItem(KEY, generated)
  return generated
}
