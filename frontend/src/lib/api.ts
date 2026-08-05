/** Typed REST client for the FastAPI backend. */

import { API_BASE } from './config'
import type {
  DetectionPage,
  DetectionResponse,
  HealthResponse,
  LineConfig,
  ModelInfo,
  SessionInfo,
  StatsSummary,
  TimeBucket,
} from '../types/api'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly url: string,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

/**
 * `fetch` with JSON handling, timeouts and useful errors.
 *
 * A request that hangs forever is worse than one that fails, so every call is
 * bounded by an AbortController.
 */
async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 15_000): Promise<T> {
  const url = `${API_BASE}${path}`
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)

  try {
    const response = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: { Accept: 'application/json', ...init.headers },
    })

    if (!response.ok) {
      // FastAPI returns {"detail": ...}; fall back to the status text.
      let detail = response.statusText
      try {
        const body = await response.json()
        if (typeof body?.detail === 'string') detail = body.detail
      } catch {
        /* response had no JSON body */
      }
      throw new ApiError(detail, response.status, url)
    }

    if (response.status === 204) return undefined as T
    return (await response.json()) as T
  } catch (error) {
    if (error instanceof ApiError) throw error
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new ApiError(`Request timed out after ${timeoutMs}ms`, 408, url)
    }
    throw new ApiError(error instanceof Error ? error.message : 'Network error', 0, url)
  } finally {
    clearTimeout(timer)
  }
}

/* --------------------------------------------------------------- system --- */

export const getHealth = () => request<HealthResponse>('/api/health', {}, 5000)
export const getModelInfo = () => request<ModelInfo>('/api/model')

/* ------------------------------------------------------------ detection --- */

/** Single-frame detection over HTTP — the fallback when WebSocket is unavailable. */
export async function detectFrame(
  blob: Blob,
  options: {
    sessionId: string
    confidence?: number
    iou?: number
    returnImage?: boolean
    classes?: number[]
    line?: LineConfig
  },
): Promise<DetectionResponse> {
  const form = new FormData()
  form.append('file', blob, 'frame.jpg')
  form.append('session_id', options.sessionId)
  form.append('return_image', String(options.returnImage ?? true))
  if (options.confidence !== undefined) form.append('confidence', String(options.confidence))
  if (options.iou !== undefined) form.append('iou', String(options.iou))
  if (options.classes?.length) form.append('classes', options.classes.join(','))
  if (options.line) form.append('line', JSON.stringify(options.line))

  return request<DetectionResponse>('/api/detect', { method: 'POST', body: form })
}

/* -------------------------------------------------------------- session --- */

export const getSession = (sessionId: string) =>
  request<SessionInfo>(`/api/detect/sessions/${encodeURIComponent(sessionId)}`)

export const resetSession = (sessionId: string) =>
  request<SessionInfo>(`/api/detect/sessions/${encodeURIComponent(sessionId)}/reset`, {
    method: 'POST',
  })

export const setSessionLine = (sessionId: string, line: LineConfig) =>
  request<SessionInfo>(`/api/detect/sessions/${encodeURIComponent(sessionId)}/line`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(line),
  })

/* ---------------------------------------------------------------- stats --- */

export function getDetectionHistory(params: {
  limit?: number
  offset?: number
  sessionId?: string
  objectName?: string
  minutes?: number
} = {}): Promise<DetectionPage> {
  const query = new URLSearchParams()
  if (params.limit !== undefined) query.set('limit', String(params.limit))
  if (params.offset !== undefined) query.set('offset', String(params.offset))
  if (params.sessionId) query.set('session_id', params.sessionId)
  if (params.objectName) query.set('object_name', params.objectName)
  if (params.minutes !== undefined) query.set('minutes', String(params.minutes))

  return request<DetectionPage>(`/api/stats/detections?${query}`)
}

export function getSummary(params: { sessionId?: string; minutes?: number } = {}) {
  const query = new URLSearchParams()
  if (params.sessionId) query.set('session_id', params.sessionId)
  if (params.minutes !== undefined) query.set('minutes', String(params.minutes))
  return request<StatsSummary>(`/api/stats/summary?${query}`)
}

export function getTimeline(params: {
  minutes?: number
  bucketSeconds?: number
  sessionId?: string
} = {}) {
  const query = new URLSearchParams()
  query.set('minutes', String(params.minutes ?? 15))
  query.set('bucket_seconds', String(params.bucketSeconds ?? 30))
  if (params.sessionId) query.set('session_id', params.sessionId)
  return request<TimeBucket[]>(`/api/stats/timeline?${query}`)
}

export const getCrossings = (sessionId?: string) =>
  request<Record<string, Record<string, number>>>(
    `/api/stats/crossings${sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : ''}`,
  )

export function clearHistory(sessionId?: string): Promise<void> {
  const query = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : ''
  return request<void>(`/api/stats/detections${query}`, { method: 'DELETE' })
}
