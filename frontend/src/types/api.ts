/**
 * TypeScript mirrors of the backend's Pydantic schemas.
 *
 * Keep this file in sync with `backend/app/schemas/detection.py` — it is the
 * other half of the same contract.
 */

/** Box in pixel coordinates of the original frame (corner format). */
export interface BoundingBox {
  x1: number
  y1: number
  x2: number
  y2: number
}

/** A point in normalised (0–1) coordinates, so it survives resolution changes. */
export interface Point {
  x: number
  y: number
}

export interface LineConfig {
  start: Point
  end: Point
  enabled: boolean
}

export interface Detection {
  class_id: number
  class_name: string
  confidence: number
  box: BoundingBox
  /** Stable identity across frames; null until the tracker confirms the object. */
  track_id: number | null
}

export interface ClassCount {
  class_name: string
  count: number
}

export interface LineCounts {
  /** Per-class counts crossing in direction A. */
  up: Record<string, number>
  /** Per-class counts crossing in direction B. */
  down: Record<string, number>
  total: Record<string, number>
  grand_total: number
}

export interface PerformanceStats {
  fps: number
  inference_ms: number
  preprocess_ms: number
  postprocess_ms: number
  annotate_ms: number
  total_ms: number
  frames_processed: number
}

export interface DetectionResponse {
  session_id: string
  frame_id: number
  timestamp: string
  width: number
  height: number
  detections: Detection[]
  counts: ClassCount[]
  line_counts: LineCounts
  performance: PerformanceStats
  annotated_image: string | null
}

export interface SessionInfo {
  session_id: string
  frames_processed: number
  fps: number
  line: LineConfig
  line_counts: LineCounts
  active_tracks: number
  created_at: string
  last_seen_at: string
}

export interface ModelInfo {
  name: string
  task: string
  device: string
  image_size: number
  class_names: Record<string, string>
  num_classes: number
  warmed_up: boolean
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  version: string
  model_loaded: boolean
  database_ready: boolean
  uptime_seconds: number
}

export interface DetectionRecord {
  id: number
  timestamp: string
  object_name: string
  confidence: number
  session_id: string
  track_id: number | null
}

export interface DetectionPage {
  items: DetectionRecord[]
  total: number
  limit: number
  offset: number
}

export interface ClassSummary {
  object_name: string
  total: number
  avg_confidence: number
  max_confidence: number
  first_seen: string
  last_seen: string
}

export interface StatsSummary {
  total_detections: number
  unique_classes: number
  by_class: ClassSummary[]
  since: string | null
}

export interface TimeBucket {
  bucket: string
  count: number
}

/* ------------------------------------------------------------------ *
 * WebSocket protocol
 * ------------------------------------------------------------------ */

export type ServerMessage =
  | ({ type: 'ready'; session_id: string; model: string; device: string; classes: Record<string, string> })
  | ({ type: 'result' } & DetectionResponse)
  | ({ type: 'config' } & SessionInfo)
  | { type: 'pong' }
  | { type: 'dropped'; reason: string }
  | { type: 'error'; detail: string; code: string }

export type ConnectionState = 'idle' | 'connecting' | 'open' | 'closed' | 'error'

/** How bounding boxes are rendered. */
export type RenderMode =
  /** Draw boxes in the browser over the raw <video>. Smooth, low bandwidth. */
  | 'client'
  /** Show the JPEG the server annotated. Exactly what the backend produced. */
  | 'server'
