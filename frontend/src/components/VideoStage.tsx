/**
 * The video stage: webcam feed, bounding-box overlay and the draggable
 * counting line.
 *
 * TWO RENDER MODES
 * ----------------
 * - `client`: show the raw <video> and draw boxes on a canvas above it. The
 *   video stays perfectly smooth at the camera's own frame rate while boxes
 *   update at the detection rate, and no image data comes back over the wire.
 * - `server`: show the JPEG the backend annotated. Slower and heavier, but it
 *   is exactly what the backend produced — useful for verifying the pipeline.
 *
 * COORDINATE SPACES — the thing that makes overlays go wrong
 * ----------------------------------------------------------
 * Three of them are in play:
 *   1. Frame pixels     — what the model reports (e.g. 640x480).
 *   2. Canvas pixels    — the backing store, sized to the frame.
 *   3. CSS pixels       — the on-screen size, which changes with the layout.
 * Drawing happens in space 2, so we size the canvas to the frame and let CSS
 * scale it. Pointer events arrive in space 3, so `toNormalised()` converts them
 * back using `getBoundingClientRect()`. Mixing the two is the classic cause of
 * boxes that drift away from the objects they describe.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { classColor, classColorAlpha, clamp } from '../lib/format'
import type { Detection, LineConfig, RenderMode } from '../types/api'

interface VideoStageProps {
  videoRef: React.RefObject<HTMLVideoElement>
  detections: Detection[]
  frameSize: { width: number; height: number } | null
  annotatedImage: string | null
  renderMode: RenderMode
  line: LineConfig
  onLineChange: (line: LineConfig) => void
  showLabels: boolean
  isActive: boolean
  isStreaming: boolean
}

type DragTarget = 'start' | 'end' | 'line' | null

/** Grab radius for the line handles, in normalised units. */
const HANDLE_RADIUS = 0.035

export function VideoStage({
  videoRef,
  detections,
  frameSize,
  annotatedImage,
  renderMode,
  line,
  onLineChange,
  showLabels,
  isActive,
  isStreaming,
}: VideoStageProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [dragging, setDragging] = useState<DragTarget>(null)
  const [hovering, setHovering] = useState<DragTarget>(null)

  /* ----------------------------------------------------------- drawing --- */

  const draw = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const context = canvas.getContext('2d')
    if (!context) return

    // Size the backing store to the frame so 1 canvas unit == 1 frame pixel.
    const width = frameSize?.width ?? videoRef.current?.videoWidth ?? 640
    const height = frameSize?.height ?? videoRef.current?.videoHeight ?? 480
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }

    context.clearRect(0, 0, width, height)

    // In server mode the backend already drew everything into the JPEG.
    if (renderMode === 'server') {
      if (line.enabled) drawLine(context, line, width, height, dragging ?? hovering)
      return
    }

    const scale = Math.max(width, height) / 640
    for (const detection of detections) {
      drawDetection(context, detection, scale, showLabels)
    }
    if (line.enabled) drawLine(context, line, width, height, dragging ?? hovering)
  }, [detections, frameSize, renderMode, line, showLabels, dragging, hovering, videoRef])

  useEffect(() => {
    draw()
  }, [draw])

  /* ------------------------------------------------- line drag handling --- */

  /** CSS-pixel pointer position -> normalised (0–1) frame coordinates. */
  const toNormalised = useCallback((event: React.PointerEvent): { x: number; y: number } => {
    const rect = containerRef.current?.getBoundingClientRect()
    if (!rect || rect.width === 0 || rect.height === 0) return { x: 0, y: 0 }
    return {
      x: clamp((event.clientX - rect.left) / rect.width, 0, 1),
      y: clamp((event.clientY - rect.top) / rect.height, 0, 1),
    }
  }, [])

  const hitTest = useCallback(
    (point: { x: number; y: number }): DragTarget => {
      if (!line.enabled) return null
      if (distance(point, line.start) < HANDLE_RADIUS) return 'start'
      if (distance(point, line.end) < HANDLE_RADIUS) return 'end'
      if (distanceToSegment(point, line.start, line.end) < HANDLE_RADIUS * 0.6) return 'line'
      return null
    },
    [line],
  )

  const handlePointerDown = useCallback(
    (event: React.PointerEvent) => {
      const point = toNormalised(event)
      const target = hitTest(point)
      if (!target) return

      // Capture the pointer so a fast drag that leaves the element keeps working.
      event.currentTarget.setPointerCapture(event.pointerId)
      setDragging(target)
    },
    [hitTest, toNormalised],
  )

  const handlePointerMove = useCallback(
    (event: React.PointerEvent) => {
      const point = toNormalised(event)

      if (!dragging) {
        setHovering(hitTest(point))
        return
      }

      if (dragging === 'start') {
        onLineChange({ ...line, start: point })
      } else if (dragging === 'end') {
        onLineChange({ ...line, end: point })
      } else {
        // Move the whole segment, keeping both endpoints inside the frame.
        const midX = (line.start.x + line.end.x) / 2
        const midY = (line.start.y + line.end.y) / 2
        const dx = point.x - midX
        const dy = point.y - midY

        const next = {
          start: { x: line.start.x + dx, y: line.start.y + dy },
          end: { x: line.end.x + dx, y: line.end.y + dy },
        }
        const inBounds = [next.start, next.end].every(
          (p) => p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1,
        )
        if (inBounds) onLineChange({ ...line, ...next })
      }
    },
    [dragging, hitTest, line, onLineChange, toNormalised],
  )

  const handlePointerUp = useCallback((event: React.PointerEvent) => {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
    setDragging(null)
  }, [])

  const cursor = dragging || hovering ? (hovering === 'line' ? 'move' : 'grab') : 'default'

  return (
    <div
      ref={containerRef}
      className="relative aspect-video w-full overflow-hidden rounded-panel
                 bg-surface-950 ring-1 ring-surface-700/70"
      style={{ cursor }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerLeave={() => setHovering(null)}
    >
      {/*
        The raw camera feed. Kept mounted in both render modes — unmounting it
        would tear down the MediaStream binding and stop frame capture.
        `playsInline` is required or iOS Safari opens a fullscreen player.
      */}
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className={`absolute inset-0 h-full w-full object-contain transition-opacity duration-200
          ${renderMode === 'server' && annotatedImage ? 'opacity-0' : 'opacity-100'}`}
      />

      {renderMode === 'server' && annotatedImage && (
        <img
          src={annotatedImage}
          alt="Annotated detection frame"
          className="absolute inset-0 h-full w-full object-contain"
        />
      )}

      <canvas
        ref={canvasRef}
        className="pointer-events-none absolute inset-0 h-full w-full object-contain"
      />

      {!isActive && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3
                        bg-surface-950/80 text-center">
          <div className="text-4xl opacity-30">📷</div>
          <p className="text-sm text-slate-400">Camera is off</p>
          <p className="max-w-xs text-xs text-slate-600">
            Press <span className="text-slate-400">Start camera</span> to begin. Your browser will
            ask for permission — video never leaves your machine except to your own backend.
          </p>
        </div>
      )}

      {isActive && !isStreaming && (
        <div className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full
                        bg-surface-900/90 px-3 py-1.5 text-xs text-slate-400
                        ring-1 ring-surface-600">
          Camera live — detection paused
        </div>
      )}

      {line.enabled && isActive && (
        <div className="absolute right-3 top-3 rounded-md bg-surface-950/70 px-2 py-1
                        text-[0.65rem] text-slate-400 ring-1 ring-surface-700">
          Drag the yellow line to reposition
        </div>
      )}
    </div>
  )
}

/* ------------------------------------------------------------ canvas draw -- */

function drawDetection(
  context: CanvasRenderingContext2D,
  detection: Detection,
  scale: number,
  showLabels: boolean,
) {
  const { x1, y1, x2, y2 } = detection.box
  const width = x2 - x1
  const height = y2 - y1
  const color = classColor(detection.class_id)

  // Translucent fill makes overlapping boxes readable without hiding the image.
  context.fillStyle = classColorAlpha(detection.class_id, 0.12)
  context.fillRect(x1, y1, width, height)

  context.strokeStyle = color
  context.lineWidth = Math.max(1.5, 2 * scale)
  context.strokeRect(x1, y1, width, height)

  // Corner accents: a common detector-UI convention that reads well at a glance.
  const corner = Math.min(width, height) * 0.18
  context.lineWidth = Math.max(2.5, 3.5 * scale)
  context.beginPath()
  context.moveTo(x1, y1 + corner); context.lineTo(x1, y1); context.lineTo(x1 + corner, y1)
  context.moveTo(x2 - corner, y1); context.lineTo(x2, y1); context.lineTo(x2, y1 + corner)
  context.moveTo(x1, y2 - corner); context.lineTo(x1, y2); context.lineTo(x1 + corner, y2)
  context.moveTo(x2 - corner, y2); context.lineTo(x2, y2); context.lineTo(x2, y2 - corner)
  context.stroke()

  if (!showLabels) return

  const fontSize = Math.max(11, 13 * scale)
  context.font = `600 ${fontSize}px ui-sans-serif, system-ui, sans-serif`

  const trackLabel = detection.track_id !== null ? `#${detection.track_id} ` : ''
  const text = `${trackLabel}${detection.class_name} ${Math.round(detection.confidence * 100)}%`
  const textWidth = context.measureText(text).width
  const padding = fontSize * 0.35
  const labelHeight = fontSize + padding * 2

  // Flip the label inside the box when there is no room above it.
  const labelY = y1 - labelHeight >= 0 ? y1 - labelHeight : y1

  context.fillStyle = color
  context.fillRect(x1, labelY, textWidth + padding * 2, labelHeight)

  context.fillStyle = contrastText(detection.class_id)
  context.textBaseline = 'middle'
  context.fillText(text, x1 + padding, labelY + labelHeight / 2)
}

function drawLine(
  context: CanvasRenderingContext2D,
  line: LineConfig,
  width: number,
  height: number,
  highlight: DragTarget,
) {
  const startX = line.start.x * width
  const startY = line.start.y * height
  const endX = line.end.x * width
  const endY = line.end.y * height
  const scale = Math.max(width, height) / 640

  // Dark under-stroke keeps the line visible over bright scenes.
  context.strokeStyle = 'rgba(0, 0, 0, 0.55)'
  context.lineWidth = Math.max(6, 8 * scale)
  context.lineCap = 'round'
  context.beginPath()
  context.moveTo(startX, startY)
  context.lineTo(endX, endY)
  context.stroke()

  context.strokeStyle = highlight === 'line' ? '#fef08a' : '#facc15'
  context.lineWidth = Math.max(2.5, 3.5 * scale)
  context.beginPath()
  context.moveTo(startX, startY)
  context.lineTo(endX, endY)
  context.stroke()

  // Direction arrow at the midpoint, perpendicular to the line.
  const midX = (startX + endX) / 2
  const midY = (startY + endY) / 2
  const angle = Math.atan2(endY - startY, endX - startX) + Math.PI / 2
  const arrow = Math.max(10, 14 * scale)

  context.strokeStyle = 'rgba(250, 204, 21, 0.65)'
  context.lineWidth = Math.max(1.5, 2 * scale)
  context.beginPath()
  context.moveTo(midX, midY)
  context.lineTo(midX + Math.cos(angle) * arrow, midY + Math.sin(angle) * arrow)
  context.stroke()

  for (const [x, y, which] of [
    [startX, startY, 'start'],
    [endX, endY, 'end'],
  ] as const) {
    const radius = (highlight === which ? 9 : 7) * Math.max(1, scale)
    context.fillStyle = highlight === which ? '#fef08a' : '#facc15'
    context.strokeStyle = 'rgba(0, 0, 0, 0.6)'
    context.lineWidth = 2
    context.beginPath()
    context.arc(x, y, radius, 0, Math.PI * 2)
    context.fill()
    context.stroke()
  }
}

/* ---------------------------------------------------------------- geometry -- */

function distance(a: { x: number; y: number }, b: { x: number; y: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y)
}

/** Shortest distance from a point to a line *segment* (not an infinite line). */
function distanceToSegment(
  point: { x: number; y: number },
  a: { x: number; y: number },
  b: { x: number; y: number },
): number {
  const dx = b.x - a.x
  const dy = b.y - a.y
  const lengthSquared = dx * dx + dy * dy
  if (lengthSquared === 0) return distance(point, a)

  // Project the point onto the segment, clamped to its ends.
  const t = clamp(((point.x - a.x) * dx + (point.y - a.y) * dy) / lengthSquared, 0, 1)
  return distance(point, { x: a.x + t * dx, y: a.y + t * dy })
}

/** Black or white label text, whichever contrasts with the class colour. */
function contrastText(classId: number): string {
  const match = /rgb\((\d+), (\d+), (\d+)\)/.exec(classColor(classId))
  if (!match) return '#ffffff'
  const [r, g, b] = [Number(match[1]), Number(match[2]), Number(match[3])]
  return 0.299 * r + 0.587 * g + 0.114 * b > 150 ? '#000000' : '#ffffff'
}
