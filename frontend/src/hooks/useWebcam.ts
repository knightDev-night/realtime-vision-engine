/**
 * Webcam access and frame capture.
 *
 * Owns the MediaStream lifecycle and exposes `captureFrame()`, which grabs the
 * current video frame into an offscreen canvas and encodes it as a JPEG.
 *
 * Two details worth knowing:
 *
 * 1. **Frames are downscaled before upload.** A 1080p JPEG is ~300 KB; at 15
 *    FPS that is 4.5 MB/s of upload for no benefit, because the model resizes
 *    everything to 640px anyway. We shrink to `maxEdge` first.
 * 2. **The stream must be stopped explicitly.** Dropping the reference does not
 *    release the camera — the light stays on until every track is stopped.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { CAPTURE_MAX_EDGE, CAPTURE_QUALITY } from '../lib/config'

export interface WebcamDevice {
  deviceId: string
  label: string
}

export interface UseWebcamResult {
  videoRef: React.RefObject<HTMLVideoElement>
  isActive: boolean
  isStarting: boolean
  error: string | null
  devices: WebcamDevice[]
  selectedDeviceId: string | null
  resolution: { width: number; height: number } | null
  start: (deviceId?: string) => Promise<void>
  stop: () => void
  selectDevice: (deviceId: string) => Promise<void>
  captureFrame: () => Promise<Blob | null>
  captureDataUrl: () => string | null
}

export function useWebcam(): UseWebcamResult {
  const videoRef = useRef<HTMLVideoElement>(null!)
  const streamRef = useRef<MediaStream | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  const [isActive, setIsActive] = useState(false)
  const [isStarting, setIsStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [devices, setDevices] = useState<WebcamDevice[]>([])
  const [selectedDeviceId, setSelectedDeviceId] = useState<string | null>(null)
  const [resolution, setResolution] = useState<{ width: number; height: number } | null>(null)

  /** Lazily created offscreen canvas used for every capture. */
  const getCanvas = useCallback((): HTMLCanvasElement => {
    if (!canvasRef.current) canvasRef.current = document.createElement('canvas')
    return canvasRef.current
  }, [])

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setIsActive(false)
    setResolution(null)
  }, [])

  const refreshDevices = useCallback(async () => {
    try {
      const all = await navigator.mediaDevices.enumerateDevices()
      setDevices(
        all
          .filter((device) => device.kind === 'videoinput')
          // Labels are empty until permission is granted — fall back to an index.
          .map((device, index) => ({
            deviceId: device.deviceId,
            label: device.label || `Camera ${index + 1}`,
          })),
      )
    } catch {
      /* enumerateDevices can fail in insecure contexts; not fatal */
    }
  }, [])

  const start = useCallback(
    async (deviceId?: string) => {
      setError(null)
      setIsStarting(true)

      // getUserMedia only exists in secure contexts: HTTPS, or localhost.
      if (!navigator.mediaDevices?.getUserMedia) {
        setError(
          'Camera access requires a secure context. Open the app over https:// or on localhost.',
        )
        setIsStarting(false)
        return
      }

      try {
        stop() // release any previous stream before requesting a new one

        const stream = await navigator.mediaDevices.getUserMedia({
          video: deviceId
            ? { deviceId: { exact: deviceId } }
            : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
          audio: false,
        })

        streamRef.current = stream
        const video = videoRef.current
        if (video) {
          video.srcObject = stream
          await video.play()
          setResolution({ width: video.videoWidth, height: video.videoHeight })
        }

        const track = stream.getVideoTracks()[0]
        setSelectedDeviceId(track?.getSettings().deviceId ?? deviceId ?? null)
        setIsActive(true)
        // Labels become readable only after permission is granted.
        await refreshDevices()
      } catch (err) {
        setError(describeCameraError(err))
        setIsActive(false)
      } finally {
        setIsStarting(false)
      }
    },
    [refreshDevices, stop],
  )

  const selectDevice = useCallback(
    async (deviceId: string) => {
      setSelectedDeviceId(deviceId)
      if (isActive) await start(deviceId)
    },
    [isActive, start],
  )

  /**
   * Draw the current video frame to the offscreen canvas, downscaled.
   * Returns null when no frame is available yet.
   */
  const drawToCanvas = useCallback((): HTMLCanvasElement | null => {
    const video = videoRef.current
    if (!video || video.readyState < 2 || !video.videoWidth) return null

    const scale = Math.min(1, CAPTURE_MAX_EDGE / Math.max(video.videoWidth, video.videoHeight))
    const width = Math.round(video.videoWidth * scale)
    const height = Math.round(video.videoHeight * scale)

    const canvas = getCanvas()
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }

    const context = canvas.getContext('2d')
    if (!context) return null
    context.drawImage(video, 0, 0, width, height)
    return canvas
  }, [getCanvas])

  const captureFrame = useCallback(async (): Promise<Blob | null> => {
    const canvas = drawToCanvas()
    if (!canvas) return null
    return new Promise((resolve) =>
      canvas.toBlob((blob) => resolve(blob), 'image/jpeg', CAPTURE_QUALITY),
    )
  }, [drawToCanvas])

  const captureDataUrl = useCallback((): string | null => {
    const canvas = drawToCanvas()
    return canvas ? canvas.toDataURL('image/jpeg', CAPTURE_QUALITY) : null
  }, [drawToCanvas])

  useEffect(() => {
    void refreshDevices()
    navigator.mediaDevices?.addEventListener?.('devicechange', refreshDevices)
    return () => {
      navigator.mediaDevices?.removeEventListener?.('devicechange', refreshDevices)
    }
  }, [refreshDevices])

  // Release the camera when the component unmounts.
  useEffect(() => stop, [stop])

  return {
    videoRef,
    isActive,
    isStarting,
    error,
    devices,
    selectedDeviceId,
    resolution,
    start,
    stop,
    selectDevice,
    captureFrame,
    captureDataUrl,
  }
}

/** Turn a getUserMedia DOMException into something a user can act on. */
function describeCameraError(error: unknown): string {
  if (!(error instanceof DOMException)) {
    return error instanceof Error ? error.message : 'Could not access the camera.'
  }

  switch (error.name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return 'Camera permission was denied. Allow access in your browser settings and try again.'
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'No camera found. Connect a webcam and try again.'
    case 'NotReadableError':
    case 'TrackStartError':
      return 'The camera is already in use by another application.'
    case 'OverconstrainedError':
      return 'The selected camera does not support the requested settings.'
    case 'SecurityError':
      return 'Camera access is blocked. The page must be served over https:// or localhost.'
    default:
      return `Camera error: ${error.name}`
  }
}
