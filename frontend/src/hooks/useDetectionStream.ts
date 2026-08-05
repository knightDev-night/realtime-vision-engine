/**
 * WebSocket detection stream with backpressure and auto-reconnect.
 *
 * THE BACKPRESSURE PROBLEM
 * ------------------------
 * A webcam produces 30 frames/second. A CPU running YOLO handles maybe 12. If
 * the client sends on a timer regardless, the excess frames pile up and the
 * displayed video falls further behind reality every second — after a minute
 * you are looking at what the camera saw half a minute ago.
 *
 * The fix is to let the *server* set the pace: send one frame, wait for its
 * result, then capture and send a fresh one. Latency then stays at exactly one
 * frame, the displayed detections always describe the present, and the app
 * automatically runs as fast as the hardware allows — no tuning required.
 *
 * `maxFps` exists only as an upper bound for when the server is faster than you
 * need, to save CPU and battery.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { websocketUrl } from '../lib/config'
import type {
  ConnectionState,
  DetectionResponse,
  LineConfig,
  ServerMessage,
} from '../types/api'

export interface StreamOptions {
  sessionId: string
  /** Produces the next frame to send, as a base64 data URI. */
  captureFrame: () => string | null
  /** Ask the server to render boxes into the returned JPEG. */
  returnImage: boolean
  confidence: number
  iou: number
  classes: number[]
  line: LineConfig
  /** Upper bound on send rate; the server's pace still governs below this. */
  maxFps: number
}

export interface UseDetectionStreamResult {
  state: ConnectionState
  isStreaming: boolean
  result: DetectionResponse | null
  error: string | null
  serverInfo: { model: string; device: string; classes: Record<string, string> } | null
  droppedFrames: number
  latencyMs: number
  connect: () => void
  disconnect: () => void
  startStreaming: () => void
  stopStreaming: () => void
  resetCounters: () => void
  sendConfig: (patch: Partial<Pick<StreamOptions, 'confidence' | 'iou' | 'line' | 'returnImage'>>) => void
}

const RECONNECT_BASE_DELAY = 1000
const RECONNECT_MAX_DELAY = 15_000

export function useDetectionStream(options: StreamOptions): UseDetectionStreamResult {
  const [state, setState] = useState<ConnectionState>('idle')
  const [isStreaming, setIsStreaming] = useState(false)
  const [result, setResult] = useState<DetectionResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [serverInfo, setServerInfo] = useState<UseDetectionStreamResult['serverInfo']>(null)
  const [droppedFrames, setDroppedFrames] = useState(0)
  const [latencyMs, setLatencyMs] = useState(0)

  const socketRef = useRef<WebSocket | null>(null)
  const reconnectTimer = useRef<number | null>(null)
  const reconnectAttempts = useRef(0)
  const sendTimer = useRef<number | null>(null)
  const sentAt = useRef(0)
  /** True between sending a frame and receiving its result — the backpressure gate. */
  const awaitingResult = useRef(false)
  /** Set when the user asked to stop, so we do not reconnect afterwards. */
  const intentionalClose = useRef(false)

  // Latest options, readable from callbacks without re-subscribing the socket.
  const optionsRef = useRef(options)
  optionsRef.current = options

  const streamingRef = useRef(false)
  streamingRef.current = isStreaming

  const clearTimers = useCallback(() => {
    if (reconnectTimer.current !== null) {
      window.clearTimeout(reconnectTimer.current)
      reconnectTimer.current = null
    }
    if (sendTimer.current !== null) {
      window.clearTimeout(sendTimer.current)
      sendTimer.current = null
    }
  }, [])

  /** Capture and send one frame, if the socket is idle and streaming is on. */
  const sendFrame = useCallback(() => {
    const socket = socketRef.current
    const current = optionsRef.current

    if (!streamingRef.current) return
    if (!socket || socket.readyState !== WebSocket.OPEN) return
    if (awaitingResult.current) return // still waiting: this is the backpressure gate

    const image = current.captureFrame()
    if (!image) {
      // Video not ready yet — retry shortly rather than stalling the loop.
      sendTimer.current = window.setTimeout(sendFrame, 100)
      return
    }

    awaitingResult.current = true
    sentAt.current = performance.now()

    socket.send(
      JSON.stringify({
        type: 'frame',
        image,
        confidence: current.confidence,
        iou: current.iou,
        classes: current.classes.length ? current.classes : null,
        return_image: current.returnImage,
        line: current.line,
      }),
    )
  }, [])

  /** Schedule the next send, respecting the `maxFps` ceiling. */
  const scheduleNextFrame = useCallback(() => {
    if (!streamingRef.current) return

    const minInterval = 1000 / Math.max(1, optionsRef.current.maxFps)
    const elapsed = performance.now() - sentAt.current
    const delay = Math.max(0, minInterval - elapsed)

    if (sendTimer.current !== null) window.clearTimeout(sendTimer.current)
    sendTimer.current = window.setTimeout(sendFrame, delay)
  }, [sendFrame])

  const handleMessage = useCallback(
    (event: MessageEvent<string>) => {
      let message: ServerMessage
      try {
        message = JSON.parse(event.data)
      } catch {
        return
      }

      switch (message.type) {
        case 'ready':
          setServerInfo({
            model: message.model,
            device: message.device,
            classes: message.classes,
          })
          setError(null)
          reconnectAttempts.current = 0
          break

        case 'result':
          setLatencyMs(Math.round(performance.now() - sentAt.current))
          setResult(message)
          awaitingResult.current = false
          scheduleNextFrame()
          break

        case 'dropped':
          setDroppedFrames((count) => count + 1)
          awaitingResult.current = false
          scheduleNextFrame()
          break

        case 'config':
          break

        case 'error':
          setError(message.detail)
          // Unblock: a rejected frame must not wedge the loop forever.
          awaitingResult.current = false
          scheduleNextFrame()
          break

        case 'pong':
          break
      }
    },
    [scheduleNextFrame],
  )

  const connect = useCallback(() => {
    if (socketRef.current && socketRef.current.readyState <= WebSocket.OPEN) return

    intentionalClose.current = false
    setState('connecting')
    setError(null)

    const socket = new WebSocket(websocketUrl(optionsRef.current.sessionId))
    socketRef.current = socket

    socket.onopen = () => {
      setState('open')
      awaitingResult.current = false
      if (streamingRef.current) sendFrame()
    }

    socket.onmessage = handleMessage

    socket.onerror = () => {
      setState('error')
      setError('WebSocket connection failed. Is the backend running?')
    }

    socket.onclose = () => {
      socketRef.current = null
      awaitingResult.current = false
      setState('closed')

      if (intentionalClose.current) return

      // Exponential backoff, so a backend restart does not cause a request storm.
      const attempt = reconnectAttempts.current++
      const delay = Math.min(RECONNECT_BASE_DELAY * 2 ** attempt, RECONNECT_MAX_DELAY)
      reconnectTimer.current = window.setTimeout(connect, delay)
    }
  }, [handleMessage, sendFrame])

  const disconnect = useCallback(() => {
    intentionalClose.current = true
    clearTimers()
    setIsStreaming(false)
    socketRef.current?.close()
    socketRef.current = null
    setState('idle')
  }, [clearTimers])

  const startStreaming = useCallback(() => {
    setIsStreaming(true)
    streamingRef.current = true
    awaitingResult.current = false

    if (!socketRef.current || socketRef.current.readyState !== WebSocket.OPEN) {
      connect()
    } else {
      sendFrame()
    }
  }, [connect, sendFrame])

  const stopStreaming = useCallback(() => {
    setIsStreaming(false)
    streamingRef.current = false
    if (sendTimer.current !== null) {
      window.clearTimeout(sendTimer.current)
      sendTimer.current = null
    }
  }, [])

  const resetCounters = useCallback(() => {
    socketRef.current?.send(JSON.stringify({ type: 'reset' }))
    setDroppedFrames(0)
  }, [])

  const sendConfig = useCallback(
    (patch: Partial<Pick<StreamOptions, 'confidence' | 'iou' | 'line' | 'returnImage'>>) => {
      const socket = socketRef.current
      if (!socket || socket.readyState !== WebSocket.OPEN) return

      socket.send(
        JSON.stringify({
          type: 'config',
          confidence: patch.confidence,
          iou: patch.iou,
          line: patch.line,
          return_image: patch.returnImage,
        }),
      )
    },
    [],
  )

  // Tear everything down on unmount.
  useEffect(() => {
    return () => {
      intentionalClose.current = true
      clearTimers()
      socketRef.current?.close()
      socketRef.current = null
    }
  }, [clearTimers])

  return {
    state,
    isStreaming,
    result,
    error,
    serverInfo,
    droppedFrames,
    latencyMs,
    connect,
    disconnect,
    startStreaming,
    stopStreaming,
    resetCounters,
    sendConfig,
  }
}
