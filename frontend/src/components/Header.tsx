/** Top bar: branding, connection status, camera picker and the main controls. */

import type { ConnectionState } from '../types/api'
import type { WebcamDevice } from '../hooks/useWebcam'
import { Spinner } from './ui'

interface HeaderProps {
  connection: ConnectionState
  isStreaming: boolean
  cameraActive: boolean
  cameraStarting: boolean
  devices: WebcamDevice[]
  selectedDeviceId: string | null
  onSelectDevice: (deviceId: string) => void
  onToggleCamera: () => void
  onToggleDetection: () => void
  modelName: string | null
  device: string | null
  resolution: { width: number; height: number } | null
}

const CONNECTION_LABEL: Record<ConnectionState, { text: string; dot: string; tone: string }> = {
  idle: { text: 'Not connected', dot: 'bg-slate-600', tone: 'text-slate-500' },
  connecting: { text: 'Connecting…', dot: 'bg-warn animate-pulse', tone: 'text-warn' },
  open: { text: 'Connected', dot: 'bg-good animate-pulse-ring', tone: 'text-good' },
  closed: { text: 'Reconnecting…', dot: 'bg-warn animate-pulse', tone: 'text-warn' },
  error: { text: 'Connection failed', dot: 'bg-bad', tone: 'text-bad' },
}

export function Header({
  connection,
  isStreaming,
  cameraActive,
  cameraStarting,
  devices,
  selectedDeviceId,
  onSelectDevice,
  onToggleCamera,
  onToggleDetection,
  modelName,
  device,
  resolution,
}: HeaderProps) {
  const status = CONNECTION_LABEL[connection]

  return (
    <header
      className="sticky top-0 z-30 border-b border-surface-700/60
                 bg-surface-950/85 backdrop-blur-md"
    >
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-x-5 gap-y-3 px-5 py-3">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div
            className="flex h-9 w-9 items-center justify-center rounded-lg
                       bg-gradient-to-br from-accent to-indigo-500 text-lg
                       shadow-lg shadow-accent/20"
            aria-hidden
          >
            👁
          </div>
          <div>
            <h1 className="text-sm font-semibold leading-tight text-slate-100">
              YOLO Vision Dashboard
            </h1>
            <p className="text-[0.65rem] leading-tight text-slate-500">
              Real-time object detection
            </p>
          </div>
        </div>

        {/* Model / device chips */}
        <div className="hidden items-center gap-2 lg:flex">
          {modelName && (
            <span
              className="rounded-md bg-surface-800 px-2 py-1 font-mono text-[0.65rem] text-slate-400"
              title="Loaded model checkpoint"
            >
              {modelName}
            </span>
          )}
          {device && (
            <span
              className="rounded-md bg-surface-800 px-2 py-1 font-mono text-[0.65rem] uppercase text-slate-400"
              title="Inference device"
            >
              {device}
            </span>
          )}
          {resolution && (
            <span
              className="rounded-md bg-surface-800 px-2 py-1 font-mono text-[0.65rem] text-slate-400"
              title="Camera resolution"
            >
              {resolution.width}×{resolution.height}
            </span>
          )}
        </div>

        <div className="flex-1" />

        {/* Connection status */}
        <div className="flex items-center gap-2" role="status" aria-live="polite">
          <span className={`h-2 w-2 rounded-full ${status.dot}`} aria-hidden />
          <span className={`text-xs font-medium ${status.tone}`}>{status.text}</span>
        </div>

        {/* Camera picker */}
        {devices.length > 1 && (
          <select
            className="select-input w-auto max-w-[11rem] py-1.5 text-xs"
            value={selectedDeviceId ?? ''}
            onChange={(event) => onSelectDevice(event.target.value)}
            aria-label="Select camera"
          >
            {devices.map((camera) => (
              <option key={camera.deviceId} value={camera.deviceId}>
                {camera.label}
              </option>
            ))}
          </select>
        )}

        {/* Actions */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleCamera}
            disabled={cameraStarting}
            className={cameraActive ? 'btn-ghost' : 'btn-primary'}
          >
            {cameraStarting && <Spinner />}
            {cameraActive ? 'Stop camera' : 'Start camera'}
          </button>

          <button
            type="button"
            onClick={onToggleDetection}
            disabled={!cameraActive}
            className={isStreaming ? 'btn-danger' : 'btn-primary'}
          >
            {isStreaming ? '■ Stop detection' : '▶ Start detection'}
          </button>
        </div>
      </div>
    </header>
  )
}
