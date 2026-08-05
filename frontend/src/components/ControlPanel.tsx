/** Detection settings: thresholds, class filter, render mode, line controls. */

import { CLASS_PRESETS } from '../lib/config'
import { formatPercent } from '../lib/format'
import type { LineConfig, RenderMode } from '../types/api'
import { Panel, SegmentedControl, Slider, Toggle } from './ui'

export interface ControlState {
  confidence: number
  iou: number
  maxFps: number
  classes: number[]
  renderMode: RenderMode
  showLabels: boolean
  line: LineConfig
}

interface ControlPanelProps {
  state: ControlState
  onChange: (patch: Partial<ControlState>) => void
  onResetCounters: () => void
  disabled?: boolean
}

/** Preset line orientations, so users do not have to drag from scratch. */
const LINE_PRESETS: Record<string, Pick<LineConfig, 'start' | 'end'>> = {
  Horizontal: { start: { x: 0.05, y: 0.55 }, end: { x: 0.95, y: 0.55 } },
  Vertical: { start: { x: 0.5, y: 0.05 }, end: { x: 0.5, y: 0.95 } },
  Diagonal: { start: { x: 0.1, y: 0.2 }, end: { x: 0.9, y: 0.8 } },
}

export function ControlPanel({ state, onChange, onResetCounters, disabled }: ControlPanelProps) {
  const activePreset =
    Object.entries(CLASS_PRESETS).find(
      ([, ids]) =>
        ids.length === state.classes.length && ids.every((id) => state.classes.includes(id)),
    )?.[0] ?? 'Custom'

  return (
    <Panel title="Detection settings" bodyClassName="p-4 space-y-5">
      <Slider
        label="Confidence threshold"
        value={state.confidence}
        min={0.05}
        max={0.95}
        step={0.05}
        onChange={(confidence) => onChange({ confidence })}
        format={(value) => formatPercent(value)}
        hint="Minimum score a box needs to be reported. Raise it to cut false positives; lower it to catch faint or distant objects."
      />

      <Slider
        label="NMS IoU threshold"
        value={state.iou}
        min={0.1}
        max={0.9}
        step={0.05}
        onChange={(iou) => onChange({ iou })}
        format={(value) => value.toFixed(2)}
        hint="How much two boxes of the same class may overlap before one is discarded as a duplicate. Lower = more aggressive de-duplication."
      />

      <Slider
        label="Max frame rate"
        value={state.maxFps}
        min={1}
        max={30}
        step={1}
        onChange={(maxFps) => onChange({ maxFps })}
        format={(value) => `${value} fps`}
        hint="Upper bound only. The real rate is set by how fast the server returns results."
      />

      <div>
        <label className="field-label" htmlFor="class-filter">
          <span>Class filter</span>
          <span className="text-slate-500">
            {state.classes.length === 0 ? 'all 80' : `${state.classes.length} selected`}
          </span>
        </label>
        <select
          id="class-filter"
          className="select-input"
          value={activePreset}
          onChange={(event) => onChange({ classes: CLASS_PRESETS[event.target.value] ?? [] })}
        >
          {Object.keys(CLASS_PRESETS).map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
          {activePreset === 'Custom' && <option value="Custom">Custom</option>}
        </select>
        <p className="mt-1 text-[0.65rem] leading-snug text-slate-600">
          Filtering happens inside the model's post-processing, so it is faster than discarding
          boxes afterwards.
        </p>
      </div>

      <hr className="border-surface-700/70" />

      <SegmentedControl
        label="Bounding boxes"
        value={state.renderMode}
        onChange={(renderMode) => onChange({ renderMode })}
        options={[
          {
            value: 'client',
            label: 'Browser',
            title: 'Draw boxes locally over the live video — smoothest, least bandwidth',
          },
          {
            value: 'server',
            label: 'Server',
            title: 'Display the JPEG annotated by the backend',
          },
        ]}
      />

      <Toggle
        label="Show labels"
        checked={state.showLabels}
        onChange={(showLabels) => onChange({ showLabels })}
        hint="Class name, track id and confidence above each box."
      />

      <hr className="border-surface-700/70" />

      <div className="space-y-3">
        <Toggle
          label="Virtual counting line"
          checked={state.line.enabled}
          onChange={(enabled) => onChange({ line: { ...state.line, enabled } })}
          hint="Counts people, cars and motorcycles that cross it."
        />

        <div className="flex gap-1.5">
          {Object.entries(LINE_PRESETS).map(([name, preset]) => (
            <button
              key={name}
              type="button"
              disabled={!state.line.enabled}
              onClick={() => onChange({ line: { ...state.line, ...preset } })}
              className="btn-ghost flex-1 px-2 py-1.5 text-[0.7rem]"
            >
              {name}
            </button>
          ))}
        </div>

        <button
          type="button"
          className="btn-ghost w-full"
          onClick={onResetCounters}
          disabled={disabled}
        >
          Reset counters
        </button>
      </div>
    </Panel>
  )
}
