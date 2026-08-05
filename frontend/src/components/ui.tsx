/** Small presentational primitives shared across the dashboard. */

import type { ReactNode } from 'react'

/* ------------------------------------------------------------------ Panel -- */

export function Panel({
  title,
  action,
  children,
  className = '',
  bodyClassName = 'p-4',
}: {
  title?: string
  action?: ReactNode
  children: ReactNode
  className?: string
  bodyClassName?: string
}) {
  return (
    <section className={`panel flex flex-col ${className}`}>
      {title && (
        <header className="panel-header">
          <h2 className="panel-title">{title}</h2>
          {action}
        </header>
      )}
      <div className={bodyClassName}>{children}</div>
    </section>
  )
}

/* ------------------------------------------------------------------- Stat -- */

export function Stat({
  label,
  value,
  unit,
  tone = 'default',
  hint,
}: {
  label: string
  value: string | number
  unit?: string
  tone?: 'default' | 'good' | 'warn' | 'bad' | 'accent'
  hint?: string
}) {
  const toneClass = {
    default: 'text-slate-100',
    good: 'text-good',
    warn: 'text-warn',
    bad: 'text-bad',
    accent: 'text-accent',
  }[tone]

  return (
    <div className="rounded-lg bg-surface-850/60 border border-surface-700/50 px-3 py-2.5">
      <div className="text-[0.65rem] font-medium uppercase tracking-wider text-slate-500">
        {label}
      </div>
      <div className="mt-1 flex items-baseline gap-1">
        <span className={`stat-value text-xl ${toneClass}`}>{value}</span>
        {unit && <span className="text-[0.7rem] text-slate-500">{unit}</span>}
      </div>
      {hint && <div className="mt-0.5 text-[0.65rem] text-slate-600">{hint}</div>}
    </div>
  )
}

/* ------------------------------------------------------------------ Slider -- */

export function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
  hint,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (value: number) => void
  format?: (value: number) => string
  hint?: string
}) {
  return (
    <div>
      <label className="field-label">
        <span>{label}</span>
        <span className="stat-value text-slate-200">{format ? format(value) : value}</span>
      </label>
      <input
        type="range"
        className="slider"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        aria-label={label}
      />
      {hint && <p className="mt-1 text-[0.65rem] leading-snug text-slate-600">{hint}</p>}
    </div>
  )
}

/* ------------------------------------------------------------------ Toggle -- */

export function Toggle({
  label,
  checked,
  onChange,
  hint,
  disabled = false,
}: {
  label: string
  checked: boolean
  onChange: (checked: boolean) => void
  hint?: string
  disabled?: boolean
}) {
  return (
    <div className="flex items-start justify-between gap-3">
      <div className="min-w-0">
        <div className="text-xs font-medium text-slate-300">{label}</div>
        {hint && <p className="mt-0.5 text-[0.65rem] leading-snug text-slate-600">{hint}</p>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`relative h-5 w-9 shrink-0 rounded-full transition-colors duration-200
          disabled:opacity-40 disabled:cursor-not-allowed
          ${checked ? 'bg-accent' : 'bg-surface-600'}`}
      >
        <span
          className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform
            duration-200 ${checked ? 'translate-x-4.5' : 'translate-x-0.5'}`}
        />
      </button>
    </div>
  )
}

/* ------------------------------------------------------------- SegmentedControl -- */

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  label,
}: {
  options: { value: T; label: string; title?: string }[]
  value: T
  onChange: (value: T) => void
  label?: string
}) {
  return (
    <div>
      {label && <div className="field-label">{label}</div>}
      <div
        role="radiogroup"
        aria-label={label}
        className="flex rounded-lg bg-surface-800 p-0.5 border border-surface-600"
      >
        {options.map((option) => (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={value === option.value}
            title={option.title}
            onClick={() => onChange(option.value)}
            className={`flex-1 rounded-md px-2 py-1.5 text-xs font-medium transition-colors
              ${
                value === option.value
                  ? 'bg-accent text-surface-950'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
          >
            {option.label}
          </button>
        ))}
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------- Misc -- */

export function EmptyState({ icon, message }: { icon?: string; message: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 py-8 text-center">
      {icon && <span className="text-2xl opacity-40">{icon}</span>}
      <p className="text-xs text-slate-600">{message}</p>
    </div>
  )
}

export function Spinner({ className = '' }: { className?: string }) {
  return (
    <span
      role="status"
      aria-label="Loading"
      className={`inline-block h-3.5 w-3.5 animate-spin rounded-full
        border-2 border-slate-600 border-t-accent ${className}`}
    />
  )
}

export function Badge({
  children,
  tone = 'default',
}: {
  children: ReactNode
  tone?: 'default' | 'good' | 'warn' | 'bad' | 'accent'
}) {
  const toneClass = {
    default: 'bg-surface-700 text-slate-300',
    good: 'bg-good/15 text-good',
    warn: 'bg-warn/15 text-warn',
    bad: 'bg-bad/15 text-bad',
    accent: 'bg-accent/15 text-accent',
  }[tone]

  return (
    <span
      className={`inline-flex items-center rounded-md px-1.5 py-0.5
        text-[0.65rem] font-medium ${toneClass}`}
    >
      {children}
    </span>
  )
}
