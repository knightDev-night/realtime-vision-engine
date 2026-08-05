/**
 * Polls the database-backed analytics endpoints.
 *
 * Kept separate from the live WebSocket stream on purpose: history changes on a
 * scale of seconds, so re-fetching it every frame would be pure waste. Polling
 * pauses while the browser tab is hidden.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { getDetectionHistory, getSummary, getTimeline } from '../lib/api'
import { HISTORY_PAGE_SIZE, STATS_POLL_INTERVAL } from '../lib/config'
import type { DetectionRecord, StatsSummary, TimeBucket } from '../types/api'

export interface UseStatsResult {
  history: DetectionRecord[]
  historyTotal: number
  summary: StatsSummary | null
  timeline: TimeBucket[]
  loading: boolean
  error: string | null
  refresh: () => Promise<void>
}

export function useStats(sessionId: string, enabled = true): UseStatsResult {
  const [history, setHistory] = useState<DetectionRecord[]>([])
  const [historyTotal, setHistoryTotal] = useState(0)
  const [summary, setSummary] = useState<StatsSummary | null>(null)
  const [timeline, setTimeline] = useState<TimeBucket[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Guards against a slow response landing after the component unmounted.
  const mounted = useRef(true)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const [page, totals, buckets] = await Promise.all([
        getDetectionHistory({ limit: HISTORY_PAGE_SIZE, sessionId }),
        getSummary({ sessionId }),
        getTimeline({ minutes: 15, bucketSeconds: 30, sessionId }),
      ])

      if (!mounted.current) return
      setHistory(page.items)
      setHistoryTotal(page.total)
      setSummary(totals)
      setTimeline(buckets)
      setError(null)
    } catch (err) {
      if (mounted.current) {
        setError(err instanceof Error ? err.message : 'Failed to load statistics')
      }
    } finally {
      if (mounted.current) setLoading(false)
    }
  }, [sessionId])

  useEffect(() => {
    mounted.current = true
    if (!enabled) return

    void refresh()
    const timer = window.setInterval(() => {
      // Skip polling while the tab is in the background — nobody is looking,
      // and a hidden dashboard should not keep hitting the database.
      if (!document.hidden) void refresh()
    }, STATS_POLL_INTERVAL)

    // Refresh the moment the tab comes back, rather than showing data that is
    // however stale until the next interval tick happens to land.
    const onVisibilityChange = () => {
      if (!document.hidden) void refresh()
    }
    document.addEventListener('visibilitychange', onVisibilityChange)

    return () => {
      mounted.current = false
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisibilityChange)
    }
  }, [enabled, refresh])

  return { history, historyTotal, summary, timeline, loading, error, refresh }
}
