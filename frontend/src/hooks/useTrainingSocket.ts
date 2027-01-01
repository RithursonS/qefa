import { useEffect, useRef, useCallback } from 'react'
import { WS_BASE } from '../api/client'
import type { WsEvent } from '../types/api'

interface Options {
  onEvent: (event: WsEvent) => void
  onClose?: () => void
  onNotFound?: () => void
}

export function useTrainingSocket(jobId: string | null, { onEvent, onClose, onNotFound }: Options) {
  const wsRef = useRef<WebSocket | null>(null)
  const onEventRef = useRef(onEvent)
  onEventRef.current = onEvent

  const connect = useCallback(() => {
    if (!jobId) return
    const ws = new WebSocket(`${WS_BASE}/api/train/${jobId}/ws`)
    wsRef.current = ws

    ws.onmessage = (e) => {
      try {
        const raw = JSON.parse(e.data) as Record<string, unknown>
        // Backend signals job not found after accept
        if (raw.type === 'error' && typeof raw.message === 'string' && raw.message.includes('not found')) {
          onNotFound?.()
          return
        }
        // Promote it to job_failed so Dashboard can clear state
        if (raw.type === 'status' && raw.status === 'failed') {
          onEventRef.current({ type: 'job_failed', error: 'Server restarted while job was running' })
          return
        }
        onEventRef.current(raw as unknown as WsEvent)
      } catch { /* ignore malformed */ }
    }

    ws.onclose = () => {
      onClose?.()
    }

    ws.onerror = () => ws.close()
  }, [jobId, onClose, onNotFound])

  useEffect(() => {
    connect()
    return () => wsRef.current?.close()
  }, [connect])

  return { disconnect: () => wsRef.current?.close() }
}
