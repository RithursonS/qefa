import { useState, useCallback, useEffect } from 'react'
import { Play, Square } from 'lucide-react'
import { startTraining, cancelJob, listJobs, getJob } from '../api/training'
import { useTrainingSocket } from '../hooks/useTrainingSocket'
import type { Mode, Strategy, WsEvent, WsRoundEvent, WsSeedEvent } from '../types/api'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer
} from 'recharts'

const STRATEGY_COLOR: Record<Strategy, string> = {
  fedavg: '#3b82f6', fedprox: '#f97316', qefa: '#22c55e', fedprox_qefa: '#a855f7',
}

interface RoundPoint { round: number; fedavg?: number; fedprox?: number; qefa?: number; fedprox_qefa?: number }
interface StrategyState {
  status: 'idle' | 'running' | 'completed'
  currentRound: number
  currentAccuracy: number
  currentSeed: number
}

export default function Dashboard() {
  const [mode, setMode]           = useState<Mode>('non_iid')
  const [dataset, setDataset]     = useState<'mnist' | 'cifar10'>('mnist')
  const [numSeeds, setNumSeeds]   = useState(10)
  const [jobId, setJobId]         = useState<string | null>(null)
  const [running, setRunning]     = useState(false)
  const [chartData, setChartData] = useState<RoundPoint[]>([])
  const [currentSeed, setCurrentSeed] = useState<number | null>(null)
  const [strategies, setStrategies] = useState<Record<Strategy, StrategyState>>({
    fedavg:       { status: 'idle', currentRound: 0, currentAccuracy: 0, currentSeed: 0 },
    fedprox:      { status: 'idle', currentRound: 0, currentAccuracy: 0, currentSeed: 0 },
    qefa:         { status: 'idle', currentRound: 0, currentAccuracy: 0, currentSeed: 0 },
    fedprox_qefa: { status: 'idle', currentRound: 0, currentAccuracy: 0, currentSeed: 0 },
  })
  const [seedResults, setSeedResults] = useState<WsSeedEvent[]>([])

  // On mount: restore jobId from localStorage, but verify it's still alive via REST first
  useEffect(() => {
    const savedJobId = localStorage.getItem('qefa_active_job')

    if (savedJobId) {
      // Verify the job is still actually running before connecting WebSocket
      getJob(savedJobId)
        .then((res: { data: { status: string } }) => {
          const status = res.data.status
          if (status === 'running' || status === 'pending') {
            setJobId(savedJobId)
            setRunning(true)
          } else {
            // Job finished or failed while we were away — clear stale state
            localStorage.removeItem('qefa_active_job')
          }
        })
        .catch(() => {
          // Job not found at all — clear it
          localStorage.removeItem('qefa_active_job')
        })
      return
    }

    // No saved job — check API for any currently running job
    listJobs().then(res => {
      const running = res.data.jobs.find((j: any) => j.status === 'running')
      if (running) {
        setJobId(running.job_id)
        setRunning(true)
        localStorage.setItem('qefa_active_job', running.job_id)
      }
    }).catch(() => {})
  }, [])

  const handleWsEvent = useCallback((event: WsEvent) => {
    if (event.type === 'round_complete') {
      const e = event as WsRoundEvent
      setCurrentSeed(e.seed)
      setStrategies(prev => ({
        ...prev,
        [e.strategy]: {
          status: 'running',
          currentRound: e.round + 1,
          currentAccuracy: e.test_accuracy,
          currentSeed: e.seed,
        }
      }))
      // Only update chart for current seed
      setChartData(prev => {
        const existing = prev.find(p => p.round === e.round + 1)
        if (existing) {
          return prev.map(p => p.round === e.round + 1
            ? { ...p, [e.strategy]: e.test_accuracy } : p)
        }
        return [...prev, { round: e.round + 1, [e.strategy]: e.test_accuracy }]
      })
    }
    if (event.type === 'seed_complete') {
      setSeedResults(prev => [...prev, event as WsSeedEvent])
      setChartData([]) // reset for next seed
      setStrategies(prev => {
        const next = { ...prev }
        ;(['fedavg', 'fedprox', 'qefa', 'fedprox_qefa'] as Strategy[]).forEach(s => {
          next[s] = { ...next[s], status: 'running', currentRound: 0 }
        })
        return next
      })
    }
    if (event.type === 'job_complete') {
      setRunning(false)
      localStorage.removeItem('qefa_active_job')
      setStrategies(prev => {
        const next = { ...prev }
        ;(['fedavg', 'fedprox', 'qefa', 'fedprox_qefa'] as Strategy[]).forEach(s => {
          next[s] = { ...next[s], status: 'completed' }
        })
        return next
      })
    }
    if (event.type === 'job_failed') {
      setRunning(false)
      localStorage.removeItem('qefa_active_job')
      setJobId(null)
    }
  }, [])

  const handleJobNotFound = useCallback(() => {
    localStorage.removeItem('qefa_active_job')
    setJobId(null)
    setRunning(false)
  }, [])

  useTrainingSocket(jobId, { onEvent: handleWsEvent, onNotFound: handleJobNotFound })

  const handleStart = async () => {
    try {
      const res = await startTraining({
        mode, dataset, num_seeds: numSeeds, start_seed: 1,
        strategies: ['fedavg', 'fedprox', 'qefa', 'fedprox_qefa'],
      })
      setJobId(res.data.job_id)
      setRunning(true)
      setChartData([])
      setSeedResults([])
      setCurrentSeed(null)
      localStorage.setItem('qefa_active_job', res.data.job_id)
    } catch (e) { console.error(e) }
  }

  const handleStop = async () => {
    if (!jobId) return
    await cancelJob(jobId)
    setRunning(false)
  }

  return (
    <div className="p-6 space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">Training Dashboard</h1>
          <p className="text-slate-400 text-sm mt-1">FedAvg vs FedProx vs QEFA vs FedProx+QEFA</p>
        </div>
        {jobId && (
          <span className="text-xs text-slate-500 font-mono bg-card border border-border px-3 py-1 rounded-lg">
            job: {jobId}
          </span>
        )}
      </div>

      {/* Controls */}
      <div className="card flex flex-wrap items-center gap-4">
        <div className="flex items-center gap-2">
          <label className="text-sm text-slate-400">Dataset</label>
          <select
            value={dataset}
            onChange={e => setDataset(e.target.value as 'mnist' | 'cifar10')}
            disabled={running}
            className="bg-base border border-border rounded-lg px-3 py-1.5 text-sm text-slate-100
                       disabled:opacity-50"
          >
            <option value="mnist">MNIST</option>
            <option value="cifar10">CIFAR-10</option>
          </select>
        </div>
        <div className="flex items-center gap-2">
          <label className="text-sm text-slate-400">Mode</label>
          <select
            value={mode}
            onChange={e => setMode(e.target.value as Mode)}
            disabled={running}
            className="bg-base border border-border rounded-lg px-3 py-1.5 text-sm text-slate-100
                       disabled:opacity-50"
          >
            <option value="non_iid">Non-IID</option>
            <option value="iid">IID</option>
          </select>
        </div>
        <div className="flex items-center gap-2">
          <label className="text-sm text-slate-400">Seeds</label>
          <input
            type="number" min={1} max={20} value={numSeeds}
            onChange={e => setNumSeeds(Number(e.target.value))}
            disabled={running}
            className="w-16 bg-base border border-border rounded-lg px-3 py-1.5 text-sm
                       text-slate-100 disabled:opacity-50"
          />
        </div>
        <div className="ml-auto flex gap-3">
          {!running ? (
            <button onClick={handleStart} className="btn-primary flex items-center gap-2">
              <Play size={14} /> Start
            </button>
          ) : (
            <button onClick={handleStop} className="btn-secondary flex items-center gap-2">
              <Square size={14} /> Stop
            </button>
          )}
        </div>
      </div>

      {/* Strategy cards */}
      <div className="grid grid-cols-4 gap-4">
        {(['fedavg', 'fedprox', 'qefa', 'fedprox_qefa'] as Strategy[]).map(s => {
          const st = strategies[s]
          const color = STRATEGY_COLOR[s]
          const label = s === 'fedavg' ? 'FedAvg' : s === 'fedprox' ? 'FedProx' : s === 'qefa' ? 'FedAvg+QEFA' : 'FedProx+QEFA'
          return (
            <div key={s} className="card space-y-3">
              <div className="flex items-center justify-between">
                <span className="font-bold text-sm" style={{ color }}>{label}</span>
                <span className={`text-xs px-2 py-0.5 rounded-full font-medium
                  ${st.status === 'running'   ? 'bg-green-500/10 text-green-400' :
                    st.status === 'completed' ? 'bg-blue-500/10 text-blue-400' :
                    'bg-slate-700 text-slate-400'}`}>
                  {st.status === 'idle' ? 'Waiting' :
                   st.status === 'running' ? `Round ${st.currentRound}/20` : 'Done'}
                </span>
              </div>
              {/* Progress bar */}
              <div className="h-1.5 bg-slate-700 rounded-full overflow-hidden">
                <div
                  className="h-full rounded-full transition-all duration-500"
                  style={{ width: `${(st.currentRound / 20) * 100}%`, backgroundColor: color }}
                />
              </div>
              <div className="flex justify-between text-xs text-slate-400">
                <span>Acc: <span className="text-slate-100 font-mono">
                  {st.currentAccuracy > 0 ? `${st.currentAccuracy.toFixed(2)}%` : '—'}
                </span></span>
                {currentSeed && <span>Seed {currentSeed}/{numSeeds}</span>}
              </div>
            </div>
          )
        })}
      </div>

      {/* Live accuracy chart */}
      {chartData.length > 0 && (
        <div className="card">
          <h2 className="text-sm font-semibold text-slate-300 mb-4">
            Live Accuracy — Seed {currentSeed}
          </h2>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="round" stroke="#64748b" tick={{ fontSize: 11 }}
                     label={{ value: 'Round', position: 'insideBottom', offset: -2, fill: '#64748b', fontSize: 11 }} />
              <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={['auto', 'auto']}
                     label={{ value: 'Accuracy (%)', angle: -90, position: 'insideLeft', fill: '#64748b', fontSize: 11 }} />
              <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }} />
              <Legend />
              <Line type="monotone" dataKey="fedavg"       stroke="#3b82f6" dot={false} strokeWidth={2} name="FedAvg" />
              <Line type="monotone" dataKey="fedprox"      stroke="#f97316" dot={false} strokeWidth={2} name="FedProx" />
              <Line type="monotone" dataKey="qefa"         stroke="#22c55e" dot={false} strokeWidth={2} name="QEFA" />
              <Line type="monotone" dataKey="fedprox_qefa" stroke="#a855f7" dot={false} strokeWidth={2} name="FedProx+QEFA" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Seed results table */}
      {seedResults.length > 0 && (
        <div className="card overflow-x-auto">
          <h2 className="text-sm font-semibold text-slate-300 mb-4">Completed Seeds</h2>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-slate-400 text-xs border-b border-border">
                <th className="text-left pb-2">Seed</th>
                <th className="text-right pb-2 text-fedavg">FedAvg</th>
                <th className="text-right pb-2 text-fedprox">FedProx</th>
                <th className="text-right pb-2 text-qefa">FedAvg+QEFA</th>
                <th className="text-right pb-2 text-purple-400">FedProx+QEFA</th>
                <th className="text-right pb-2 text-slate-400">FedProx Gain</th>
                <th className="text-right pb-2 text-slate-400">FedAvg+QEFA Gain</th>
                <th className="text-right pb-2 text-slate-400">FedProx+QEFA Gain</th>
              </tr>
            </thead>
            <tbody>
              {seedResults.map(r => {
                const gainCell = (val?: number) => (
                  <td className={`py-2 text-right font-mono text-xs ${(val ?? 0) >= 0 ? 'text-green-400' : 'text-red-400'}`}>
                    {val != null ? `${val > 0 ? '+' : ''}${val.toFixed(2)}pp` : '—'}
                  </td>
                )
                return (
                  <tr key={r.seed} className="border-b border-border/50 hover:bg-card/50">
                    <td className="py-2 font-mono text-slate-300">{r.seed}</td>
                    <td className="py-2 text-right font-mono text-fedavg">
                      {r.fedavg_accuracy != null ? `${r.fedavg_accuracy.toFixed(2)}%` : '—'}
                    </td>
                    <td className="py-2 text-right font-mono text-fedprox">
                      {r.fedprox_accuracy != null ? `${r.fedprox_accuracy.toFixed(2)}%` : '—'}
                    </td>
                    <td className="py-2 text-right font-mono text-qefa">
                      {r.qefa_accuracy != null ? `${r.qefa_accuracy.toFixed(2)}%` : '—'}
                    </td>
                    <td className="py-2 text-right font-mono text-purple-400">
                      {r.fedprox_qefa_accuracy != null ? `${r.fedprox_qefa_accuracy.toFixed(2)}%` : '—'}
                    </td>
                    {gainCell(r.fedprox_gain)}
                    {gainCell(r.qefa_gain)}
                    {gainCell(r.fedprox_qefa_gain)}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
