import { useState, useEffect } from 'react'
import { getComparison, getExplanation, listResults } from '../api/results'
import type { ComparisonData, Mode, ExplainResponse, RunExplanation, ClientSummary } from '../types/api'
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, ReferenceLine, RadarChart,
  Radar, PolarGrid, PolarAngleAxis,
} from 'recharts'



const DIRECTION_COLOR: Record<string, string> = {
  upweighted:   'text-green-400',
  downweighted: 'text-red-400',
  unchanged:    'text-slate-400',
}

const DIRECTION_ICON: Record<string, string> = {
  upweighted:   '▲',
  downweighted: '▼',
  unchanged:    '●',
}

function QualityBadge({ label }: { label: string }) {
  const colors: Record<string, string> = {
    high:     'bg-green-500/15 text-green-400 border-green-500/30',
    moderate: 'bg-yellow-500/15 text-yellow-400 border-yellow-500/30',
    low:      'bg-red-500/15 text-red-400 border-red-500/30',
  }
  return (
    <span className={`text-[10px] font-bold uppercase px-1.5 py-0.5 rounded border ${colors[label] ?? 'bg-slate-700 text-slate-300 border-slate-600'}`}>
      {label}
    </span>
  )
}

// Component breakdown bar (for one quality component)
function ComponentBar({ name, value }: { name: string; value: number }) {
  const pct = Math.round(value * 100)
  const color = value >= 0.7 ? 'bg-green-500' : value >= 0.35 ? 'bg-yellow-500' : 'bg-red-500'
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className="w-24 text-slate-400 capitalize shrink-0">{name}</span>
      <div className="flex-1 h-1.5 bg-slate-700 rounded-full overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="w-8 text-right text-slate-300 font-mono">{value.toFixed(2)}</span>
    </div>
  )
}

// Client summary card
function ClientSummaryCard({ cs }: { cs: ClientSummary }) {
  const multiplier = cs.avg_weight / Math.max(cs.avg_size_weight, 0.001)
  return (
    <div className="bg-slate-800/60 border border-slate-700 rounded-xl p-4 space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-sm font-semibold text-slate-200">Client {cs.client_id}</span>
        <QualityBadge label={cs.quality_label} />
      </div>

      <div className="grid grid-cols-2 gap-2 text-xs">
        <div>
          <div className="text-slate-500 mb-0.5">Avg Weight (QEFA)</div>
          <div className="text-slate-100 font-mono font-bold text-base">{(cs.avg_weight * 100).toFixed(1)}%</div>
        </div>
        <div>
          <div className="text-slate-500 mb-0.5">Size Baseline (FedAvg)</div>
          <div className="text-slate-400 font-mono font-bold text-base">{(cs.avg_size_weight * 100).toFixed(1)}%</div>
        </div>
      </div>

      <div className="flex items-center gap-2 text-xs">
        <span className={`font-bold ${cs.trend === 'consistently upweighted' ? 'text-green-400' : cs.trend === 'consistently downweighted' ? 'text-red-400' : 'text-slate-400'}`}>
          {cs.trend === 'consistently upweighted' ? '▲' : cs.trend === 'consistently downweighted' ? '▼' : '●'}
          {' '}{(multiplier).toFixed(2)}× multiplier
        </span>
      </div>

      <div className="text-xs text-slate-400 leading-relaxed">{cs.trend_reason}</div>
    </div>
  )
}

// Per-round weight timeline — one row per round
function WeightTimeline({ run }: { run: RunExplanation }) {
  const clientIds = run.per_round[0]?.clients.map(c => c.client_id) ?? []
  const COLORS = ['#22c55e', '#f97316', '#3b82f6', '#a855f7']

  const data = run.per_round.map(r => {
    const row: Record<string, number | string> = { round: r.round + 1 }
    for (const c of r.clients) {
      row[`C${c.client_id} QEFA`]     = parseFloat((c.final_weight * 100).toFixed(2))
      row[`C${c.client_id} Baseline`] = parseFloat((c.size_weight  * 100).toFixed(2))
    }
    return row
  })

  return (
    <ResponsiveContainer width="100%" height={220}>
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
        <XAxis dataKey="round" stroke="#64748b" tick={{ fontSize: 11 }} label={{ value: 'Round', position: 'insideBottom', offset: -2, fill: '#64748b', fontSize: 11 }} />
        <YAxis stroke="#64748b" tick={{ fontSize: 11 }} tickFormatter={v => `${v}%`} domain={[0, 100]} />
        <Tooltip
          contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8, fontSize: 12 }}
          formatter={(v) => typeof v === 'number' ? `${v.toFixed(1)}%` : String(v)}
        />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {clientIds.map((cid, i) => (
          <>
            <Line key={`qefa-${cid}`}     type="monotone" dataKey={`C${cid} QEFA`}     stroke={COLORS[i % COLORS.length]} strokeWidth={2} dot={false} />
            <Line key={`baseline-${cid}`} type="monotone" dataKey={`C${cid} Baseline`} stroke={COLORS[i % COLORS.length]} strokeWidth={1} strokeDasharray="4 3" dot={false} opacity={0.5} />
          </>
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}

// Radar chart for quality component breakdown of a single round
function QualityRadar({ run, roundIdx }: { run: RunExplanation; roundIdx: number }) {
  const round = run.per_round[roundIdx]
  if (!round) return null

  const COMPONENTS = ['stability', 'convergence', 'reliability', 'performance']
  const COLORS = ['#22c55e', '#f97316', '#3b82f6', '#a855f7']

  const data = COMPONENTS.map(comp => {
    const entry: Record<string, number | string> = { component: comp.slice(0, 5) }
    for (const c of round.clients) {
      entry[`C${c.client_id}`] = parseFloat(((c.components[comp] ?? 0.5) * 100).toFixed(1))
    }
    return entry
  })

  return (
    <ResponsiveContainer width="100%" height={220}>
      <RadarChart data={data}>
        <PolarGrid stroke="#334155" />
        <PolarAngleAxis dataKey="component" tick={{ fontSize: 11, fill: '#94a3b8' }} />
        {round.clients.map((c, i) => (
          <Radar
            key={c.client_id}
            name={`Client ${c.client_id}`}
            dataKey={`C${c.client_id}`}
            stroke={COLORS[i % COLORS.length]}
            fill={COLORS[i % COLORS.length]}
            fillOpacity={0.15}
            strokeWidth={2}
          />
        ))}
        <Legend wrapperStyle={{ fontSize: 11 }} />
        <Tooltip
          contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8, fontSize: 12 }}
          formatter={(v) => typeof v === 'number' ? `${v.toFixed(1)}%` : String(v)}
        />
      </RadarChart>
    </ResponsiveContainer>
  )
}

// Full explainability panel for one run
function RunExplainPanel({ run }: { run: RunExplanation }) {
  const [selectedRound, setSelectedRound] = useState(0)
  const round = run.per_round[selectedRound]

  return (
    <div className="space-y-5">
      {/* Narrative */}
      <div className="bg-blue-500/10 border border-blue-500/20 rounded-xl p-4">
        <div className="text-xs font-bold uppercase tracking-widest text-blue-400 mb-2">Summary</div>
        <p className="text-sm text-slate-300 leading-relaxed">{run.narrative}</p>
      </div>

      {/* Client summary cards */}
      <div>
        <div className="text-xs font-semibold text-slate-400 uppercase tracking-widest mb-3">Client Profiles (avg over {run.num_rounds} rounds)</div>
        <div className="grid grid-cols-2 gap-3">
          {run.client_summaries.map(cs => <ClientSummaryCard key={cs.client_id} cs={cs} />)}
        </div>
      </div>

      {/* Weight evolution chart */}
      <div className="card">
        <div className="text-sm font-semibold text-slate-300 mb-1">Weight Evolution</div>
        <p className="text-xs text-slate-500 mb-4">Solid = QEFA weight · Dashed = size baseline (what FedAvg would give)</p>
        <WeightTimeline run={run} />
      </div>

      {/* Round-level inspector */}
      <div className="card space-y-4">
        <div className="flex items-center justify-between">
          <div className="text-sm font-semibold text-slate-300">Round Inspector</div>
          <select
            value={selectedRound}
            onChange={e => setSelectedRound(Number(e.target.value))}
            className="bg-slate-800 border border-slate-700 rounded-lg px-2 py-1 text-xs text-slate-200"
          >
            {run.per_round.map((r, i) => (
              <option key={i} value={i}>Round {r.round + 1}</option>
            ))}
          </select>
        </div>

        {round && (
          <div className="grid grid-cols-2 gap-6">
            {/* Per-client breakdown */}
            <div className="space-y-4">
              {round.clients.map(c => (
                <div key={c.client_id} className="space-y-2">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-bold text-slate-200">Client {c.client_id}</span>
                    <span className={`text-xs font-bold ${DIRECTION_COLOR[c.direction]}`}>
                      {DIRECTION_ICON[c.direction]} {c.direction}
                    </span>
                    <QualityBadge label={c.quality_label} />
                  </div>
                  <div className="text-xs text-slate-400 leading-relaxed">{c.reason}</div>
                  <div className="space-y-1 pt-1">
                    {Object.entries(c.components).map(([k, v]) => (
                      <ComponentBar key={k} name={k} value={v} />
                    ))}
                  </div>
                  <div className="flex gap-4 text-xs text-slate-500 pt-1">
                    <span>Weight <span className="text-slate-200 font-mono">{(c.final_weight * 100).toFixed(1)}%</span></span>
                    <span>Baseline <span className="text-slate-400 font-mono">{(c.size_weight * 100).toFixed(1)}%</span></span>
                    <span className={`font-mono ${c.weight_delta > 0 ? 'text-green-400' : c.weight_delta < 0 ? 'text-red-400' : 'text-slate-500'}`}>
                      {c.weight_delta > 0 ? '+' : ''}{(c.weight_delta * 100).toFixed(1)}pp
                    </span>
                  </div>
                </div>
              ))}
            </div>

            {/* Radar quality breakdown */}
            <div>
              <div className="text-xs text-slate-500 mb-2">Quality Components — Round {round.round + 1}</div>
              <QualityRadar run={run} roundIdx={selectedRound} />
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

// Main Comparison page 

export default function Comparison() {
  const [mode, setMode]       = useState<Mode>('non_iid')
  const [dataset, setDataset] = useState<'mnist' | 'cifar10'>('mnist')
  const [data, setData]       = useState<ComparisonData | null>(null)
  const [error, setError]     = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  // Explainability state
  const [jobList, setJobList]           = useState<{ job_id: string; mode: string }[]>([])
  const [selectedJobId, setSelectedJobId] = useState<string>('')
  const [explain, setExplain]           = useState<ExplainResponse | null>(null)
  const [explainError, setExplainError] = useState<string | null>(null)
  const [explainLoading, setExplainLoading] = useState(false)
  const [selectedRunIdx, setSelectedRunIdx] = useState(0)

  useEffect(() => {
    setLoading(true)
    setError(null)
    getComparison(mode, dataset)
      .then(r => setData(r.data))
      .catch(() => setError('No results found. Run a training job first.'))
      .finally(() => setLoading(false))
  }, [mode, dataset])

  // Load completed jobs for the explain panel picker
  useEffect(() => {
    listResults()
      .then(r => {
        const jobs = (r.data as any).jobs ?? []
        setJobList(jobs.map((j: any) => ({ job_id: j.job_id, mode: j.mode ?? '' })))
        if (jobs.length && !selectedJobId) setSelectedJobId(jobs[0].job_id)
      })
      .catch(() => {})
  }, [])

  function loadExplanation(jobId: string) {
    if (!jobId) return
    setExplainLoading(true)
    setExplainError(null)
    setExplain(null)
    getExplanation(jobId)
      .then(r => { setExplain(r.data); setSelectedRunIdx(0) })
      .catch(err => {
        const msg = err?.response?.data?.detail ?? 'Failed to load explanation.'
        setExplainError(msg)
      })
      .finally(() => setExplainLoading(false))
  }

  // Build learning curve data (average across seeds)
  const learningCurve = (() => {
    if (!data) return []
    const seeds = data.seed_summaries.filter(s => s.fedavg_rounds)
    if (!seeds.length) return []
    const len = seeds[0].fedavg_rounds!.length
    return Array.from({ length: len }, (_, i) => ({
      round:          i + 1,
      FedAvg:         seeds.reduce((a, s) => a + (s.fedavg_rounds![i]       ?? 0), 0) / seeds.length,
      FedProx:         seeds.reduce((a, s) => a + (s.fedprox_rounds?.[i]     ?? 0), 0) / seeds.length,
      'FedAvg+QEFA':   seeds.reduce((a, s) => a + (s.qefa_rounds?.[i]        ?? 0), 0) / seeds.length,
      'FedProx+QEFA': seeds.reduce((a, s) => a + (s.fedprox_qefa_rounds?.[i] ?? 0), 0) / seeds.length,
    }))
  })()

  const perSeedData = data?.seed_summaries.map(s => ({
    seed:           `S${s.seed}`,
    FedAvg:          s.fedavg_accuracy,
    FedProx:         s.fedprox_accuracy,
    'FedAvg+QEFA':   s.qefa_accuracy,
    'FedProx+QEFA':  s.fedprox_qefa_accuracy,
  })) ?? []

  const gainData = data?.seed_summaries.map(s => ({
    seed:              `S${s.seed}`,
    'FedProx Gain':      s.fedprox_gain,
    'FedAvg+QEFA Gain':  s.qefa_gain,
    'FedProx+QEFA Gain': s.fedprox_qefa_gain,
  })) ?? []

  return (
    <div className="p-6 space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">Comparison Results</h1>
          <p className="text-slate-400 text-sm mt-1">FedAvg vs FedProx vs QEFA</p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={dataset}
            onChange={e => setDataset(e.target.value as 'mnist' | 'cifar10')}
            className="bg-card border border-border rounded-lg px-3 py-1.5 text-sm text-slate-100"
          >
            <option value="mnist">MNIST</option>
            <option value="cifar10">CIFAR-10</option>
          </select>
          <select
            value={mode}
            onChange={e => setMode(e.target.value as Mode)}
            className="bg-card border border-border rounded-lg px-3 py-1.5 text-sm text-slate-100"
          >
            <option value="non_iid">Non-IID</option>
            <option value="iid">IID</option>
          </select>
        </div>
      </div>

      {loading && <p className="text-slate-400 text-sm">Loading...</p>}
      {error   && <p className="text-red-400 text-sm bg-red-500/10 border border-red-500/20 rounded-lg p-4">{error}</p>}

      {data && (
        <>
          {/* Summary cards */}
          <div className="grid grid-cols-4 gap-4">
            {([
              { key: 'fedavg',       label: 'FedAvg',       color: 'text-fedavg',  stats: data.fedavg },
              { key: 'fedprox',      label: 'FedProx',      color: 'text-fedprox', stats: data.fedprox },
              { key: 'qefa',         label: 'FedAvg+QEFA',  color: 'text-qefa',    stats: data.qefa },
              { key: 'fedprox_qefa', label: 'FedProx+QEFA', color: 'text-purple-400', stats: data.fedprox_qefa },
            ] as const).map(({ label, color, stats }) => (
              <div key={label} className="card space-y-2">
                <span className={`text-xs font-bold uppercase tracking-widest ${color}`}>{label}</span>
                <div className={`text-3xl font-bold font-mono ${color}`}>
                  {stats.mean.toFixed(2)}%
                </div>
                <div className="text-slate-400 text-xs">
                  ±{stats.std.toFixed(2)}% &nbsp;·&nbsp; [{stats.min.toFixed(2)}%, {stats.max.toFixed(2)}%]
                </div>
                {stats.win_rate != null && (
                  <div className={`text-xs font-medium ${stats.win_rate >= 0.6 ? 'text-green-400' : 'text-red-400'}`}>
                    Win rate: {Math.round(stats.win_rate * data.num_seeds)}/{data.num_seeds}
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* Learning curves */}
          {learningCurve.length > 0 && (
            <div className="card">
              <h2 className="text-sm font-semibold text-slate-300 mb-4">
                Convergence (Accuracy vs Round) — avg across {data.num_seeds} seeds
              </h2>
              <ResponsiveContainer width="100%" height={280}>
                <LineChart data={learningCurve}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis dataKey="round" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={['auto', 'auto']} />
                  <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }} />
                  <Legend />
                  <Line type="monotone" dataKey="FedAvg"         stroke="#3b82f6" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="FedProx"        stroke="#f97316" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="FedAvg+QEFA"    stroke="#22c55e" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="FedProx+QEFA"   stroke="#a855f7" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

          {/* Per-seed + Gain side by side */}
          <div className="grid grid-cols-2 gap-4">
            <div className="card">
              <h2 className="text-sm font-semibold text-slate-300 mb-4">Per-Seed Accuracy</h2>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={perSeedData} barSize={8}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis dataKey="seed" stroke="#64748b" tick={{ fontSize: 10 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 10 }} domain={['auto', 'auto']} />
                  <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }} />
                  <Legend />
                  <Bar dataKey="FedAvg"         fill="#3b82f6" />
                  <Bar dataKey="FedProx"        fill="#f97316" />
                  <Bar dataKey="FedAvg+QEFA"    fill="#22c55e" />
                  <Bar dataKey="FedProx+QEFA"   fill="#a855f7" />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="card">
              <h2 className="text-sm font-semibold text-slate-300 mb-4">Gain over FedAvg (per seed)</h2>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={gainData} barSize={10}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                  <XAxis dataKey="seed" stroke="#64748b" tick={{ fontSize: 10 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }} />
                  <Legend />
                  <ReferenceLine y={0} stroke="#64748b" />
                  <Bar dataKey="FedProx Gain"      fill="#f97316" />
                  <Bar dataKey="FedAvg+QEFA Gain"  fill="#22c55e" />
                  <Bar dataKey="FedProx+QEFA Gain" fill="#a855f7" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      )}

      {/* QEFA Explainability Panel */}
      <div className="border-t border-slate-700 pt-6 space-y-5">
        <div>
          <h2 className="text-lg font-bold text-slate-100">Aggregation Decision Explainability</h2>
          <p className="text-slate-400 text-sm mt-1">
            Why each client was up/downweighted — compare FedAvg+QEFA vs FedProx+QEFA side by side
          </p>
        </div>

        {/* Job picker */}
        <div className="flex items-center gap-3">
          <select
            value={selectedJobId}
            onChange={e => setSelectedJobId(e.target.value)}
            className="bg-card border border-border rounded-lg px-3 py-1.5 text-sm text-slate-100 flex-1 max-w-sm"
          >
            {jobList.length === 0 && <option value="">No completed jobs</option>}
            {jobList.map(j => (
              <option key={j.job_id} value={j.job_id}>
                {j.job_id.slice(0, 8)}… ({j.mode})
              </option>
            ))}
          </select>
          <button
            onClick={() => loadExplanation(selectedJobId)}
            disabled={!selectedJobId || explainLoading}
            className="bg-qefa/20 hover:bg-qefa/30 border border-qefa/40 text-qefa text-sm font-medium px-4 py-1.5 rounded-lg disabled:opacity-40 transition-colors"
          >
            {explainLoading ? 'Loading…' : 'Explain'}
          </button>
        </div>

        {explainError && (
          <p className="text-red-400 text-sm bg-red-500/10 border border-red-500/20 rounded-lg p-3">{explainError}</p>
        )}

        {explain && explain.runs.length > 0 && (() => {
          // Split runs by strategy
          const fedavgQefaRuns  = explain.runs.filter(r => r.strategy === 'qefa')
          const fedproxQefaRuns = explain.runs.filter(r => r.strategy === 'fedprox_qefa')

          // Seed selectors per strategy — find unique seeds
          const allSeeds = [...new Set(explain.runs.map(r => r.seed))]

          return (
            <div className="space-y-4">
              {/* Seed selector */}
              {allSeeds.length > 1 && (
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="text-xs text-slate-400">Seed:</span>
                  {allSeeds.map((seed, i) => (
                    <button
                      key={seed ?? i}
                      onClick={() => setSelectedRunIdx(i)}
                      className={`text-xs px-2.5 py-1 rounded-md border transition-colors ${
                        i === selectedRunIdx
                          ? 'bg-qefa/20 border-qefa/40 text-qefa font-semibold'
                          : 'bg-slate-800 border-slate-700 text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      Seed {seed ?? i + 1}
                    </button>
                  ))}
                </div>
              )}

              {/* Side-by-side panels */}
              <div className={`grid gap-6 ${fedproxQefaRuns.length > 0 ? 'grid-cols-2' : 'grid-cols-1'}`}>
                {/* FedAvg+QEFA */}
                {fedavgQefaRuns.length > 0 && (() => {
                  const run = fedavgQefaRuns[Math.min(selectedRunIdx, fedavgQefaRuns.length - 1)]
                  return (
                    <div className="space-y-3">
                      <div className="flex items-center gap-2">
                        <div className="w-2.5 h-2.5 rounded-full bg-green-500" />
                        <span className="text-sm font-bold text-qefa">FedAvg+QEFA</span>
                        <span className="text-xs text-slate-500">standard clients · quality aggregation</span>
                      </div>
                      <RunExplainPanel run={run} />
                    </div>
                  )
                })()}

                {/* FedProx+QEFA */}
                {fedproxQefaRuns.length > 0 && (() => {
                  const run = fedproxQefaRuns[Math.min(selectedRunIdx, fedproxQefaRuns.length - 1)]
                  return (
                    <div className="space-y-3">
                      <div className="flex items-center gap-2">
                        <div className="w-2.5 h-2.5 rounded-full bg-purple-500" />
                        <span className="text-sm font-bold text-purple-400">FedProx+QEFA</span>
                        <span className="text-xs text-slate-500">proximal clients · quality aggregation</span>
                      </div>
                      <RunExplainPanel run={run} />
                    </div>
                  )
                })()}
              </div>
            </div>
          )
        })()}
      </div>
    </div>
  )
}
