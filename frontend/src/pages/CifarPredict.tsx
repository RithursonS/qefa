import { useRef, useState, useCallback } from 'react'
import { Eraser, Zap, RotateCcw, Upload } from 'lucide-react'
import { predict, noiseSweep } from '../api/predict'
import type { PredictResponse, NoiseSweepPoint } from '../types/api'
import {
  BarChart, Bar, Cell, XAxis, YAxis, Tooltip, ResponsiveContainer,
  LineChart, Line, CartesianGrid, Legend, ReferenceLine,
} from 'recharts'

const CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

function ProbBars({ probs, prediction }: { probs: number[]; prediction: number }) {
  const data = CIFAR10_CLASSES.map((cls, i) => ({ cls, prob: +(probs[i] * 100).toFixed(1), idx: i }))
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} layout="vertical" barSize={10} margin={{ left: 4, right: 16 }}>
        <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 9 }} stroke="#64748b" />
        <YAxis type="category" dataKey="cls" tick={{ fontSize: 9 }} stroke="#64748b" width={64} />
        <Tooltip
          formatter={(v) => [`${v}%`]}
          contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 6, fontSize: 11 }}
        />
        <Bar dataKey="prob" radius={[0, 3, 3, 0]}>
          {data.map((d, i) => (
            <Cell key={i} fill={d.idx === prediction ? '#22c55e' : '#3b82f6'} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Resize an uploaded image to 32×32 RGB, matching CIFAR-10 layout. Returns base64 PNG. */
function processImageToCifar(src: string): Promise<string> {
  return new Promise((resolve) => {
    const img = new Image()
    img.onload = () => {
      const tmp = document.createElement('canvas')
      tmp.width = tmp.height = 32
      const ctx = tmp.getContext('2d')!
      ctx.fillStyle = '#000'
      ctx.fillRect(0, 0, 32, 32)
      const scale = Math.min(30 / img.width, 30 / img.height)
      const w = img.width  * scale
      const h = img.height * scale
      ctx.drawImage(img, (32 - w) / 2, (32 - h) / 2, w, h)
      resolve(tmp.toDataURL('image/png').split(',')[1])
    }
    img.src = src
  })
}

export default function CifarPredict() {
  const fileRef = useRef<HTMLInputElement>(null)

  const [uploadSrc, setUploadSrc] = useState<string | null>(null)
  const [uploadB64, setUploadB64] = useState<string | null>(null)
  const [dragOver, setDragOver]   = useState(false)

  const [result, setResult]       = useState<PredictResponse | null>(null)
  const [noise, setNoise]         = useState(0)
  const [sweepData, setSweepData] = useState<NoiseSweepPoint[]>([])
  const [loading, setLoading]     = useState(false)
  const [sweeping, setSweeping]   = useState(false)

  const handleFile = useCallback(async (file: File) => {
    if (!file.type.startsWith('image/')) return
    const reader = new FileReader()
    reader.onload = async (e) => {
      const src = e.target!.result as string
      setUploadSrc(src)
      const b64 = await processImageToCifar(src)
      setUploadB64(b64)
      setResult(null)
      setSweepData([])
    }
    reader.readAsDataURL(file)
  }, [])

  const onFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) handleFile(file)
  }

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (file) handleFile(file)
  }

  const handlePredict = async () => {
    if (!uploadB64) return
    setLoading(true)
    try {
      const res = await predict(uploadB64, noise, 'cifar10')
      setResult(res.data)
    } catch (e) { console.error(e) }
    finally { setLoading(false) }
  }

  const handleSweep = async () => {
    if (!uploadB64) return
    setSweeping(true)
    try {
      const res = await noiseSweep(uploadB64, undefined, 'cifar10')
      setSweepData(res.data.points)
    } catch (e) { console.error(e) }
    finally { setSweeping(false) }
  }

  const clearAll = () => {
    setUploadSrc(null)
    setUploadB64(null)
    setResult(null)
    setSweepData([])
    if (fileRef.current) fileRef.current.value = ''
  }

  const predictions = result
    ? [result.fedavg, result.fedprox, result.qefa, result.fedprox_qefa].filter(Boolean)
    : []
  const allAgree = predictions.length >= 2 &&
    predictions.every(p => p!.prediction === predictions[0]!.prediction)

  return (
    <div className="p-6 space-y-6">
      <div>
        <h1 className="text-2xl font-bold">CIFAR-10 Predictor</h1>
        <p className="text-slate-400 text-sm mt-1">
          Upload a photo — all 4 models classify across 10 object categories
        </p>
      </div>

      <div className="grid grid-cols-2 gap-6">
        {/* Left: upload */}
        <div className="space-y-4">
          <div className="card space-y-3">
            <p className="text-xs text-slate-400 uppercase tracking-widest">Upload an image</p>

            <div
              onClick={() => fileRef.current?.click()}
              onDragOver={e => { e.preventDefault(); setDragOver(true) }}
              onDragLeave={() => setDragOver(false)}
              onDrop={onDrop}
              className={`flex flex-col items-center justify-center gap-3 rounded-lg border-2 border-dashed
                cursor-pointer transition-colors h-48
                ${dragOver ? 'border-qefa bg-green-500/5' : 'border-border hover:border-slate-500'}`}
            >
              <Upload size={28} className="text-slate-500" />
              <div className="text-center">
                <p className="text-sm text-slate-300">Drop image here or click to browse</p>
                <p className="text-xs text-slate-500 mt-1">Airplane · Cat · Dog · Ship · etc.</p>
              </div>
            </div>
            <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={onFileChange} />

            {/* Preview */}
            {uploadSrc && uploadB64 && (
              <div className="flex items-center gap-4 bg-base rounded-lg p-3">
                <div className="space-y-1 text-center">
                  <p className="text-xs text-slate-500">Original</p>
                  <img src={uploadSrc} alt="uploaded"
                    className="w-20 h-20 object-contain rounded border border-border bg-black" />
                </div>
                <div className="text-slate-600 text-lg">→</div>
                <div className="space-y-1 text-center">
                  <p className="text-xs text-slate-500">Processed (32×32)</p>
                  <img
                    src={`data:image/png;base64,${uploadB64}`}
                    alt="32x32 preview"
                    className="w-20 h-20 rounded border border-border"
                    style={{ imageRendering: 'pixelated' }}
                  />
                </div>
                <div className="flex-1 text-xs text-slate-500 leading-relaxed">
                  Resized to 32×32 RGB to match CIFAR-10 distribution
                </div>
              </div>
            )}

            <div className="flex gap-3">
              <button onClick={clearAll} disabled={!uploadB64}
                className="btn-secondary flex items-center gap-2 flex-1 disabled:opacity-40">
                <Eraser size={14} /> Clear
              </button>
              <button onClick={handlePredict} disabled={loading || !uploadB64}
                className="btn-primary flex items-center gap-2 flex-1 disabled:opacity-40">
                <Zap size={14} /> {loading ? 'Predicting…' : 'Predict →'}
              </button>
            </div>
          </div>

          {/* Noise slider */}
          <div className="card space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs text-slate-400 uppercase tracking-widest">Input Noise</span>
              <span className="text-sm font-mono text-slate-200">{Math.round(noise * 100)}%</span>
            </div>
            <input
              type="range" min={0} max={1} step={0.05} value={noise}
              onChange={e => setNoise(Number(e.target.value))}
              className="w-full accent-qefa"
            />
            <p className="text-xs text-slate-500">
              Gaussian noise added before inference — tests model robustness
            </p>
            {result?.noisy_image_b64 && (
              <img
                src={`data:image/png;base64,${result.noisy_image_b64}`}
                alt="noisy preview"
                className="w-20 h-20 rounded border border-border"
                style={{ imageRendering: 'pixelated' }}
              />
            )}
          </div>

          {/* Class legend */}
          <div className="card">
            <p className="text-xs text-slate-400 uppercase tracking-widest mb-3">CIFAR-10 Classes</p>
            <div className="grid grid-cols-2 gap-1.5">
              {CIFAR10_CLASSES.map((cls, i) => (
                <div key={cls} className="flex items-center gap-2 text-xs text-slate-400">
                  <span className="font-mono text-slate-600 w-4">{i}</span>
                  <span className="capitalize">{cls}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Right: predictions */}
        <div className="space-y-4">
          {!result ? (
            <div className="card h-full flex flex-col items-center justify-center text-center gap-3">
              <div className="text-4xl">🖼️</div>
              <p className="text-slate-300 font-medium">Upload an image and hit Predict</p>
              <p className="text-slate-500 text-sm">All 4 models will classify simultaneously</p>
            </div>
          ) : (
            <>
              {allAgree && (
                <div className="bg-green-500/10 border border-green-500/20 rounded-lg px-4 py-2 text-sm text-green-400 flex items-center gap-2">
                  ✓ All models agree: "{predictions[0]?.label}"
                  <span className="ml-auto text-xs text-slate-400">{result.inference_ms}ms</span>
                </div>
              )}

              <div className="grid grid-cols-2 gap-3">
                {([
                  { key: 'fedavg',       label: 'FedAvg',       color: '#3b82f6' },
                  { key: 'fedprox',      label: 'FedProx',      color: '#f97316' },
                  { key: 'qefa',         label: 'FedAvg+QEFA',  color: '#22c55e' },
                  { key: 'fedprox_qefa', label: 'FedProx+QEFA', color: '#a855f7' },
                ] as const).map(({ key, label, color }) => {
                  const pred = result[key]
                  if (!pred) return (
                    <div key={key} className="card text-center text-slate-500 text-xs p-3">
                      {label}<br />not loaded
                    </div>
                  )
                  return (
                    <div key={key} className="card space-y-2">
                      <span className="text-xs font-bold" style={{ color }}>{label}</span>
                      <div className="text-center">
                        <div className="text-xl font-bold capitalize" style={{ color }}>
                          {pred.label}
                        </div>
                        <div className="text-xs text-slate-400 mt-1">
                          {(pred.confidence * 100).toFixed(1)}% conf
                        </div>
                      </div>
                      <ProbBars probs={pred.probabilities} prediction={pred.prediction} />
                    </div>
                  )
                })}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Noise sweep */}
      <div className="card space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-300">Confidence vs Noise Level</h2>
            <p className="text-xs text-slate-500 mt-0.5">How each model degrades as input noise increases</p>
          </div>
          <button onClick={handleSweep} disabled={sweeping || !uploadB64}
            className="btn-secondary flex items-center gap-2 text-xs disabled:opacity-40">
            <RotateCcw size={12} /> {sweeping ? 'Running…' : 'Run Sweep'}
          </button>
        </div>

        {sweepData.length > 0 ? (
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={sweepData.map(p => ({
              noise:          `${Math.round(p.noise_level * 100)}%`,
              FedAvg:         p.fedavg_conf       != null ? +(p.fedavg_conf       * 100).toFixed(1) : undefined,
              FedProx:        p.fedprox_conf      != null ? +(p.fedprox_conf      * 100).toFixed(1) : undefined,
              'FedAvg+QEFA':  p.qefa_conf         != null ? +(p.qefa_conf         * 100).toFixed(1) : undefined,
              'FedProx+QEFA': p.fedprox_qefa_conf != null ? +(p.fedprox_qefa_conf * 100).toFixed(1) : undefined,
            }))}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
              <XAxis dataKey="noise" stroke="#64748b" tick={{ fontSize: 10 }} />
              <YAxis stroke="#64748b" tick={{ fontSize: 10 }} domain={[0, 100]}
                     label={{ value: 'Confidence (%)', angle: -90, position: 'insideLeft',
                              fill: '#64748b', fontSize: 10 }} />
              <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }} />
              <Legend />
              <ReferenceLine y={50} stroke="#475569" strokeDasharray="4 4" />
              <Line type="monotone" dataKey="FedAvg"         stroke="#3b82f6" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="FedProx"        stroke="#f97316" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="FedAvg+QEFA"    stroke="#22c55e" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="FedProx+QEFA"   stroke="#a855f7" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <div className="h-32 flex items-center justify-center text-slate-500 text-sm">
            {uploadB64 ? 'Click "Run Sweep" to see robustness curves' : 'Upload an image first'}
          </div>
        )}
      </div>
    </div>
  )
}
