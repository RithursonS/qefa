import { useRef, useState, useEffect, useCallback } from 'react'
import { Eraser, Zap, RotateCcw, Upload, Pencil } from 'lucide-react'
import { predict, noiseSweep } from '../api/predict'
import type { PredictResponse, NoiseSweepPoint } from '../types/api'
import {
  BarChart, Bar, Cell, XAxis, YAxis, Tooltip, ResponsiveContainer,
  LineChart, Line, CartesianGrid, Legend, ReferenceLine,
} from 'recharts'

const DIGITS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

function ProbBars({ probs, prediction }: { probs: number[]; prediction: number }) {
  const data = DIGITS.map(d => ({ digit: String(d), prob: +(probs[d] * 100).toFixed(1) }))
  return (
    <ResponsiveContainer width="100%" height={180}>
      <BarChart data={data} layout="vertical" barSize={10} margin={{ left: 4, right: 16 }}>
        <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 9 }} stroke="#64748b" />
        <YAxis type="category" dataKey="digit" tick={{ fontSize: 10 }} stroke="#64748b" width={16} />
        <Tooltip
          formatter={(v) => [`${v}%`]}
          contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 6, fontSize: 11 }}
        />
        <Bar dataKey="prob" fill="#22c55e" radius={[0, 3, 3, 0]}>
          {data.map((d, i) => (
            <Cell key={i} fill={parseInt(d.digit) === prediction ? '#22c55e' : '#3b82f6'} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Resize an uploaded image to 28×28 grayscale, matching MNIST pixel layout. */
function processImageToMnist(src: string): Promise<string> {
  return new Promise((resolve) => {
    const img = new Image()
    img.onload = () => {
      const tmp = document.createElement('canvas')
      tmp.width = tmp.height = 28
      const ctx = tmp.getContext('2d')!

      // Black background
      ctx.fillStyle = '#000'
      ctx.fillRect(0, 0, 28, 28)

      // Fit the image inside 28×28 keeping aspect ratio, centered
      const scale = Math.min(24 / img.width, 24 / img.height) // leave 2px padding
      const w = img.width  * scale
      const h = img.height * scale
      const dx = (28 - w) / 2
      const dy = (28 - h) / 2
      ctx.drawImage(img, dx, dy, w, h)

      // Convert to grayscale in-place
      const id = ctx.getImageData(0, 0, 28, 28)
      for (let i = 0; i < id.data.length; i += 4) {
        const g = Math.round(0.299 * id.data[i] + 0.587 * id.data[i + 1] + 0.114 * id.data[i + 2])
        id.data[i] = id.data[i + 1] = id.data[i + 2] = g
        id.data[i + 3] = 255
      }
      ctx.putImageData(id, 0, 0)

      resolve(tmp.toDataURL('image/png').split(',')[1])
    }
    img.src = src
  })
}

export default function Predict() {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const drawing   = useRef(false)
  const fileRef   = useRef<HTMLInputElement>(null)

  const [mode, setMode]           = useState<'draw' | 'upload'>('draw')
  const [uploadSrc, setUploadSrc] = useState<string | null>(null)   // original file dataURL
  const [uploadB64, setUploadB64] = useState<string | null>(null)   // processed 28×28 b64
  const [dragOver, setDragOver]   = useState(false)

  const [result, setResult]       = useState<PredictResponse | null>(null)
  const [noise, setNoise]         = useState(0)
  const [sweepData, setSweepData] = useState<NoiseSweepPoint[]>([])
  const [loading, setLoading]     = useState(false)
  const [sweeping, setSweeping]   = useState(false)

  // Init canvas
  useEffect(() => {
    const canvas = canvasRef.current!
    const ctx = canvas.getContext('2d')!
    ctx.fillStyle = '#000'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
  }, [])

  // Canvas drawing
  const getPos = (e: React.MouseEvent | React.TouchEvent, canvas: HTMLCanvasElement) => {
    const rect  = canvas.getBoundingClientRect()
    const scaleX = canvas.width  / rect.width
    const scaleY = canvas.height / rect.height
    const clientX = 'touches' in e ? e.touches[0].clientX : e.clientX
    const clientY = 'touches' in e ? e.touches[0].clientY : e.clientY
    return { x: (clientX - rect.left) * scaleX, y: (clientY - rect.top) * scaleY }
  }

  const startDraw = (e: React.MouseEvent | React.TouchEvent) => {
    drawing.current = true
    const canvas = canvasRef.current!
    const { x, y } = getPos(e, canvas)
    canvas.getContext('2d')!.beginPath()
    canvas.getContext('2d')!.moveTo(x, y)
  }

  const draw = (e: React.MouseEvent | React.TouchEvent) => {
    if (!drawing.current) return
    const canvas = canvasRef.current!
    const ctx = canvas.getContext('2d')!
    ctx.lineWidth   = 18
    ctx.lineCap     = 'round'
    ctx.strokeStyle = '#fff'
    const { x, y } = getPos(e, canvas)
    ctx.lineTo(x, y)
    ctx.stroke()
  }

  const stopDraw = () => { drawing.current = false }

  const clearCanvas = () => {
    const canvas = canvasRef.current!
    const ctx = canvas.getContext('2d')!
    ctx.fillStyle = '#000'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    setResult(null)
    setSweepData([])
  }

  const getCanvasB64 = () => {
    const canvas = canvasRef.current!
    const tmp = document.createElement('canvas')
    tmp.width = tmp.height = 28
    tmp.getContext('2d')!.drawImage(canvas, 0, 0, 28, 28)
    return tmp.toDataURL('image/png').split(',')[1]
  }

  // Image upload
  const handleFile = useCallback(async (file: File) => {
    if (!file.type.startsWith('image/')) return
    const reader = new FileReader()
    reader.onload = async (e) => {
      const src = e.target!.result as string
      setUploadSrc(src)
      const b64 = await processImageToMnist(src)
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

  // Active image (draw or upload)
  const getActiveB64 = (): string | null => {
    if (mode === 'upload') return uploadB64
    return getCanvasB64()
  }

  // Predict / sweep
  const handlePredict = async () => {
    const b64 = getActiveB64()
    if (!b64) return
    setLoading(true)
    try {
      const res = await predict(b64, noise)
      setResult(res.data)
    } catch (e) { console.error(e) }
    finally { setLoading(false) }
  }

  const handleSweep = async () => {
    const b64 = getActiveB64()
    if (!b64) return
    setSweeping(true)
    try {
      const res = await noiseSweep(b64)
      setSweepData(res.data.points)
    } catch (e) { console.error(e) }
    finally { setSweeping(false) }
  }

  const predictions = result ? [result.fedavg, result.fedprox, result.qefa, result.fedprox_qefa].filter(Boolean) : []
  const allAgree = predictions.length >= 2 && predictions.every(p => p!.prediction === predictions[0]!.prediction)

  const canPredict = mode === 'draw' || uploadB64 !== null

  return (
    <div className="p-6 space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Image Predictor</h1>
        <p className="text-slate-400 text-sm mt-1">Draw or upload a digit — all 4 models predict simultaneously</p>
      </div>

      <div className="grid grid-cols-2 gap-6">
        {/* ── Left panel ── */}
        <div className="space-y-4">
          <div className="card space-y-3">
            {/* Mode tabs */}
            <div className="flex gap-1 bg-base rounded-lg p-1 w-fit">
              <button
                onClick={() => setMode('draw')}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors
                  ${mode === 'draw' ? 'bg-card text-slate-100 shadow' : 'text-slate-400 hover:text-slate-200'}`}
              >
                <Pencil size={12} /> Draw
              </button>
              <button
                onClick={() => setMode('upload')}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors
                  ${mode === 'upload' ? 'bg-card text-slate-100 shadow' : 'text-slate-400 hover:text-slate-200'}`}
              >
                <Upload size={12} /> Upload Image
              </button>
            </div>

            {/* Draw mode */}
            {mode === 'draw' && (
              <>
                <p className="text-xs text-slate-400 uppercase tracking-widest">Draw a digit (0–9)</p>
                <canvas
                  ref={canvasRef}
                  width={280} height={280}
                  className="w-full rounded-lg cursor-crosshair border border-border touch-none"
                  onMouseDown={startDraw} onMouseMove={draw}
                  onMouseUp={stopDraw}   onMouseLeave={stopDraw}
                  onTouchStart={startDraw} onTouchMove={draw} onTouchEnd={stopDraw}
                />
                <div className="flex gap-3">
                  <button onClick={clearCanvas} className="btn-secondary flex items-center gap-2 flex-1">
                    <Eraser size={14} /> Clear
                  </button>
                  <button onClick={handlePredict} disabled={loading}
                    className="btn-primary flex items-center gap-2 flex-1">
                    <Zap size={14} /> {loading ? 'Predicting…' : 'Predict →'}
                  </button>
                </div>
              </>
            )}

            {/* Upload mode */}
            {mode === 'upload' && (
              <>
                <p className="text-xs text-slate-400 uppercase tracking-widest">
                  Upload a digit image — PNG, JPG, or real MNIST sample
                </p>

                {/* Drop zone */}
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
                    <p className="text-xs text-slate-500 mt-1">PNG · JPG · BMP · any size</p>
                  </div>
                </div>
                <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={onFileChange} />

                {/* Preview */}
                {uploadSrc && uploadB64 && (
                  <div className="flex items-center gap-4 bg-base rounded-lg p-3">
                    {/* Original */}
                    <div className="space-y-1 text-center">
                      <p className="text-xs text-slate-500">Original</p>
                      <img src={uploadSrc} alt="uploaded"
                        className="w-20 h-20 object-contain rounded border border-border bg-black" />
                    </div>
                    <div className="text-slate-600 text-lg">→</div>
                    {/* Processed 28×28 */}
                    <div className="space-y-1 text-center">
                      <p className="text-xs text-slate-500">Processed (28×28)</p>
                      <img
                        src={`data:image/png;base64,${uploadB64}`}
                        alt="28x28 preview"
                        className="w-20 h-20 rounded border border-border"
                        style={{ imageRendering: 'pixelated' }}
                      />
                    </div>
                    <div className="flex-1 text-xs text-slate-500 leading-relaxed">
                      Resized to 28×28 grayscale to match MNIST distribution
                    </div>
                  </div>
                )}

                <div className="flex gap-3">
                  <button
                    onClick={() => { setUploadSrc(null); setUploadB64(null); setResult(null); setSweepData([]) }}
                    disabled={!uploadB64}
                    className="btn-secondary flex items-center gap-2 flex-1 disabled:opacity-40"
                  >
                    <Eraser size={14} /> Clear
                  </button>
                  <button onClick={handlePredict} disabled={loading || !canPredict}
                    className="btn-primary flex items-center gap-2 flex-1 disabled:opacity-40">
                    <Zap size={14} /> {loading ? 'Predicting…' : 'Predict →'}
                  </button>
                </div>
              </>
            )}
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
        </div>

        {/* ── Right panel: predictions ── */}
        <div className="space-y-4">
          {!result ? (
            <div className="card h-full flex flex-col items-center justify-center text-center gap-3">
              <div className="text-4xl">🔮</div>
              <p className="text-slate-300 font-medium">
                {mode === 'draw' ? 'Draw a digit and hit Predict' : 'Upload an image and hit Predict'}
              </p>
              <p className="text-slate-500 text-sm">All 3 models will classify simultaneously</p>
            </div>
          ) : (
            <>
              {allAgree && (
                <div className="bg-green-500/10 border border-green-500/20 rounded-lg px-4 py-2 text-sm text-green-400 flex items-center gap-2">
                  ✓ All models agree: "{predictions[0]?.prediction}"
                  <span className="ml-auto text-xs text-slate-400">{result.inference_ms}ms</span>
                </div>
              )}

              <div className="grid grid-cols-4 gap-3">
                {([
                  { key: 'fedavg',       label: 'FedAvg',        color: '#3b82f6' },
                  { key: 'fedprox',      label: 'FedProx',       color: '#f97316' },
                  { key: 'qefa',         label: 'FedAvg+QEFA',   color: '#22c55e' },
                  { key: 'fedprox_qefa', label: 'FedProx+QEFA',  color: '#a855f7' },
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
                        <div className="text-4xl font-bold font-mono" style={{ color }}>
                          {pred.prediction}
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

      {/* ── Noise sweep ── */}
      <div className="card space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-300">Confidence vs Noise Level</h2>
            <p className="text-xs text-slate-500 mt-0.5">How each model degrades as input noise increases</p>
          </div>
          <button onClick={handleSweep} disabled={sweeping || !canPredict}
            className="btn-secondary flex items-center gap-2 text-xs disabled:opacity-40">
            <RotateCcw size={12} /> {sweeping ? 'Running…' : 'Run Sweep'}
          </button>
        </div>

        {sweepData.length > 0 ? (
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={sweepData.map(p => ({
              noise:          `${Math.round(p.noise_level * 100)}%`,
              FedAvg:         p.fedavg_conf        != null ? +(p.fedavg_conf        * 100).toFixed(1) : undefined,
              FedProx:        p.fedprox_conf       != null ? +(p.fedprox_conf       * 100).toFixed(1) : undefined,
              'FedAvg+QEFA':  p.qefa_conf          != null ? +(p.qefa_conf          * 100).toFixed(1) : undefined,
              'FedProx+QEFA': p.fedprox_qefa_conf  != null ? +(p.fedprox_qefa_conf  * 100).toFixed(1) : undefined,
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
            {canPredict
              ? 'Click "Run Sweep" to see robustness curves'
              : mode === 'upload' ? 'Upload an image first' : 'Draw a digit first'}
          </div>
        )}
      </div>
    </div>
  )
}
