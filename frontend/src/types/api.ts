// Mirrors backend Pydantic schemas exactly

export type Strategy = 'fedavg' | 'fedprox' | 'qefa' | 'fedprox_qefa'
export type Mode = 'iid' | 'non_iid'
export type DatasetName = 'mnist' | 'cifar10'
export type RunStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'

export interface RoundMetrics {
  round: number
  test_accuracy: number
  test_loss: number
  train_accuracy: number
  train_loss: number
  client_weights: number[]
  quality_weights?: number[]
  final_weights?: number[]
  quality_scores?: Record<string, QualityScores>
}

export interface QualityScores {
  total: number
  stability: number
  convergence: number
  reliability: number
  performance: number
}

export interface RunResult {
  run_id: string
  job_id: string
  strategy: Strategy
  mode: Mode
  seed: number
  status: RunStatus
  current_round: number
  total_rounds: number
  rounds: RoundMetrics[]
  final_accuracy?: number
  final_loss?: number
  error?: string
}

export interface JobStatus {
  job_id: string
  mode: Mode
  status: RunStatus
  seeds: number[]
  strategies: Strategy[]
  current_seed?: number
  runs: RunResult[]
  progress: number
  created_at?: string
  completed_at?: string
}

export interface SeedSummary {
  seed: number
  fedavg_accuracy?: number
  fedprox_accuracy?: number
  qefa_accuracy?: number
  fedprox_qefa_accuracy?: number
  fedprox_gain?: number
  qefa_gain?: number
  fedprox_qefa_gain?: number
  fedavg_rounds?: number[]
  fedprox_rounds?: number[]
  qefa_rounds?: number[]
  fedprox_qefa_rounds?: number[]
}

export interface StrategyStats {
  mean: number
  std: number
  min: number
  max: number
  median: number
  win_rate?: number
}

export interface ComparisonData {
  mode: Mode
  num_seeds: number
  fedavg: StrategyStats
  fedprox: StrategyStats
  qefa: StrategyStats
  fedprox_qefa: StrategyStats
  seed_summaries: SeedSummary[]
}

export interface ModelPrediction {
  prediction: number
  label: string
  confidence: number
  probabilities: number[]
}

export interface PredictResponse {
  fedavg?: ModelPrediction
  fedprox?: ModelPrediction
  qefa?: ModelPrediction
  fedprox_qefa?: ModelPrediction
  noisy_image_b64?: string
  inference_ms: number
  models_loaded: string[]
}

export interface NoiseSweepPoint {
  noise_level: number
  fedavg_conf?: number
  fedprox_conf?: number
  qefa_conf?: number
  fedprox_qefa_conf?: number
}

export interface NoiseSweepResponse {
  points: NoiseSweepPoint[]
}

// Explainability
export interface ClientRoundExplanation {
  client_id: number
  direction: 'upweighted' | 'downweighted' | 'unchanged'
  quality_score: number
  quality_label: 'high' | 'moderate' | 'low'
  final_weight: number
  size_weight: number
  weight_delta: number
  components: Record<string, number>
  reason: string
}

export interface RoundExplanation {
  round: number
  clients: ClientRoundExplanation[]
}

export interface ClientSummary {
  client_id: number
  avg_weight: number
  avg_size_weight: number
  avg_quality: number
  quality_label: 'high' | 'moderate' | 'low'
  trend: 'consistently upweighted' | 'consistently downweighted' | 'neutral'
  trend_reason: string
}

export interface RunExplanation {
  run_id: string
  strategy: string
  seed?: number
  num_rounds: number
  per_round: RoundExplanation[]
  client_summaries: ClientSummary[]
  narrative: string
}

export interface ExplainResponse {
  job_id: string
  runs: RunExplanation[]
}

// WebSocket event types
export interface WsRoundEvent extends RoundMetrics {
  type: 'round_complete'
  run_id: string
  strategy: Strategy
  seed: number
}

export interface WsSeedEvent {
  type: 'seed_complete'
  seed: number
  fedavg_accuracy?: number
  fedprox_accuracy?: number
  qefa_accuracy?: number
  fedprox_qefa_accuracy?: number
  fedprox_gain?: number
  qefa_gain?: number
  fedprox_qefa_gain?: number
}

export interface WsJobEvent {
  type: 'job_complete' | 'job_failed' | 'status'
  job_id?: string
  status?: string
  error?: string
}

export type WsEvent = WsRoundEvent | WsSeedEvent | WsJobEvent
