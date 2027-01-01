"""
Pydantic schemas for all API request/response models
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
from enum import Enum


# ─── Enums

class Strategy(str, Enum):
    fedavg       = "fedavg"
    fedprox      = "fedprox"
    qefa         = "qefa"
    fedprox_qefa = "fedprox_qefa"

class Mode(str, Enum):
    iid     = "iid"
    non_iid = "non_iid"

class DatasetName(str, Enum):
    mnist   = "mnist"
    cifar10 = "cifar10"

class RunStatus(str, Enum):
    pending   = "pending"
    running   = "running"
    completed = "completed"
    failed    = "failed"
    cancelled = "cancelled"


# ─── Training 

class TrainRequest(BaseModel):
    mode:       Mode        = Mode.non_iid
    dataset:    DatasetName = DatasetName.mnist
    num_seeds:  int         = Field(default=10, ge=1, le=20)
    start_seed: int         = Field(default=1, ge=1)
    strategies: List[Strategy] = [Strategy.fedavg, Strategy.fedprox, Strategy.qefa, Strategy.fedprox_qefa]

class QualityScores(BaseModel):
    total:       float
    stability:   float
    convergence: float
    reliability: float
    performance: float

class RoundMetrics(BaseModel):
    round:           int
    test_accuracy:   float
    test_loss:       float
    train_accuracy:  float
    train_loss:      float
    client_weights:  List[float]
    # QEFA only — omitted for FedAvg / FedProx
    quality_weights: Optional[List[float]]       = None
    final_weights:   Optional[List[float]]       = None
    quality_scores:  Optional[Dict[str, Any]]    = None

class RunResult(BaseModel):
    run_id:          str
    job_id:          str
    strategy:        Strategy
    mode:            Mode
    seed:            int
    status:          RunStatus
    current_round:   int
    total_rounds:    int
    rounds:          List[RoundMetrics] = []
    final_accuracy:  Optional[float]   = None
    final_loss:      Optional[float]   = None
    error:           Optional[str]     = None

class SeedSummary(BaseModel):
    seed:                   int
    fedavg_accuracy:        Optional[float] = None
    fedprox_accuracy:       Optional[float] = None
    qefa_accuracy:          Optional[float] = None
    fedprox_qefa_accuracy:  Optional[float] = None
    fedprox_gain:           Optional[float] = None
    qefa_gain:              Optional[float] = None
    fedprox_qefa_gain:      Optional[float] = None
    fedavg_rounds:          Optional[List[float]] = None
    fedprox_rounds:         Optional[List[float]] = None
    qefa_rounds:            Optional[List[float]] = None
    fedprox_qefa_rounds:    Optional[List[float]] = None

class JobStatus(BaseModel):
    job_id:       str
    mode:         Mode
    dataset:      DatasetName = DatasetName.mnist
    status:       RunStatus
    seeds:        List[int]
    strategies:   List[Strategy]
    current_seed: Optional[int]  = None
    runs:         List[RunResult] = []
    progress:     float = 0.0    # 0–100

class TrainResponse(BaseModel):
    job_id: str
    message: str


# ─── Results 

class StrategyStats(BaseModel):
    mean:    float
    std:     float
    min:     float
    max:     float
    median:  float
    win_rate: Optional[float] = None   # vs FedAvg, None for FedAvg itself

class ComparisonResponse(BaseModel):
    mode:             Mode
    num_seeds:        int
    fedavg:           StrategyStats
    fedprox:          StrategyStats
    qefa:             StrategyStats
    fedprox_qefa:     StrategyStats
    seed_summaries:   List[SeedSummary]


# ─── Prediction 

class PredictRequest(BaseModel):
    image_b64:   str         = Field(..., description="Base64-encoded image")
    noise_level: float       = Field(default=0.0, ge=0.0, le=1.0)
    dataset:     DatasetName = DatasetName.mnist

class ModelPrediction(BaseModel):
    prediction:    int
    label:         str = ""     # digit string for MNIST, class name for CIFAR-10
    confidence:    float
    probabilities: List[float]

class PredictResponse(BaseModel):
    fedavg:          Optional[ModelPrediction] = None
    fedprox:         Optional[ModelPrediction] = None
    qefa:            Optional[ModelPrediction] = None
    fedprox_qefa:    Optional[ModelPrediction] = None
    noisy_image_b64: Optional[str]             = None
    inference_ms:    float = 0.0
    models_loaded:   List[str] = []

class NoiseSweepRequest(BaseModel):
    image_b64:    str
    dataset:      DatasetName = DatasetName.mnist
    noise_levels: List[float] = Field(
        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    )

class NoiseSweepPoint(BaseModel):
    noise_level:       float
    fedavg_conf:       Optional[float] = None
    fedprox_conf:      Optional[float] = None
    qefa_conf:         Optional[float] = None
    fedprox_qefa_conf: Optional[float] = None

class NoiseSweepResponse(BaseModel):
    points: List[NoiseSweepPoint]


# ─── Explainability ───────────────────────────────────────────────────────────

class ClientRoundExplanation(BaseModel):
    client_id:     int
    direction:     str          # "upweighted" | "downweighted" | "unchanged"
    quality_score: float
    quality_label: str          # "high" | "moderate" | "low"
    final_weight:  float
    size_weight:   float
    weight_delta:  float
    components:    Dict[str, float]
    reason:        str

class RoundExplanation(BaseModel):
    round:   int
    clients: List[ClientRoundExplanation]

class ClientSummary(BaseModel):
    client_id:       int
    avg_weight:      float
    avg_size_weight: float
    avg_quality:     float
    quality_label:   str
    trend:           str   # "consistently upweighted" | "consistently downweighted" | "neutral"
    trend_reason:    str

class RunExplanation(BaseModel):
    run_id:           str
    strategy:         str
    seed:             Optional[int]
    num_rounds:       int
    per_round:        List[RoundExplanation]
    client_summaries: List[ClientSummary]
    narrative:        str

class ExplainResponse(BaseModel):
    job_id:  str
    runs:    List[RunExplanation]


# ─── WebSocket messages ───────────────────────────────────────────────────────

class WsMessageType(str, Enum):
    round_complete = "round_complete"
    seed_complete  = "seed_complete"
    job_complete   = "job_complete"
    job_failed     = "job_failed"
    status         = "status"
