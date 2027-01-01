"""
QEFA API — FastAPI application entry point

Startup sequence:
  1. Create TelemetryCache (reloads persisted runs from disk)
  2. Create ModelPredictor (loads saved .pt models if they exist)
  3. Create TrainingManager
  4. Attach all three to app.state for dependency injection
  5. Register routers

Run with:
    cd c:/QEFA_Project
    uvicorn api.main:app --reload --port 8000
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

#  Ensure src/ is importable 
_SRC = str(Path(__file__).parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from api.core.cache     import TelemetryCache
from api.core.predictor import ModelPredictor
from api.core.trainer   import TrainingManager
from api.routers        import training, results, predict, admin


# Lifespan (startup / shutdown)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # STARTUP 
    print("\n" + "="*60)
    print("  QEFA API  —  starting up")
    print("="*60)

    # Telemetry cache — reloads any runs persisted from previous sessions
    app.state.cache = TelemetryCache(logs_dir="./logs/api_runs")
    print(f"  Cache: {len(app.state.cache.get_all_jobs())} previous job(s) reloaded")

    # Model predictor — loads saved models from disk, new ones registered after training
    app.state.predictor = ModelPredictor()
    loaded = app.state.predictor.load_models()
    if loaded:
        print(f"  Predictor: loaded {len(loaded)} model(s) → {loaded}")
    else:
        print("  Predictor: no saved models found (train first)")

    # Training manager — wires cache + predictor
    app.state.trainer = TrainingManager(
        cache     = app.state.cache,
        predictor = app.state.predictor,
    )
    print("  Trainer: ready")
    print("="*60 + "\n")

    yield

   
    print("\nQEFA API shutting down.")




app = FastAPI(
    title       = "QEFA Federated Learning API",
    description = (
        "Backend for the QEFA research project. "
        "Provides training orchestration, live telemetry, "
        "comparison results, and model inference with noise sweep."
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
)

# CORS — allow the React frontend (dev + prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["http://localhost:3000", "http://localhost:5173", "*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ── Routers 
app.include_router(training.router)
app.include_router(results.router)
app.include_router(predict.router)
app.include_router(admin.router)


# ── Health check 
@app.get("/health", tags=["system"])
async def health():
    return {
        "status":          "ok",
        "models_loaded":   app.state.predictor.loaded_strategies,
        "jobs_in_cache":   len(app.state.cache.get_all_jobs()),
    }


@app.get("/", tags=["system"])
async def root():
    return {
        "message": "QEFA API is running.",
        "docs":    "/docs",
        "health":  "/health",
    }
