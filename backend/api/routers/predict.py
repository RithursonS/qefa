"""
Prediction router

POST /api/predict        — single image, optional noise level
POST /api/predict/sweep  — same image at multiple noise levels
GET  /api/predict/models — which models are currently loaded
"""

from fastapi import APIRouter, HTTPException, Request

from api.schemas import (
    PredictRequest, PredictResponse, ModelPrediction,
    NoiseSweepRequest, NoiseSweepResponse, NoiseSweepPoint,
)

router = APIRouter(prefix="/api/predict", tags=["predict"])


def _get_predictor(request: Request):
    return request.app.state.predictor


@router.post("", response_model=PredictResponse)
async def predict(req: PredictRequest, request: Request):
    """
    Run all loaded models on the submitted image.

    - image_b64: base64-encoded 28×28 grayscale PNG/JPEG
    - noise_level: 0.0 (clean) → 1.0 (heavy noise)

    Returns per-model predictions with full 10-class probability distributions.
    """
    predictor = _get_predictor(request)

    if not predictor.loaded_strategies:
        raise HTTPException(
            status_code=503,
            detail="No models loaded yet. Train first or wait for models to be registered.",
        )

    dataset = req.dataset.value
    try:
        raw = predictor.predict(req.image_b64, req.noise_level, dataset)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Prediction failed: {e}")

    response = PredictResponse(
        models_loaded    = raw["models_loaded"],
        noisy_image_b64  = raw.get("noisy_image_b64"),
        inference_ms     = raw.get("inference_ms", 0.0),
    )

    for strategy in ["fedavg", "fedprox", "qefa", "fedprox_qefa"]:
        if strategy in raw:
            mp = ModelPrediction(**raw[strategy])
            setattr(response, strategy, mp)

    return response


@router.post("/sweep", response_model=NoiseSweepResponse)
async def noise_sweep(req: NoiseSweepRequest, request: Request):
    """
    Run inference at multiple noise levels to build degradation curves.

    Returns confidence of the top prediction at each noise level
    for every loaded model — used to plot "confidence vs noise" chart.
    """
    predictor = _get_predictor(request)

    if not predictor.loaded_strategies:
        raise HTTPException(status_code=503, detail="No models loaded.")

    if len(req.noise_levels) > 20:
        raise HTTPException(status_code=422, detail="Max 20 noise levels per sweep.")

    try:
        raw_points = predictor.noise_sweep(req.image_b64, req.noise_levels, req.dataset.value)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Sweep failed: {e}")

    points = [NoiseSweepPoint(**p) for p in raw_points]
    return NoiseSweepResponse(points=points)


@router.get("/models")
async def list_loaded_models(request: Request):
    """Return which model strategies are currently loaded per dataset."""
    predictor = _get_predictor(request)
    return {
        "mnist":   predictor.loaded_strategies_for("mnist"),
        "cifar10": predictor.loaded_strategies_for("cifar10"),
        "loaded":  predictor.loaded_strategies,   # backwards compat
        "ready":   len(predictor.loaded_strategies) > 0,
    }
