"""
Admin router — maintenance endpoints.

DELETE /api/admin/clear  — wipe all cached jobs + saved models
"""

import shutil
from pathlib import Path

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.delete("/clear")
async def clear_all(request: Request):
    """
    Wipe everything:
    - All job/run JSON files from logs/api_runs/
    - All saved model .pt files from models/
    - In-memory job and run cache

    After calling this, the server is in a clean state as if freshly started.
    """
    # Clear telemetry cache (memory + disk)
    request.app.state.cache.clear_all()

    # Clear saved models from disk
    models_dir = Path("./models")
    deleted_models = []
    if models_dir.exists():
        for pt in models_dir.glob("*.pt"):
            deleted_models.append(pt.name)
            pt.unlink()

    # Clear in-memory predictor models
    request.app.state.predictor._models.clear()

    return {
        "status":         "cleared",
        "jobs_removed":   "all",
        "models_removed": deleted_models,
    }
