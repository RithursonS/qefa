"""
Training router

POST   /api/train              — start a new comparison job
GET    /api/train              — list all jobs (running + completed)
GET    /api/train/{job_id}     — job status + progress
DELETE /api/train/{job_id}     — cancel a running job
WS     /api/train/{job_id}/ws  — WebSocket: streams round events in real time
"""

import asyncio
import json

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from api.schemas import TrainRequest, TrainResponse, Mode, Strategy

router = APIRouter(prefix="/api/train", tags=["training"])


def _get_cache(request: Request):
    return request.app.state.cache

def _get_trainer(request: Request):
    return request.app.state.trainer


# ── REST endpoints 
@router.post("", response_model=TrainResponse, status_code=202)
async def start_training(req: TrainRequest, request: Request):
    """
    Start a 3-way comparison job (FedAvg vs FedProx vs QEFA).

    Returns immediately with a job_id.
    Training runs in the background — poll GET /api/train/{job_id}
    or connect via WebSocket /api/train/{job_id}/ws for live updates.
    """
    cache   = _get_cache(request)
    trainer = _get_trainer(request)

    seeds      = list(range(req.start_seed, req.start_seed + req.num_seeds))
    strategies = [s.value for s in req.strategies]

    dataset = req.dataset.value

    job_id = cache.create_job(
        mode       = req.mode.value,
        seeds      = seeds,
        strategies = strategies,
        dataset    = dataset,
    )

    trainer.start_job(
        job_id     = job_id,
        mode       = req.mode.value,
        seeds      = seeds,
        strategies = strategies,
        dataset    = dataset,
    )

    return TrainResponse(
        job_id  = job_id,
        message = (
            f"Job {job_id} started — "
            f"{req.num_seeds} seeds × {len(strategies)} strategies "
            f"({dataset}/{req.mode.value}). "
            f"Connect to /api/train/{job_id}/ws for live updates."
        ),
    )


@router.get("")
async def list_jobs(request: Request):
    """List all jobs (running, completed, failed)."""
    cache = _get_cache(request)
    jobs  = cache.get_all_jobs()
    # Return lightweight summary (omit round-level data)
    summary = []
    for job in jobs:
        summary.append({
            "job_id":       job["job_id"],
            "mode":         job["mode"],
            "status":       job["status"],
            "seeds":        job["seeds"],
            "strategies":   job["strategies"],
            "current_seed": job.get("current_seed"),
            "created_at":   job.get("created_at"),
            "completed_at": job.get("completed_at"),
            "num_runs":     len(job.get("runs", [])),
        })
    return {"jobs": summary, "total": len(summary)}


@router.get("/{job_id}")
async def get_job_status(job_id: str, request: Request):
    """
    Return full job state including per-run status and round counts.
    Omits raw round arrays to keep response small — use WebSocket for live data.
    """
    cache = _get_cache(request)
    job   = cache.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    # Compute progress %
    total_rounds = sum(
        r["total_rounds"] for r in job.get("runs", [])
    )
    done_rounds = sum(
        r["current_round"] for r in job.get("runs", [])
    )
    progress = round(100.0 * done_rounds / total_rounds, 1) if total_rounds else 0.0

    # Slim down run info
    slim_runs = []
    for r in job.get("runs", []):
        slim_runs.append({
            "run_id":         r["run_id"],
            "strategy":       r["strategy"],
            "seed":           r["seed"],
            "status":         r["status"],
            "current_round":  r["current_round"],
            "total_rounds":   r["total_rounds"],
            "final_accuracy": r.get("final_accuracy"),
            # Include last 5 round accuracies for sparkline
            "recent_accuracies": [
                rd["test_accuracy"] for rd in r.get("rounds", [])[-5:]
            ],
        })

    return {
        **{k: v for k, v in job.items() if k != "runs"},
        "runs":     slim_runs,
        "progress": progress,
    }


@router.delete("/{job_id}")
async def cancel_job(job_id: str, request: Request):
    """Cancel a running job. In-progress round will finish before stopping."""
    cache   = _get_cache(request)
    trainer = _get_trainer(request)
    job     = cache.get_job(job_id)

    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if job["status"] not in ("running", "pending"):
        raise HTTPException(status_code=400,
                            detail=f"Job is already {job['status']}.")

    trainer.cancel_job(job_id)
    return {"message": f"Cancellation requested for job {job_id}."}


# ── WebSocket 

@router.websocket("/{job_id}/ws")
async def training_stream(job_id: str, websocket: WebSocket):
    """
    Real-time telemetry stream for a training job.

    Message types pushed to the client:
      { "type": "round_complete",  "strategy": "qefa", "seed": 2,
        "round": 5, "test_accuracy": 88.3, ... }

      { "type": "seed_complete",   "seed": 2,
        "fedavg_accuracy": 81.5, "qefa_accuracy": 89.1, ... }

      { "type": "job_complete",    "job_id": "abc123" }
      { "type": "job_failed",      "error": "..." }
      { "type": "status",          "status": "running" }

    The client can reconnect at any time — it will receive all events
    from the beginning of the job (event log is never trimmed).
    """
    cache = websocket.app.state.cache

    job = cache.get_job(job_id)
    await websocket.accept()
    if not job:
        await websocket.send_text(json.dumps({"type": "error", "message": f"Job '{job_id}' not found"}))
        await websocket.close(code=4004)
        return

    # Send current state immediately on connect
    await websocket.send_text(json.dumps({
        "type":   "status",
        "status": job["status"],
        "job_id": job_id,
    }))

    last_index = 0
    terminal_types = {"job_complete", "job_failed"}

    try:
        while True:
            new_events = cache.get_events_since(job_id, last_index)

            for event in new_events:
                await websocket.send_text(json.dumps(event, default=str))
                last_index += 1

                if event.get("type") in terminal_types:
                    await websocket.close()
                    return

            # Poll every second — training rounds take minutes, so this is plenty
            await asyncio.sleep(1.0)

            # If job finished between polls and we missed the terminal event,
            # check status directly
            current_job = cache.get_job(job_id)
            if current_job and current_job["status"] in ("completed", "failed", "cancelled"):
                # Flush remaining events then close
                remaining = cache.get_events_since(job_id, last_index)
                for event in remaining:
                    await websocket.send_text(json.dumps(event, default=str))
                await websocket.close()
                return

    except WebSocketDisconnect:
        pass  # client disconnected — no cleanup needed
    except Exception as e:
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))
            await websocket.close()
        except Exception:
            pass
