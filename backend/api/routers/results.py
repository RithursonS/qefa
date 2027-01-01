"""
Results router

GET /api/results               — all completed jobs
GET /api/results/{job_id}      — single job details + per-run data
GET /api/results/compare/{mode} — statistical comparison (FedAvg vs FedProx vs QEFA)
"""

import numpy as np
from fastapi import APIRouter, HTTPException, Request

from api.schemas import (
    ComparisonResponse, StrategyStats, SeedSummary, Mode, DatasetName,
    ExplainResponse, RunExplanation,
)
from api.core.explainer import explain_run

router = APIRouter(prefix="/api/results", tags=["results"])


def _get_cache(request: Request):
    return request.app.state.cache


@router.get("")
async def list_results(request: Request):
    """Return all completed training jobs with summary metrics."""
    cache = _get_cache(request)
    jobs  = cache.get_completed_jobs()
    return {"jobs": jobs, "total": len(jobs)}


@router.get("/compare/{mode}", response_model=ComparisonResponse)
async def compare(mode: Mode, request: Request, dataset: DatasetName = DatasetName.mnist):
    """
    Build the 3-way statistical comparison for all completed seeds
    in the requested mode (iid / non_iid).

    Used by the Comparison screen to render:
      - Learning curves (mean ± std)
      - Per-seed accuracy bars
      - Box plots
      - Gain-over-FedAvg chart
    """
    cache = _get_cache(request)
    jobs  = cache.get_completed_jobs()

    # Filter by mode and dataset
    mode_jobs = [j for j in jobs if j.get("mode") == mode.value
                 and j.get("dataset", "mnist") == dataset.value]
    if not mode_jobs:
        raise HTTPException(
            status_code=404,
            detail=f"No completed jobs found for mode '{mode.value}'. Run training first.",
        )

    # Collect per-seed accuracy and round curves per strategy
    all_strategies  = ["fedavg", "fedprox", "qefa", "fedprox_qefa"]
    strategy_accs   = {s: [] for s in all_strategies}
    strategy_rounds = {s: [] for s in all_strategies}
    seed_map: dict  = {}   # seed → { strategy: { accuracy, rounds } }

    for job in mode_jobs:
        for run in job.get("runs", []):
            if run["status"] != "completed":
                continue
            strat = run["strategy"]
            seed  = run["seed"]
            acc   = run["final_accuracy"]
            rounds= [r["test_accuracy"] for r in run.get("rounds", [])]

            if strat in strategy_accs:
                strategy_accs[strat].append(acc)
                strategy_rounds[strat].append(rounds)

            if seed not in seed_map:
                seed_map[seed] = {}
            seed_map[seed][strat] = {"accuracy": acc, "rounds": rounds}

    # Need at least FedAvg to build a comparison
    if not strategy_accs["fedavg"]:
        raise HTTPException(
            status_code=404,
            detail="No completed FedAvg runs found for this mode.",
        )

    def _stats(accs: list, gains: list = None) -> StrategyStats:
        a = np.array(accs)
        win_rate = (
            round(float(np.mean(np.array(gains) > 0)), 4) if gains else None
        )
        return StrategyStats(
            mean     = round(float(np.mean(a)), 4),
            std      = round(float(np.std(a)),  4),
            min      = round(float(np.min(a)),  4),
            max      = round(float(np.max(a)),  4),
            median   = round(float(np.median(a)), 4),
            win_rate = win_rate,
        )

    fedavg_accs       = strategy_accs["fedavg"]
    fedprox_accs      = strategy_accs["fedprox"]
    qefa_accs         = strategy_accs["qefa"]
    fedprox_qefa_accs = strategy_accs["fedprox_qefa"]

    def _gains(accs):
        return [a - fa for a, fa in zip(accs, fedavg_accs)] if accs else []

    # Build per-seed summaries
    summaries = []
    for seed in sorted(seed_map.keys()):
        data = seed_map[seed]
        fa   = data.get("fedavg",       {})
        fp   = data.get("fedprox",      {})
        q    = data.get("qefa",         {})
        fpq  = data.get("fedprox_qefa", {})
        summaries.append(SeedSummary(
            seed                  = seed,
            fedavg_accuracy       = fa.get("accuracy"),
            fedprox_accuracy      = fp.get("accuracy"),
            qefa_accuracy         = q.get("accuracy"),
            fedprox_qefa_accuracy = fpq.get("accuracy"),
            fedprox_gain          = round(fp["accuracy"]  - fa["accuracy"], 4)
                                    if fp.get("accuracy")  and fa.get("accuracy") else None,
            qefa_gain             = round(q["accuracy"]   - fa["accuracy"], 4)
                                    if q.get("accuracy")   and fa.get("accuracy") else None,
            fedprox_qefa_gain     = round(fpq["accuracy"] - fa["accuracy"], 4)
                                    if fpq.get("accuracy") and fa.get("accuracy") else None,
            fedavg_rounds         = fa.get("rounds"),
            fedprox_rounds        = fp.get("rounds"),
            qefa_rounds           = q.get("rounds"),
            fedprox_qefa_rounds   = fpq.get("rounds"),
        ))

    return ComparisonResponse(
        mode             = mode,
        num_seeds        = len(summaries),
        fedavg           = _stats(fedavg_accs),
        fedprox          = _stats(fedprox_accs,      _gains(fedprox_accs))      if fedprox_accs      else _stats([0]),
        qefa             = _stats(qefa_accs,         _gains(qefa_accs))         if qefa_accs         else _stats([0]),
        fedprox_qefa     = _stats(fedprox_qefa_accs, _gains(fedprox_qefa_accs)) if fedprox_qefa_accs else _stats([0]),
        seed_summaries   = summaries,
    )


@router.get("/explain/{job_id}", response_model=ExplainResponse)
async def explain_job(job_id: str, request: Request):
    """
    Return aggregation decision explanations for all QEFA runs in a job.

    Each run explanation includes:
      - per_round: per-client weight, quality score, components, and natural language reason
      - client_summaries: avg weight vs baseline, trend, quality label
      - narrative: one-paragraph human-readable summary
    """
    cache = _get_cache(request)
    job   = cache.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    qefa_runs = [r for r in job.get("runs", []) if r.get("strategy") in ("qefa", "fedprox_qefa")]
    if not qefa_runs:
        raise HTTPException(
            status_code=404,
            detail=f"No QEFA or FedProx+QEFA runs found in job '{job_id}'.",
        )

    run_explanations = []
    for run in qefa_runs:
        exp = explain_run(run)
        if exp:
            run_explanations.append(RunExplanation(**exp))

    return ExplainResponse(job_id=job_id, runs=run_explanations)


@router.get("/{job_id}")
async def get_job(job_id: str, request: Request):
    """Return full details of a single job including all round-level telemetry."""
    cache = _get_cache(request)
    job   = cache.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job
