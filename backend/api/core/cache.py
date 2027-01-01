"""
TelemetryCache — thread-safe in-memory store with JSON persistence.

Two-layer design:
  Layer 1: in-memory dicts (fast read/write during training)
  Layer 2: JSON files flushed after every round (survives server restart)

On startup, existing completed runs are reloaded from logs/.
"""

import json
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime


class TelemetryCache:

    def __init__(self, logs_dir: str = "./logs/api_runs"):
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # job_id → job dict
        self._jobs:   Dict[str, Dict] = {}
        # run_id  → run dict
        self._runs:   Dict[str, Dict] = {}
        # job_id  → list of event dicts (for WebSocket streaming)
        self._events: Dict[str, List[Dict]] = {}

        self._lock = threading.Lock()

        # Reload completed jobs persisted from previous sessions
        self._reload_from_disk()

    # ── Job lifecycle ─────────────────────────────────────────────────────────

    def create_job(self, mode: str, seeds: List[int], strategies: List[str],
                   dataset: str = "mnist") -> str:
        job_id = str(uuid.uuid4())[:8]
        with self._lock:
            self._jobs[job_id] = {
                "job_id":       job_id,
                "mode":         mode,
                "dataset":      dataset,
                "status":       "pending",
                "seeds":        seeds,
                "strategies":   strategies,
                "current_seed": None,
                "run_ids":      [],
                "created_at":   datetime.utcnow().isoformat(),
                "completed_at": None,
            }
            self._events[job_id] = []
        return job_id

    def start_job(self, job_id: str):
        with self._lock:
            self._jobs[job_id]["status"] = "running"
        self._push_event(job_id, {"type": "status", "status": "running"})
        self._flush_job(job_id)  # persist so job survives server restart

    def complete_job(self, job_id: str):
        with self._lock:
            self._jobs[job_id]["status"] = "completed"
            self._jobs[job_id]["completed_at"] = datetime.utcnow().isoformat()
        self._push_event(job_id, {"type": "job_complete", "job_id": job_id})
        self._flush_job(job_id)

    def fail_job(self, job_id: str, error: str):
        with self._lock:
            self._jobs[job_id]["status"] = "failed"
            self._jobs[job_id]["error"] = error
        self._push_event(job_id, {"type": "job_failed", "error": error})
        self._flush_job(job_id)

    def cancel_job(self, job_id: str):
        with self._lock:
            job = self._jobs.get(job_id)
            if job and job["status"] == "running":
                job["status"] = "cancelled"
                job["cancelled"] = True
        self._flush_job(job_id)

    def set_current_seed(self, job_id: str, seed: int):
        with self._lock:
            self._jobs[job_id]["current_seed"] = seed

    # ── Run lifecycle ─────────────────────────────────────────────────────────

    def create_run(self, job_id: str, strategy: str, mode: str, seed: int,
                   total_rounds: int) -> str:
        run_id = f"{job_id}_{strategy}_s{seed}"
        with self._lock:
            self._runs[run_id] = {
                "run_id":        run_id,
                "job_id":        job_id,
                "strategy":      strategy,
                "mode":          mode,
                "seed":          seed,
                "status":        "running",
                "current_round": 0,
                "total_rounds":  total_rounds,
                "rounds":        [],
                "final_accuracy": None,
                "final_loss":    None,
                "error":         None,
            }
            self._jobs[job_id]["run_ids"].append(run_id)
        return run_id

    def add_round(self, run_id: str, round_data: Dict):
        """Called after every federated round. Flushes to disk."""
        with self._lock:
            run = self._runs[run_id]
            run["rounds"].append(round_data)
            run["current_round"] = round_data["round"] + 1
            job_id = run["job_id"]

        # Push WebSocket event
        self._push_event(job_id, {
            "type":     "round_complete",
            "run_id":   run_id,
            "strategy": self._runs[run_id]["strategy"],
            "seed":     self._runs[run_id]["seed"],
            **round_data,
        })

        # Flush telemetry to disk after every round (crash safety)
        self._flush_run(run_id)

    def complete_run(self, run_id: str, final_accuracy: float, final_loss: float):
        with self._lock:
            run = self._runs[run_id]
            run["status"]         = "completed"
            run["final_accuracy"] = final_accuracy
            run["final_loss"]     = final_loss
            job_id = run["job_id"]

        self._push_event(job_id, {
            "type":           "run_complete",
            "run_id":         run_id,
            "strategy":       run["strategy"],
            "seed":           run["seed"],
            "final_accuracy": final_accuracy,
        })
        self._flush_run(run_id)

    def fail_run(self, run_id: str, error: str):
        with self._lock:
            self._runs[run_id]["status"] = "failed"
            self._runs[run_id]["error"]  = error

    # ── Seed summary event ────────────────────────────────────────────────────

    def emit_seed_summary(self, job_id: str, seed: int, summary: Dict):
        self._push_event(job_id, {
            "type": "seed_complete",
            "seed": seed,
            **summary,
        })

    # ── Reads ─────────────────────────────────────────────────────────────────

    def get_job(self, job_id: str) -> Optional[Dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            runs = [self._runs[rid] for rid in job["run_ids"] if rid in self._runs]
            return {**job, "runs": runs}

    def get_all_jobs(self) -> List[Dict]:
        with self._lock:
            result = []
            for job_id, job in self._jobs.items():
                runs = [self._runs[rid] for rid in job["run_ids"] if rid in self._runs]
                result.append({**job, "runs": runs})
            return result

    def get_run(self, run_id: str) -> Optional[Dict]:
        with self._lock:
            return self._runs.get(run_id)

    def get_completed_jobs(self) -> List[Dict]:
        with self._lock:
            result = []
            for job_id, job in self._jobs.items():
                if job["status"] == "completed":
                    runs = [self._runs[rid] for rid in job["run_ids"] if rid in self._runs]
                    result.append({**job, "runs": runs})
            return result

    def clear_all(self):
        """Delete all jobs, runs, events from memory and all JSON files from disk."""
        import shutil
        with self._lock:
            self._jobs.clear()
            self._runs.clear()
            self._events.clear()
        if self.logs_dir.exists():
            shutil.rmtree(self.logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id, {})
            return job.get("cancelled", False)

    # ── WebSocket event polling ───────────────────────────────────────────────

    def get_events_since(self, job_id: str, since_index: int) -> List[Dict]:
        """Returns all events after since_index. Thread-safe."""
        with self._lock:
            events = self._events.get(job_id, [])
            return events[since_index:]

    def event_count(self, job_id: str) -> int:
        with self._lock:
            return len(self._events.get(job_id, []))

    def _push_event(self, job_id: str, event: Dict):
        with self._lock:
            if job_id not in self._events:
                self._events[job_id] = []
            self._events[job_id].append(event)

    # ── Persistence ───────────────────────────────────────────────────────────

    def _flush_run(self, run_id: str):
        with self._lock:
            run = dict(self._runs.get(run_id, {}))
        if not run:
            return
        job_dir = self.logs_dir / run["job_id"]
        job_dir.mkdir(parents=True, exist_ok=True)
        path = job_dir / f"{run_id}.json"
        try:
            with open(path, "w") as f:
                json.dump(run, f, indent=2)
        except Exception:
            pass  # never crash training due to IO

    def _flush_job(self, job_id: str):
        with self._lock:
            job = {k: v for k, v in self._jobs.get(job_id, {}).items()}
        if not job:
            return
        job_dir = self.logs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(job_dir / "job.json", "w") as f:
                json.dump(job, f, indent=2)
        except Exception:
            pass

    def _reload_from_disk(self):
        """On startup, reload all jobs from disk. In-progress jobs are marked
        failed because their training thread died with the previous process."""
        if not self.logs_dir.exists():
            return
        for job_dir in self.logs_dir.iterdir():
            if not job_dir.is_dir():
                continue
            job_file = job_dir / "job.json"
            if not job_file.exists():
                continue
            try:
                with open(job_file) as f:
                    job = json.load(f)
                job_id = job["job_id"]
                # Jobs that were running when the server died — mark as failed
                if job.get("status") in ("running", "pending"):
                    job["status"] = "failed"
                    job["error"]  = "Server restarted while job was running"
                self._jobs[job_id]   = job
                self._events[job_id] = []

                for run_file in job_dir.glob("*.json"):
                    if run_file.name == "job.json":
                        continue
                    with open(run_file) as f:
                        run = json.load(f)
                    self._runs[run["run_id"]] = run
            except Exception:
                continue
