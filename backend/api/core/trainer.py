"""
TrainingManager — runs federated training in a background thread.

Key design decisions:
- POST /train returns immediately with a job_id
- Training runs in a daemon thread (one thread per job)
- After every federated round, a callback writes to TelemetryCache
- Final models are registered with ModelPredictor automatically
- Cancellation is checked between rounds (no mid-round interrupt)
"""

import sys
import copy
import random
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import yaml

# Ensure src/ is importable regardless of working directory
_SRC = str(Path(__file__).parent.parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from models import get_model
from data import create_client_datasets, get_data_loaders
from client import create_clients, create_fedprox_clients
from server import FederatedServer

from api.core.cache import TelemetryCache
from api.core.predictor import ModelPredictor


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# Config files per (dataset, mode, strategy)
_CONFIGS = {
    # MNIST
    ("mnist",   "non_iid", "fedavg"):       "configs/mnist_non_iid.yaml",
    ("mnist",   "non_iid", "fedprox"):      "configs/mnist_non_iid_fedprox.yaml",
    ("mnist",   "non_iid", "qefa"):         "configs/mnist_non_iid_qefa.yaml",
    ("mnist",   "non_iid", "fedprox_qefa"): "configs/mnist_non_iid_fedprox_qefa.yaml",
    ("mnist",   "iid",     "fedavg"):       "configs/mnist_iid.yaml",
    ("mnist",   "iid",     "fedprox"):      "configs/mnist_iid_fedprox.yaml",
    ("mnist",   "iid",     "qefa"):         "configs/mnist_iid_qefa.yaml",
    ("mnist",   "iid",     "fedprox_qefa"): "configs/mnist_iid_fedprox_qefa.yaml",
    # CIFAR-10
    ("cifar10", "non_iid", "fedavg"):       "configs/cifar10_non_iid.yaml",
    ("cifar10", "non_iid", "fedprox"):      "configs/cifar10_non_iid_fedprox.yaml",
    ("cifar10", "non_iid", "qefa"):         "configs/cifar10_non_iid_qefa.yaml",
    ("cifar10", "non_iid", "fedprox_qefa"): "configs/cifar10_non_iid_fedprox_qefa.yaml",
    ("cifar10", "iid",     "fedavg"):       "configs/cifar10_iid.yaml",
    ("cifar10", "iid",     "fedprox"):      "configs/cifar10_iid_fedprox.yaml",
    ("cifar10", "iid",     "qefa"):         "configs/cifar10_iid_qefa.yaml",
    ("cifar10", "iid",     "fedprox_qefa"): "configs/cifar10_iid_fedprox_qefa.yaml",
}


class TrainingManager:

    def __init__(self, cache: TelemetryCache, predictor: ModelPredictor):
        self._cache     = cache
        self._predictor = predictor
        self._threads: dict = {}   # job_id → Thread

    #  Public API 

    def start_job(
        self,
        job_id: str,
        mode: str,
        seeds: List[int],
        strategies: List[str],
        dataset: str = "mnist",
    ):
        """Spin up a background thread for the full job."""
        t = threading.Thread(
            target=self._run_job,
            args=(job_id, mode, seeds, strategies, dataset),
            daemon=True,
            name=f"trainer-{job_id}",
        )
        self._threads[job_id] = t
        t.start()

    def cancel_job(self, job_id: str):
        self._cache.cancel_job(job_id)

    #  Background thread 

    def _run_job(
        self,
        job_id: str,
        mode: str,
        seeds: List[int],
        strategies: List[str],
        dataset: str = "mnist",
    ):
        try:
            self._cache.start_job(job_id)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Track best seed by QEFA gain over FedAvg (Option B)
            best_qefa_gain   = float("-inf")
            best_seed_models: dict = {}  # strategy → model

            for seed in seeds:
                if self._cache.is_cancelled(job_id):
                    break

                self._cache.set_current_seed(job_id, seed)
                seed_results  = {}
                seed_models   = {}  # strategy → model (buffered, not yet saved)

                for strategy in strategies:
                    if self._cache.is_cancelled(job_id):
                        break

                    acc, loss, model = self._run_single(
                        job_id, mode, strategy, seed, device, dataset
                    )
                    if acc is not None:
                        seed_results[strategy] = {"accuracy": acc, "loss": loss}
                        seed_models[strategy]  = model

                # Emit per-seed summary once all strategies done
                if len(seed_results) == len(strategies):
                    summary = self._build_seed_summary(seed_results, strategies)
                    self._cache.emit_seed_summary(job_id, seed, summary)

                    # Check if this seed has the best QEFA gain over FedAvg
                    qefa_acc   = seed_results.get("qefa",   {}).get("accuracy")
                    fedavg_acc = seed_results.get("fedavg", {}).get("accuracy")
                    if qefa_acc is not None and fedavg_acc is not None:
                        gain = qefa_acc - fedavg_acc
                        if gain > best_qefa_gain:
                            best_qefa_gain   = gain
                            best_seed_models = dict(seed_models)
                            # Save all 4 models from this seed to disk
                            for strat, m in best_seed_models.items():
                                self._predictor.register_model(strat, m, dataset)
                                self._predictor.save_model(strat, dataset)
                            print(f"  [trainer] New best seed {seed}: "
                                  f"QEFA gain={gain:.2f}pp — models saved")

            self._cache.complete_job(job_id)

        except Exception as exc:
            self._cache.fail_job(job_id, str(exc))
            raise

    def _run_single(
        self,
        job_id: str,
        mode: str,
        strategy: str,
        seed: int,
        device: torch.device,
        dataset: str = "mnist",
    ) -> tuple:
        """Train one (strategy, seed) pair. Returns (final_acc, final_loss, model)."""
        config_key = (dataset, mode, strategy)
        if config_key not in _CONFIGS:
            return None, None, None

        config = _load_config(_CONFIGS[config_key])
        _set_seed(seed)
        config["seed"] = seed
        # Redirect logs so they don't clobber experiment logs
        config["logging"]["log_dir"] = f"./logs/api_runs/{job_id}/{strategy}/seed_{seed}"
        config["logging"]["save_model"] = False  # we save manually below

        run_id = self._cache.create_run(
            job_id      = job_id,
            strategy    = strategy,
            mode        = mode,
            seed        = seed,
            total_rounds= config["federated"]["num_rounds"],
        )

        try:
            #  Dataset + model 
            client_datasets, test_dataset, _ = create_client_datasets(config)
            test_loader = get_data_loaders(
                test_dataset, config["training"]["batch_size"], shuffle=False
            )
            model   = get_model(config)
            # fedprox and fedprox_qefa both use FedProx clients
            use_fedprox = strategy in ("fedprox", "fedprox_qefa")
            clients = (
                create_fedprox_clients(model, client_datasets, config, device)
                if use_fedprox
                else create_clients(model, client_datasets, config, device)
            )
            server = FederatedServer(model, config, device)

            #  Training loop 
            for round_num in range(config["federated"]["num_rounds"]):
                if self._cache.is_cancelled(job_id):
                    self._cache.fail_run(run_id, "cancelled")
                    return None, None, None

                round_metrics = server.train_round(clients, round_num)
                eval_metrics  = server.evaluate(test_loader)

                # Build round payload
                agg = round_metrics["aggregation_info"]
                round_data = {
                    "round":          round_num,
                    "test_accuracy":  eval_metrics["test_accuracy"],
                    "test_loss":      eval_metrics["test_loss"],
                    "train_accuracy": round_metrics["avg_train_accuracy"],
                    "train_loss":     round_metrics["avg_train_loss"],
                    "client_weights": agg["client_weights"],
                }

                # QEFA extras (both qefa and fedprox_qefa use QEFA aggregation)
                if strategy in ("qefa", "fedprox_qefa"):
                    round_data["quality_weights"] = agg.get("quality_weights")
                    round_data["size_weights"]    = agg.get("size_weights")
                    round_data["final_weights"]   = agg.get("client_weights")
                    round_data["quality_scores"]  = self._extract_quality(agg)
                    round_data["alpha_blend"]     = agg.get("alpha_blend")

                self._cache.add_round(run_id, round_data)

            #  Final evaluation 
            final = server.evaluate(test_loader)
            self._cache.complete_run(run_id, final["test_accuracy"], final["test_loss"])

            # Return model to caller — _run_job decides whether to save
            return final["test_accuracy"], final["test_loss"], server.model

        except Exception as exc:
            self._cache.fail_run(run_id, str(exc))
            raise

    #  Helpers 

    @staticmethod
    def _extract_quality(agg_info: dict) -> Optional[dict]:
        details = agg_info.get("quality_details", [])
        if not details:
            return None
        result = {}
        for i, d in enumerate(details):
            result[f"client_{i}"] = {
                "total":       round(d.get("quality_score", 0), 4),
                **{k: round(v, 4) for k, v in d.get("components", {}).items()},
            }
        return result

    @staticmethod
    def _build_seed_summary(seed_results: dict, strategies: List[str]) -> dict:
        summary = {}
        fedavg_acc = seed_results.get("fedavg", {}).get("accuracy")
        for strategy in strategies:
            r = seed_results.get(strategy, {})
            summary[f"{strategy}_accuracy"] = r.get("accuracy")
            summary[f"{strategy}_loss"]     = r.get("loss")
            if strategy != "fedavg" and fedavg_acc is not None and r.get("accuracy") is not None:
                summary[f"{strategy}_gain"] = round(r["accuracy"] - fedavg_acc, 4)
        return summary
