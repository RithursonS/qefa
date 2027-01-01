# QEFA: Quality-Aware Federated Aggregation

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-teal)
![React](https://img.shields.io/badge/React-18-61dafb)
![License](https://img.shields.io/badge/License-MIT-green)

Federated learning code, API and web dashboard for the final year project
**"Dynamic Quality-Aware Federated Learning: A Training Dynamics Approach to Intelligent Model
Aggregation with System-Level Explainability"** (BEng Software Engineering, Informatics Institute of
Technology / University of Westminster).

| Folder | Contents |
|---|---|
| [`backend/`](backend) | Federated training, aggregation, explainer and FastAPI service |
| [`frontend/`](frontend) | React dashboard ([details](frontend/README.md)) |

![Comparison page of the QEFA dashboard showing accuracy, convergence and per-seed results on MNIST non-IID](docs/dashboard.png)

## The idea

FedAvg weights clients by dataset size, so a large client with noisy labels can dominate the global
model. QEFA scores each client every round from its training dynamics and blends that score with
dataset size. It works on top of both FedAvg and FedProx.

| Component   | Formula                              |
|-------------|--------------------------------------|
| Stability   | `1 / (1 + var(epoch_losses))`        |
| Convergence | `(first_loss - last_loss) / first_loss`, clipped to [0, 1] |
| Reliability | `1 / (1 + mean(gradient_norms) / 10)` |
| Performance | local training accuracy              |

```
quality      = 0.25 * (stability + convergence + reliability + performance)
final_weight = 0.5 * normalised_quality + 0.5 * size_share
```

A rule-based explainer (`api/core/explainer.py`) turns each round's weights into a plain-language
account of why a client was up- or down-weighted.

## Results

Final global test accuracy (%), mean ± population standard deviation, computed from the run files in
[`backend/logs/api_runs/`](backend/logs/api_runs). All runs: 2 clients, 20 rounds, 5 local epochs.

| Setting                      | Seeds | FedAvg       | FedProx      | FedAvg + QEFA    | FedProx + QEFA   |
|------------------------------|-------|--------------|--------------|------------------|------------------|
| MNIST, non-IID               | 10    | 87.58 ± 2.66 | 85.74 ± 4.95 | 90.27 ± 1.01     | **95.00 ± 0.97** |
| MNIST, IID                   | 10    | 92.58 ± 0.46 | 95.51 ± 0.57 | 94.05 ± 0.34     | **97.28 ± 0.13** |
| CIFAR-10, non-IID            | 4     | 48.00 ± 3.18 | 35.54 ± 3.62 | **60.32 ± 3.90** | 47.29 ± 6.14     |
| CIFAR-10, IID                | 2     | 76.86 ± 0.11 | 67.07 ± 2.30 | **81.26 ± 0.10** | 71.80 ± 0.11     |

- FedAvg + QEFA beats FedAvg in 9/10 MNIST non-IID seeds and 4/4 CIFAR-10 non-IID seeds.
- FedProx + QEFA is the best method on MNIST, but not on CIFAR-10.
- The CIFAR-10 results use few seeds and should be read as preliminary.

## Experimental setup

| | MNIST | CIFAR-10 |
|---|---|---|
| Client 0 (clean labels) | 1,000 samples | 5,000 samples |
| Client 1 (25% label noise) | 5,000 samples | 20,000 samples |
| Model | SimpleCNN | ResNet-9 |
| Batch size | 32 | 64 |

SGD with learning rate 0.01, momentum 0.9, weight decay 0.0001. Non-IID splits use a Dirichlet
distribution with α = 0.1. FedProx uses μ = 0.1.

## Getting started

Developed with Python 3.13. A CUDA GPU is used if available.

### Backend

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements_api.txt
uvicorn api.main:app --port 8000
```

Run from the `backend` folder, since config and log paths are relative. Interactive API docs are at
<http://localhost:8000/docs>.

Datasets download automatically on the first training run. Trained weights are not in the repository,
so the prediction endpoints return 503 until you have run a training job.

### Start a training job

```bash
curl -X POST http://localhost:8000/api/train \
  -H "Content-Type: application/json" \
  -d '{"dataset": "mnist", "mode": "non_iid", "num_seeds": 1}'
```

After a job, the models saved for the prediction demo come from the seed where QEFA gained most over
FedAvg. They are for demonstration; use the table above to compare methods.

### Dashboard

Requires Node.js 18 or later. With the backend running, open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Then open <http://localhost:5173>.

## Command-line experiments

Earlier MNIST experiments (FedAvg and FedAvg + QEFA) can be run without the API. From `backend`:

```bash
python experiments/run_multiple_seeds.py       # non-IID, 10 seeds
python experiments/run_multiple_seeds_iid.py   # IID, 10 seeds
```

Saved outputs are in `backend/logs/multi_seed_results_iid/` and `backend/logs/multi_seed_results/`.

**Note on `multi_seed_results/` (non-IID, 5 seeds):** these were produced by an earlier quality scorer
that did not read the client metrics, so both clients received the same quality score. Client 0's
weight is a constant 1/3, and the runs are a fixed blend of equal and size-based weighting, not QEFA.
On seeds 1-5 this blend averaged 90.12% and the current FedAvg + QEFA averaged 90.13%, with identical
FedAvg baselines.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/train` | Start a training job |
| `GET` / `DELETE` | `/api/train/{job_id}` | Job status / cancel |
| `WS` | `/api/train/{job_id}/ws` | Live round-by-round updates |
| `GET` | `/api/results/compare/{mode}` | Statistics across saved runs |
| `GET` | `/api/results/explain/{job_id}` | Aggregation explanations |
| `POST` | `/api/predict` | Classify an image with each loaded model |
| `POST` | `/api/predict/sweep` | Confidence across noise levels |
| `DELETE` | `/api/admin/clear` | Delete all saved runs and models |

The API has no authentication and allows any origin. Run it locally only. Note that
`/api/admin/clear` also deletes the saved runs behind the results table.

## Project structure

```
backend/
  api/               FastAPI app: routers, training manager, cache, predictor, explainer
  src/
    client/          FedAvg and FedProx clients
    server/          Aggregation (FedAvg, QEFA) and quality scorer
    data/            Dataset loading, Dirichlet partitioning, label noise
    models/          SimpleCNN, ResNet-9
  configs/           One YAML file per dataset, split and method
  experiments/       Command-line experiment runners
  logs/              Saved experiment runs and plots
  demo_images/       CIFAR-10 sample images for the predictor
  mnist_samples/     MNIST sample images for the predictor
frontend/
  src/               Pages, components, API client, WebSocket hook
```

## Limitations

- Only two clients, one noise rate and one Dirichlet α have been evaluated.
- The 50/50 quality-size blend is fixed rather than tuned.
- Training is a single-process simulation, with no networked clients.
- No defence against adversarial clients that report misleading training metrics.

## Author

Rithurson Shanmugaraja. Supervised by Mr. Pubudu De Silva.

## Citation

```bibtex
@thesis{shanmugaraja2026qefa,
  author = {Shanmugaraja, Rithurson},
  title  = {Dynamic Quality-Aware Federated Learning: A Training Dynamics Approach to
            Intelligent Model Aggregation with System-Level Explainability},
  type   = {BEng (Hons) thesis},
  school = {Informatics Institute of Technology, in collaboration with the University of Westminster},
  year   = {2026}
}
```

## License

[MIT](LICENSE)
