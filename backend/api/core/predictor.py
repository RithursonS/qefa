"""
ModelPredictor — loads trained models, runs inference for MNIST and CIFAR-10.

Models are namespaced as  "mnist:fedavg",  "cifar10:qefa"  etc.
register_model(strategy, model, dataset) stores under the correct key.
predict() and noise_sweep() accept a `dataset` param to route correctly.
"""

import base64
import io
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


# ── Preprocessing pipelines ───────────────────────────────────────────────────

_MNIST_MEAN = (0.1307,)
_MNIST_STD  = (0.3081,)

_MNIST_PREPROCESS = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize(_MNIST_MEAN, _MNIST_STD),
])

_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD  = (0.2023, 0.1994, 0.2010)

_CIFAR_PREPROCESS = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
])

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


class ModelPredictor:
    """
    Loads trained models for both MNIST and CIFAR-10 and serves predictions.
    Models are keyed as  "<dataset>:<strategy>"  e.g. "mnist:fedavg".
    """

    def __init__(self):
        self._models: Dict[str, torch.nn.Module] = {}
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _MODELS_DIR = Path("./models")

    # ── Registration ──────────────────────────────────────────────────────────

    def register_model(self, strategy: str, model: torch.nn.Module, dataset: str = "mnist"):
        """Register a freshly-trained model directly (no file needed)."""
        key = f"{dataset}:{strategy}"
        model.eval()
        self._models[key] = model.to(self._device)

    def save_model(self, strategy: str, dataset: str = "mnist"):
        """Persist the in-memory model to disk so it survives restarts."""
        key = f"{dataset}:{strategy}"
        if key not in self._models:
            return
        self._MODELS_DIR.mkdir(parents=True, exist_ok=True)
        path = self._MODELS_DIR / f"{dataset}_{strategy}.pt"
        torch.save(self._models[key].state_dict(), path)

    def load_models(self) -> list:
        """Load all saved .pt models from disk on startup. Returns list of loaded keys."""
        from models import get_model as _get_model

        loaded = []
        if not self._MODELS_DIR.exists():
            return loaded

        for pt_file in self._MODELS_DIR.glob("*.pt"):
            # Filename format: <dataset>_<strategy>.pt
            # strategy names can contain underscores (fedprox_qefa) so split on first _
            stem = pt_file.stem  # e.g. "mnist_fedprox_qefa"
            parts = stem.split("_", 1)
            if len(parts) != 2:
                continue
            dataset, strategy = parts[0], parts[1]

            # Build minimal config to reconstruct the model architecture
            if dataset == "cifar10":
                config = {"model": {"architecture": "resnet9",   "input_channels": 3,  "num_classes": 10}}
            else:
                config = {"model": {"architecture": "simple_cnn", "input_channels": 1, "num_classes": 10}}

            try:
                model = _get_model(config)
                model.load_state_dict(torch.load(pt_file, map_location=self._device, weights_only=True))
                model.eval()
                self._models[f"{dataset}:{strategy}"] = model.to(self._device)
                loaded.append(f"{dataset}:{strategy}")
            except Exception as e:
                print(f"  [predictor] failed to load {pt_file.name}: {e}")

        return loaded

    @property
    def loaded_strategies(self) -> List[str]:
        """Return bare strategy names for the default (mnist) dataset."""
        return [k.split(":", 1)[1] for k in self._models if k.startswith("mnist:")]

    def loaded_strategies_for(self, dataset: str) -> List[str]:
        prefix = f"{dataset}:"
        return [k[len(prefix):] for k in self._models if k.startswith(prefix)]

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, image_b64: str, noise_level: float = 0.0,
                dataset: str = "mnist") -> Dict:
        t0 = time.time()
        tensor, noisy_b64 = self._preprocess(image_b64, noise_level, dataset)

        strategies = self.loaded_strategies_for(dataset)
        results: Dict = {
            "models_loaded":   strategies,
            "noisy_image_b64": noisy_b64,
        }

        for strategy in strategies:
            model = self._models[f"{dataset}:{strategy}"]
            results[strategy] = self._run_inference(model, tensor, dataset)

        results["inference_ms"] = round((time.time() - t0) * 1000, 2)
        return results

    def noise_sweep(self, image_b64: str, noise_levels: List[float],
                    dataset: str = "mnist") -> List[Dict]:
        strategies = self.loaded_strategies_for(dataset)
        points = []
        for level in noise_levels:
            tensor, _ = self._preprocess(image_b64, level, dataset)
            point = {"noise_level": level}
            for strategy in strategies:
                model = self._models[f"{dataset}:{strategy}"]
                pred = self._run_inference(model, tensor, dataset)
                point[f"{strategy}_conf"] = pred["confidence"]
            points.append(point)
        return points

    # ── Internals ─────────────────────────────────────────────────────────────

    def _preprocess(self, image_b64: str, noise_level: float,
                    dataset: str) -> Tuple[torch.Tensor, Optional[str]]:
        img_bytes = base64.b64decode(image_b64)

        if dataset == "cifar10":
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            tensor = _CIFAR_PREPROCESS(img).unsqueeze(0).to(self._device)
        else:
            img = Image.open(io.BytesIO(img_bytes)).convert("L")
            tensor = _MNIST_PREPROCESS(img).unsqueeze(0).to(self._device)

        noisy_b64 = None
        if noise_level > 0.0:
            tensor, noisy_b64 = self._apply_noise(tensor, noise_level, dataset)

        return tensor, noisy_b64

    def _apply_noise(self, tensor: torch.Tensor, noise_level: float,
                     dataset: str) -> Tuple[torch.Tensor, str]:
        std = noise_level * 2.0
        noise = torch.randn_like(tensor) * std
        noisy_tensor = tensor + noise
        noisy_b64 = self._tensor_to_preview_b64(noisy_tensor, dataset)
        return noisy_tensor, noisy_b64

    def _tensor_to_preview_b64(self, tensor: torch.Tensor, dataset: str) -> str:
        t = tensor.squeeze().cpu().detach()
        if dataset == "cifar10":
            # [3, 32, 32] → denorm → clamp → PIL RGB
            mean = torch.tensor(_CIFAR_MEAN).view(3, 1, 1)
            std  = torch.tensor(_CIFAR_STD).view(3, 1, 1)
            t = torch.clamp(t * std + mean, 0.0, 1.0)
            arr = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="RGB").resize((96, 96), Image.NEAREST)
        else:
            t = torch.clamp(t * _MNIST_STD[0] + _MNIST_MEAN[0], 0.0, 1.0)
            arr = (t.numpy() * 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="L").resize((112, 112), Image.NEAREST)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    def _run_inference(self, model: torch.nn.Module, tensor: torch.Tensor,
                       dataset: str) -> Dict:
        with torch.no_grad():
            logits = model(tensor)
            probs  = F.softmax(logits, dim=1)[0]
            pred   = int(probs.argmax().item())
            conf   = float(probs[pred].item())

        label = CIFAR10_CLASSES[pred] if dataset == "cifar10" else str(pred)

        return {
            "prediction":    pred,
            "label":         label,
            "confidence":    round(conf, 4),
            "probabilities": [round(float(p), 4) for p in probs.tolist()],
        }
