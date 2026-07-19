"""Train staged residual MLPs and export a browser-readable model bundle.

The first bundle entry is trained with id=0 only, the next with id=0..1, and
so on through id=0..23.  Each stage contains a purely data-driven model and a
physics-anchored residual model.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "data.csv"
ARTIFACT_DIR = ROOT / "artifacts"
APP_DIR = ROOT / "app"
GENERATED_DIR = APP_DIR / "generated"
VENDOR_DIR = APP_DIR / "vendor"

SEED = 20260718
HIDDEN = 32
EPOCHS = 850
LEARNING_RATE = 0.018
GP_LENGTH_SCALE = 0.42
GP_NOISE = 0.025
OUTPUT_SCALES = np.array([110.0, 2.6], dtype=np.float32)


def load_rows() -> list[dict[str, float]]:
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = []
        for row in csv.DictReader(handle):
            rows.append({key: float(value) for key, value in row.items()})
    rows.sort(key=lambda item: int(item["id"]))
    expected = list(range(24))
    actual = [int(row["id"]) for row in rows]
    if actual != expected:
        raise ValueError(f"id must be exactly 0..23; received {actual}")
    return rows


class ResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch = torch.tanh(self.fc1(x))
        return torch.tanh(x + 0.55 * self.fc2(branch))


class ResidualMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(3, HIDDEN)
        self.block1 = ResidualBlock(HIDDEN)
        self.block2 = ResidualBlock(HIDDEN)
        self.output = nn.Linear(HIDDEN, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.input(x))
        hidden = self.block1(hidden)
        hidden = self.block2(hidden)
        return self.output(hidden)


def softplus_np(value: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, value)


def physics_anchor(raw_x: np.ndarray, energy_bounds: tuple[float, float]) -> np.ndarray:
    """Abstract shape from docs/model_abstraction.md, not a strict law."""
    energy = (raw_x[:, 0] + raw_x[:, 1]) * raw_x[:, 2]
    lo, hi = energy_bounds
    h = np.clip((energy - lo) / (hi - lo), 0.0, 1.0)

    sigmoid = 1.0 / (1.0 + np.exp(-8.0 * (h - 0.32)))
    overheat = softplus_np(8.0 * (h - 0.88)) / float(softplus_np(np.array(0.96)))
    torque = 25.0 + 78.0 * sigmoid - 9.0 * overheat

    heat_rise = softplus_np(5.0 * (h - 0.28)) / float(softplus_np(np.array(3.60)))
    separator = 0.35 + 2.00 * heat_rise
    return np.column_stack([torque, separator]).astype(np.float32) / OUTPUT_SCALES


def rbf_inverse(x: np.ndarray) -> np.ndarray:
    delta = x[:, None, :] - x[None, :, :]
    kernel = np.exp(-0.5 * np.sum(delta * delta, axis=2) / (GP_LENGTH_SCALE**2))
    kernel += GP_NOISE * np.eye(len(x), dtype=np.float32)
    return np.linalg.inv(kernel).astype(np.float32)


def gp_confidence(query: np.ndarray, train_x: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    delta = query[:, None, :] - train_x[None, :, :]
    cross = np.exp(-0.5 * np.sum(delta * delta, axis=2) / (GP_LENGTH_SCALE**2))
    reduction = np.einsum("bi,ij,bj->b", cross, inverse, cross)
    return np.clip(reduction, 0.0, 1.0).astype(np.float32)


def tensor_anchor(raw_x: torch.Tensor, energy_bounds: tuple[float, float]) -> torch.Tensor:
    energy = (raw_x[:, 0] + raw_x[:, 1]) * raw_x[:, 2]
    lo, hi = energy_bounds
    h = torch.clamp((energy - lo) / (hi - lo), 0.0, 1.0)
    torque = 25.0 + 78.0 * torch.sigmoid(8.0 * (h - 0.32))
    torque = torque - 9.0 * torch.nn.functional.softplus(8.0 * (h - 0.88)) / math.log1p(math.exp(0.96))
    separator = 0.35 + 2.00 * torch.nn.functional.softplus(5.0 * (h - 0.28)) / math.log1p(math.exp(3.60))
    return torch.stack([torque / OUTPUT_SCALES[0], separator / OUTPUT_SCALES[1]], dim=1)


def export_layer(layer: nn.Linear) -> dict[str, list]:
    return {
        "weight": layer.weight.detach().cpu().numpy().round(7).tolist(),
        "bias": layer.bias.detach().cpu().numpy().round(7).tolist(),
    }


def export_model(model: ResidualMLP) -> dict[str, object]:
    return {
        "input": export_layer(model.input),
        "blocks": [
            {"fc1": export_layer(model.block1.fc1), "fc2": export_layer(model.block1.fc2)},
            {"fc1": export_layer(model.block2.fc1), "fc2": export_layer(model.block2.fc2)},
        ],
        "output": export_layer(model.output),
    }


def train_one(
    stage: int,
    mode: str,
    x_train: np.ndarray,
    raw_train: np.ndarray,
    y_train: np.ndarray,
    inverse: np.ndarray,
    input_lo: np.ndarray,
    input_hi: np.ndarray,
    energy_bounds: tuple[float, float],
) -> tuple[ResidualMLP, dict[str, float]]:
    torch.manual_seed(SEED + stage * 37 + (1 if mode == "physics" else 0))
    model = ResidualMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1.5e-4)

    tx = torch.tensor(x_train, dtype=torch.float32)
    traw = torch.tensor(raw_train, dtype=torch.float32)
    ty = torch.tensor(y_train / OUTPUT_SCALES, dtype=torch.float32)

    rng = np.random.default_rng(SEED + stage * 101)
    colloc_norm = rng.uniform(-1.0, 1.0, size=(256, 3)).astype(np.float32)
    colloc_raw = input_lo + (colloc_norm + 1.0) * 0.5 * (input_hi - input_lo)
    colloc_conf = gp_confidence(colloc_norm, x_train, inverse)
    tcx = torch.tensor(colloc_norm, dtype=torch.float32)
    tcraw = torch.tensor(colloc_raw, dtype=torch.float32)
    tcconf = torch.tensor(colloc_conf[:, None], dtype=torch.float32)

    final_data = 0.0
    final_anchor = 0.0
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        raw_output = model(tx)
        if mode == "physics":
            train_conf = torch.tensor(
                np.minimum(1.0, 2.0 * gp_confidence(x_train, x_train, inverse))[:, None],
                dtype=torch.float32,
            )
            prediction = tensor_anchor(traw, energy_bounds) + train_conf * raw_output
            residual_colloc = model(tcx)
            anchor_loss = torch.mean((1.0 - torch.clamp(2.0 * tcconf, 0.0, 1.0)) * residual_colloc.square())
            loss = torch.mean((prediction - ty).square()) + 0.16 * anchor_loss
        else:
            prediction = raw_output
            anchor_loss = torch.zeros((), dtype=torch.float32)
            loss = torch.mean((prediction - ty).square())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        final_data = float(torch.mean((prediction - ty).square()).detach())
        final_anchor = float(anchor_loss.detach())

    return model, {"dataMseScaled": final_data, "anchorPenalty": final_anchor}


def locate_plotly_bundle() -> Path:
    import plotly

    package = Path(plotly.__file__).resolve().parent
    candidates = [
        package / "package_data" / "plotly.min.js",
        package / "package_data" / "plotly.js",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Plotly JavaScript bundle was not found in the installed package")


def main() -> None:
    rows = load_rows()
    raw_x = np.array([[row["p1"], row["p2"], row["t"]] for row in rows], dtype=np.float32)
    y = np.array([[row["T"], row["S"]] for row in rows], dtype=np.float32)

    observed_lo = raw_x.min(axis=0)
    observed_hi = raw_x.max(axis=0)
    padding = np.maximum((observed_hi - observed_lo) * 0.08, np.array([4.0, 20.0, 1.5]))
    input_lo = observed_lo - padding
    input_hi = observed_hi + padding
    norm_x = 2.0 * (raw_x - input_lo) / (input_hi - input_lo) - 1.0

    corner_energies = []
    for p1 in (input_lo[0], input_hi[0]):
        for p2 in (input_lo[1], input_hi[1]):
            for duration in (input_lo[2], input_hi[2]):
                corner_energies.append((p1 + p2) * duration)
    energy_bounds = (float(min(corner_energies)), float(max(corner_energies)))

    stages = []
    for stage in range(24):
        count = stage + 1
        stage_x = norm_x[:count]
        stage_raw = raw_x[:count]
        stage_y = y[:count]
        inverse = rbf_inverse(stage_x)
        modes = {}
        for mode in ("plain", "physics"):
            model, metrics = train_one(
                stage,
                mode,
                stage_x,
                stage_raw,
                stage_y,
                inverse,
                input_lo,
                input_hi,
                energy_bounds,
            )
            modes[mode] = {"network": export_model(model), "metrics": metrics}
        stages.append(
            {
                "id": stage,
                "count": count,
                "trainRows": list(range(count)),
                "gpInverse": inverse.round(7).tolist(),
                "modes": modes,
            }
        )
        print(f"trained id 0..{stage:02d} ({count:2d} points)")

    bundle = {
        "schemaVersion": 1,
        "generatedBy": "train_models.py",
        "architecture": {
            "type": "fully-connected residual MLP",
            "layers": [3, HIDDEN, HIDDEN, HIDDEN, 2],
            "activation": "tanh",
            "residualScale": 0.55,
        },
        "inputs": ["p1", "p2", "t"],
        "outputs": ["T", "S"],
        "outputLabels": ["トルク強度 T", "セパ熱 S"],
        "outputScales": OUTPUT_SCALES.tolist(),
        "inputBounds": {"min": input_lo.tolist(), "max": input_hi.tolist()},
        "observedBounds": {"min": observed_lo.tolist(), "max": observed_hi.tolist()},
        "energyBounds": list(energy_bounds),
        "gp": {"kernel": "RBF", "lengthScale": GP_LENGTH_SCALE, "noise": GP_NOISE},
        "confidence": {
            "plainMultiplier": 1.0,
            "physicsMultiplier": 2.0,
            "definition": "GP posterior variance reduction; physics mode is clipped 2x",
        },
        "physics": {
            "source": "docs/model_abstraction.md and docs/process_theory.md",
            "summary": "T: threshold/saturation with overheat decline; S: thresholded heat rise",
            "prediction": "anchor(x) + confidence(x) * residual_mlp(x)",
            "loss": "data_mse + 0.16 * (1-confidence) * residual^2 on collocation points",
        },
        "rows": rows,
        "normalizedInputs": norm_x.round(7).tolist(),
        "stages": stages,
    }

    ARTIFACT_DIR.mkdir(exist_ok=True)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    (ARTIFACT_DIR / "models.json").write_text(json_text, encoding="utf-8")
    (GENERATED_DIR / "models-data.js").write_text("window.MODEL_DATA=" + json_text + ";\n", encoding="utf-8")
    shutil.copy2(locate_plotly_bundle(), VENDOR_DIR / "plotly.min.js")
    print(f"wrote {ARTIFACT_DIR / 'models.json'}")
    print(f"wrote {GENERATED_DIR / 'models-data.js'}")


if __name__ == "__main__":
    main()
