"""Train staged residual MLPs and export a browser-readable model bundle.

The first bundle entry is trained with id=0 only, the next with id=0..1, and
so on through id=0..23. Each stage contains a purely data-driven model and a
physics-anchored residual model. Training behavior is controlled by
config/model_config.json or a JSON file supplied with --config.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from copy import deepcopy
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "data.csv"
CONFIG_PATH = ROOT / "config" / "model_config.json"
ARTIFACT_DIR = ROOT / "artifacts"
APP_DIR = ROOT / "app"
GENERATED_DIR = APP_DIR / "generated"
VENDOR_DIR = APP_DIR / "vendor"
OUTPUT_SCALES = np.array([110.0, 2.6], dtype=np.float32)

DEFAULT_CONFIG: dict[str, Any] = {
    "model": {
        "hiddenWidth": 32,
        "residualBlocks": 2,
        "activation": "tanh",
        "residualScale": 0.55,
    },
    "training": {
        "epochs": 850,
        "learningRate": 0.018,
        "optimizer": "adam",
        "weightDecay": 0.00015,
        "anchorPenalty": 0.16,
        "collocationPoints": 256,
        "seed": 20260718,
    },
    "gp": {
        "lengthScale": 0.42,
        "noise": 0.025,
        "plainMultiplier": 1.0,
        "physicsMultiplier": 2.0,
    },
    "physics": {
        "torqueBase": 25.0,
        "torqueAmplitude": 78.0,
        "torqueThreshold": 0.32,
        "torqueSteepness": 8.0,
        "overheatPenalty": 9.0,
        "overheatThreshold": 0.88,
        "overheatSteepness": 8.0,
        "separatorBase": 0.35,
        "separatorAmplitude": 2.0,
        "separatorThreshold": 0.28,
        "separatorSteepness": 5.0,
    },
    "optimization": {
        "torqueThreshold": 70.0,
        "separatorGoal": "minimize",
        "separatorLimit": 1.5,
        "confidenceLevel": 0.95,
        "recommendationCount": 3,
        "torquePriorStd": 24.0,
        "separatorPriorStd": 0.5,
        "torqueNoiseStd": 6.0,
        "separatorNoiseStd": 0.16,
        "search": {
            "p1Min": 350.0,
            "p1Max": 500.0,
            "p1Step": 10.0,
            "p2Min": 1750.0,
            "p2Max": 2395.0,
            "p2Step": 5.0,
            "tMin": 34.0,
            "tMax": 70.0,
            "tStep": 1.0,
        },
    },
}


def merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for section, values in override.items():
        if isinstance(values, dict) and isinstance(result.get(section), dict):
            result[section].update(values)
        else:
            result[section] = values
    return result


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    model = config["model"]
    training = config["training"]
    gp = config["gp"]
    physics = config["physics"]
    optimization = config["optimization"]

    model["hiddenWidth"] = int(model["hiddenWidth"])
    model["residualBlocks"] = int(model["residualBlocks"])
    training["epochs"] = int(training["epochs"])
    training["collocationPoints"] = int(training["collocationPoints"])
    training["seed"] = int(training["seed"])

    if not 4 <= model["hiddenWidth"] <= 128:
        raise ValueError("hiddenWidth must be between 4 and 128")
    if not 1 <= model["residualBlocks"] <= 6:
        raise ValueError("residualBlocks must be between 1 and 6")
    if model["activation"] not in {"tanh", "relu", "silu"}:
        raise ValueError("activation must be tanh, relu, or silu")
    if not 0.05 <= float(model["residualScale"]) <= 2.0:
        raise ValueError("residualScale must be between 0.05 and 2.0")
    if not 50 <= training["epochs"] <= 10_000:
        raise ValueError("epochs must be between 50 and 10000")
    if training["optimizer"] not in {"adam", "adamw"}:
        raise ValueError("optimizer must be adam or adamw")
    if not 1e-5 <= float(training["learningRate"]) <= 0.2:
        raise ValueError("learningRate must be between 1e-5 and 0.2")
    if not 0 <= float(training["weightDecay"]) <= 0.1:
        raise ValueError("weightDecay must be between 0 and 0.1")
    if not 0 <= float(training["anchorPenalty"]) <= 10:
        raise ValueError("anchorPenalty must be between 0 and 10")
    if not 32 <= training["collocationPoints"] <= 4096:
        raise ValueError("collocationPoints must be between 32 and 4096")
    if not 0.05 <= float(gp["lengthScale"]) <= 3.0:
        raise ValueError("lengthScale must be between 0.05 and 3.0")
    if not 1e-6 <= float(gp["noise"]) <= 1.0:
        raise ValueError("noise must be between 1e-6 and 1.0")
    if not 0.1 <= float(gp["physicsMultiplier"]) <= 5.0:
        raise ValueError("physicsMultiplier must be between 0.1 and 5.0")
    if float(gp["plainMultiplier"]) != 1.0:
        raise ValueError("plainMultiplier is fixed at 1.0")
    for key, value in physics.items():
        physics[key] = float(value)
        if not math.isfinite(physics[key]):
            raise ValueError(f"physics.{key} must be finite")

    optimization["torqueThreshold"] = float(optimization["torqueThreshold"])
    optimization["separatorLimit"] = float(optimization["separatorLimit"])
    optimization["confidenceLevel"] = float(optimization["confidenceLevel"])
    optimization["recommendationCount"] = int(optimization["recommendationCount"])
    for key in ("torquePriorStd", "separatorPriorStd", "torqueNoiseStd", "separatorNoiseStd"):
        optimization[key] = float(optimization[key])
        if not math.isfinite(optimization[key]) or optimization[key] <= 0:
            raise ValueError(f"optimization.{key} must be a positive finite number")
    if optimization["separatorGoal"] not in {"minimize", "limit_then_minimize"}:
        raise ValueError("optimization.separatorGoal must be minimize or limit_then_minimize")
    if not 0.5 <= optimization["confidenceLevel"] <= 0.999:
        raise ValueError("optimization.confidenceLevel must be between 0.5 and 0.999")
    if not 1 <= optimization["recommendationCount"] <= 10:
        raise ValueError("optimization.recommendationCount must be between 1 and 10")
    if not math.isfinite(optimization["torqueThreshold"]) or not math.isfinite(optimization["separatorLimit"]):
        raise ValueError("optimization thresholds must be finite")

    search = optimization["search"]
    axes = []
    for name in ("p1", "p2", "t"):
        for suffix in ("Min", "Max", "Step"):
            key = name + suffix
            search[key] = float(search[key])
            if not math.isfinite(search[key]):
                raise ValueError(f"optimization.search.{key} must be finite")
        minimum, maximum, step = search[name + "Min"], search[name + "Max"], search[name + "Step"]
        if minimum >= maximum:
            raise ValueError(f"optimization.search.{name}Min must be less than {name}Max")
        if step <= 0:
            raise ValueError(f"optimization.search.{name}Step must be positive")
        axes.append(int(math.floor((maximum - minimum) / step)) + 2)
    if math.prod(axes) > 200_000:
        raise ValueError("optimization search grid must contain at most 200000 candidates")
    return config


def load_config(path: Path) -> dict[str, Any]:
    override = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return validate_config(merge_config(DEFAULT_CONFIG, override))


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def write_progress(path: Path | None, payload: dict[str, Any]) -> None:
    if path is not None:
        atomic_write_text(path, json.dumps(payload, ensure_ascii=False))


def load_rows() -> list[dict[str, float]]:
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]
    rows.sort(key=lambda item: int(item["id"]))
    expected = list(range(24))
    actual = [int(row["id"]) for row in rows]
    if actual != expected:
        raise ValueError(f"id must be exactly 0..23; received {actual}")
    return rows


def activate(value: torch.Tensor, name: str) -> torch.Tensor:
    if name == "relu":
        return torch.relu(value)
    if name == "silu":
        return torch.nn.functional.silu(value)
    return torch.tanh(value)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, activation_name: str, residual_scale: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.activation_name = activation_name
        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch = activate(self.fc1(x), self.activation_name)
        return activate(x + self.residual_scale * self.fc2(branch), self.activation_name)


class ResidualMLP(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        model_config = config["model"]
        width = model_config["hiddenWidth"]
        self.activation_name = model_config["activation"]
        self.input = nn.Linear(3, width)
        self.blocks = nn.ModuleList(
            [ResidualBlock(width, self.activation_name, model_config["residualScale"])
             for _ in range(model_config["residualBlocks"])]
        )
        self.output = nn.Linear(width, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = activate(self.input(x), self.activation_name)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(hidden)


def softplus_np(value: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, value)


def physics_anchor(
    raw_x: np.ndarray,
    energy_bounds: tuple[float, float],
    config: dict[str, Any],
) -> np.ndarray:
    """Abstract shape from docs/model_abstraction.md, not a strict law."""
    physics = config["physics"]
    energy = (raw_x[:, 0] + raw_x[:, 1]) * raw_x[:, 2]
    lo, hi = energy_bounds
    h = np.clip((energy - lo) / (hi - lo), 0.0, 1.0)

    sigmoid = 1.0 / (1.0 + np.exp(-physics["torqueSteepness"] * (h - physics["torqueThreshold"])))
    over_arg = physics["overheatSteepness"] * (h - physics["overheatThreshold"])
    over_norm = float(softplus_np(np.array(physics["overheatSteepness"] * (1 - physics["overheatThreshold"]))))
    torque = physics["torqueBase"] + physics["torqueAmplitude"] * sigmoid
    torque -= physics["overheatPenalty"] * softplus_np(over_arg) / max(over_norm, 1e-6)

    heat_arg = physics["separatorSteepness"] * (h - physics["separatorThreshold"])
    heat_norm = float(softplus_np(np.array(physics["separatorSteepness"] * (1 - physics["separatorThreshold"]))))
    separator = physics["separatorBase"]
    separator += physics["separatorAmplitude"] * softplus_np(heat_arg) / max(heat_norm, 1e-6)
    return np.column_stack([torque, separator]).astype(np.float32) / OUTPUT_SCALES


def rbf_inverse(x: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    gp = config["gp"]
    delta = x[:, None, :] - x[None, :, :]
    kernel = np.exp(-0.5 * np.sum(delta * delta, axis=2) / (gp["lengthScale"] ** 2))
    kernel += gp["noise"] * np.eye(len(x), dtype=np.float32)
    return np.linalg.inv(kernel).astype(np.float32)


def gp_confidence(
    query: np.ndarray,
    train_x: np.ndarray,
    inverse: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    length_scale = config["gp"]["lengthScale"]
    delta = query[:, None, :] - train_x[None, :, :]
    cross = np.exp(-0.5 * np.sum(delta * delta, axis=2) / (length_scale ** 2))
    reduction = np.einsum("bi,ij,bj->b", cross, inverse, cross)
    return np.clip(reduction, 0.0, 1.0).astype(np.float32)


def normal_cdf(value: np.ndarray) -> np.ndarray:
    """Fast normal CDF approximation without adding a SciPy dependency."""
    absolute = np.abs(value)
    t = 1.0 / (1.0 + 0.2316419 * absolute)
    polynomial = t * (
        0.319381530
        + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))
    )
    tail = np.exp(-0.5 * absolute ** 2) / math.sqrt(2.0 * math.pi) * polynomial
    positive = 1.0 - tail
    return np.where(value >= 0, positive, 1.0 - positive)


def candidate_axis(minimum: float, maximum: float, step: float) -> np.ndarray:
    values = minimum + step * np.arange(int(math.floor((maximum - minimum) / step)) + 1)
    if maximum - values[-1] > 1e-7:
        values = np.append(values, maximum)
    return values.astype(np.float32)


def make_candidates(config: dict[str, Any]) -> np.ndarray:
    search = config["optimization"]["search"]
    axes = [
        candidate_axis(search["p1Min"], search["p1Max"], search["p1Step"]),
        candidate_axis(search["p2Min"], search["p2Max"], search["p2Step"]),
        candidate_axis(search["tMin"], search["tMax"], search["tStep"]),
    ]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.column_stack([item.reshape(-1) for item in mesh]).astype(np.float32)


def output_gp_posterior(
    query_x: np.ndarray,
    train_x: np.ndarray,
    residual_y: np.ndarray,
    prior_mean: np.ndarray,
    prior_std: float,
    noise_std: float,
    length_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    delta = train_x[:, None, :] - train_x[None, :, :]
    correlation = np.exp(-0.5 * np.sum(delta * delta, axis=2) / (length_scale ** 2))
    covariance = prior_std ** 2 * correlation + noise_std ** 2 * np.eye(len(train_x))
    inverse = np.linalg.inv(covariance)
    alpha = inverse @ residual_y

    means = np.empty(len(query_x), dtype=np.float64)
    stds = np.empty(len(query_x), dtype=np.float64)
    for start in range(0, len(query_x), 20_000):
        stop = min(len(query_x), start + 20_000)
        delta_query = query_x[start:stop, None, :] - train_x[None, :, :]
        correlation_query = np.exp(-0.5 * np.sum(delta_query * delta_query, axis=2) / (length_scale ** 2))
        cross = prior_std ** 2 * correlation_query
        means[start:stop] = prior_mean[start:stop] + cross @ alpha
        reduction = np.einsum("bi,ij,bj->b", cross, inverse, cross)
        # Acquisition probabilities describe the next measured outcome, so the
        # predictive variance includes both latent-function uncertainty and
        # the configured observation noise.
        stds[start:stop] = np.sqrt(np.maximum(prior_std ** 2 - reduction, 0.0) + noise_std ** 2)
    return means, stds


def select_recommendations(
    raw_candidates: np.ndarray,
    stage_raw: np.ndarray,
    stage_y: np.ndarray,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    optimization = config["optimization"]
    goal = optimization["separatorGoal"]
    length_scale = config["gp"]["lengthScale"]
    count = optimization["recommendationCount"]
    search = optimization["search"]
    search_lo = np.array([search["p1Min"], search["p2Min"], search["tMin"]], dtype=np.float32)
    search_hi = np.array([search["p1Max"], search["p2Max"], search["tMax"]], dtype=np.float32)
    normalized_candidates = 2.0 * (raw_candidates - search_lo) / (search_hi - search_lo) - 1.0
    stage_x = 2.0 * (stage_raw - search_lo) / (search_hi - search_lo) - 1.0
    corner_energies = [
        (p1 + p2) * duration
        for p1 in (search_lo[0], search_hi[0])
        for p2 in (search_lo[1], search_hi[1])
        for duration in (search_lo[2], search_hi[2])
    ]
    energy_bounds = (float(min(corner_energies)), float(max(corner_energies)))

    measured = np.any(
        np.all(np.isclose(raw_candidates[:, None, :], stage_raw[None, :, :], atol=1e-6), axis=2),
        axis=1,
    )
    candidates = raw_candidates[~measured]
    normalized = normalized_candidates[~measured]
    if not len(candidates):
        return []

    anchor_train = physics_anchor(stage_raw, energy_bounds, config) * OUTPUT_SCALES
    anchor_query = physics_anchor(candidates, energy_bounds, config) * OUTPUT_SCALES
    torque_mean, torque_std = output_gp_posterior(
        normalized, stage_x, stage_y[:, 0] - anchor_train[:, 0], anchor_query[:, 0],
        optimization["torquePriorStd"], optimization["torqueNoiseStd"], length_scale,
    )
    separator_mean, separator_std = output_gp_posterior(
        normalized, stage_x, stage_y[:, 1] - anchor_train[:, 1], anchor_query[:, 1],
        optimization["separatorPriorStd"], optimization["separatorNoiseStd"], length_scale,
    )

    torque_z = (torque_mean - optimization["torqueThreshold"]) / np.maximum(torque_std, 1e-9)
    torque_probability = np.clip(normal_cdf(torque_z), 1e-12, 1.0)
    if goal == "limit_then_minimize":
        separator_z = (optimization["separatorLimit"] - separator_mean) / np.maximum(separator_std, 1e-9)
        separator_probability = np.clip(normal_cdf(separator_z), 1e-12, 1.0)
    else:
        separator_probability = np.ones(len(candidates))
    feasible_probability = torque_probability * separator_probability

    observed_feasible = stage_y[:, 0] >= optimization["torqueThreshold"]
    if goal == "limit_then_minimize":
        observed_feasible &= stage_y[:, 1] <= optimization["separatorLimit"]
    expected_improvement = np.zeros(len(candidates), dtype=np.float64)
    if np.any(observed_feasible):
        incumbent = float(np.min(stage_y[observed_feasible, 1]))
        improvement_z = (incumbent - separator_mean) / np.maximum(separator_std, 1e-9)
        expected_improvement = (
            (incumbent - separator_mean) * normal_cdf(improvement_z)
            + separator_std * np.exp(-0.5 * improvement_z ** 2) / math.sqrt(2.0 * math.pi)
        )
        acquisition = feasible_probability * expected_improvement / optimization["separatorPriorStd"]
    else:
        uncertainty = 0.5 * (
            torque_std / optimization["torquePriorStd"]
            + separator_std / optimization["separatorPriorStd"]
        )
        acquisition = feasible_probability * (0.25 + 0.75 * np.clip(uncertainty, 0.0, 1.0))

    nearest_distance = np.sqrt(
        np.min(np.sum((normalized[:, None, :] - stage_x[None, :, :]) ** 2, axis=2), axis=1)
    )
    order = np.argsort(-acquisition)
    selected: list[int] = []
    for index in order:
        if selected:
            distance_to_selected = np.sqrt(
                np.min(np.sum((normalized[index] - normalized[selected]) ** 2, axis=1))
            )
            if distance_to_selected < 0.08:
                continue
        selected.append(int(index))
        if len(selected) == count:
            break

    confidence_z = NormalDist().inv_cdf(0.5 + optimization["confidenceLevel"] / 2.0)
    recommendations = []
    for rank, index in enumerate(selected, start=1):
        reason_codes = []
        if torque_probability[index] >= 0.8:
            reason_codes.append("HIGH_TORQUE_FEASIBILITY")
        elif 0.2 <= torque_probability[index] <= 0.8:
            reason_codes.append("TORQUE_BOUNDARY")
        if goal == "limit_then_minimize":
            if separator_probability[index] >= 0.8:
                reason_codes.append("SEPARATOR_LIMIT_FEASIBLE")
            elif 0.2 <= separator_probability[index] <= 0.8:
                reason_codes.append("SEPARATOR_BOUNDARY")
        if expected_improvement[index] > 0.01 * optimization["separatorPriorStd"]:
            reason_codes.append("EXPECTED_SEPARATOR_IMPROVEMENT")
        uncertainty_ratio = 0.5 * (
            torque_std[index] / optimization["torquePriorStd"]
            + separator_std[index] / optimization["separatorPriorStd"]
        )
        if uncertainty_ratio >= 0.55:
            reason_codes.append("HIGH_OUTPUT_UNCERTAINTY")
        if nearest_distance[index] >= 0.35:
            reason_codes.append("FAR_FROM_MEASUREMENTS")
        if not reason_codes:
            reason_codes.append("BEST_ACQUISITION_SCORE")

        recommendations.append({
            "rank": rank,
            "input": {"p1": round(float(candidates[index, 0]), 6), "p2": round(float(candidates[index, 1]), 6), "t": round(float(candidates[index, 2]), 6)},
            "torque": {
                "mean": round(float(torque_mean[index]), 6),
                "std": round(float(torque_std[index]), 6),
                "lower": round(float(torque_mean[index] - confidence_z * torque_std[index]), 6),
                "probabilityAboveThreshold": round(float(torque_probability[index]), 7),
            },
            "separator": {
                "mean": round(float(separator_mean[index]), 6),
                "std": round(float(separator_std[index]), 6),
                "upper": round(float(separator_mean[index] + confidence_z * separator_std[index]), 6),
                "probabilityBelowLimit": round(float(separator_probability[index]), 7) if goal == "limit_then_minimize" else None,
            },
            "feasibleProbability": round(float(feasible_probability[index]), 7),
            "expectedImprovement": round(float(expected_improvement[index]), 7),
            "acquisitionScore": round(float(acquisition[index]), 7),
            "nearestDistance": round(float(nearest_distance[index]), 7),
            "reasonCodes": reason_codes,
        })
    return recommendations


def tensor_anchor(
    raw_x: torch.Tensor,
    energy_bounds: tuple[float, float],
    config: dict[str, Any],
) -> torch.Tensor:
    physics = config["physics"]
    energy = (raw_x[:, 0] + raw_x[:, 1]) * raw_x[:, 2]
    lo, hi = energy_bounds
    h = torch.clamp((energy - lo) / (hi - lo), 0.0, 1.0)

    torque = physics["torqueBase"] + physics["torqueAmplitude"] * torch.sigmoid(
        physics["torqueSteepness"] * (h - physics["torqueThreshold"])
    )
    over_norm = math.log1p(math.exp(physics["overheatSteepness"] * (1 - physics["overheatThreshold"])))
    torque -= physics["overheatPenalty"] * torch.nn.functional.softplus(
        physics["overheatSteepness"] * (h - physics["overheatThreshold"])
    ) / max(over_norm, 1e-6)

    heat_norm = math.log1p(math.exp(physics["separatorSteepness"] * (1 - physics["separatorThreshold"])))
    separator = physics["separatorBase"] + physics["separatorAmplitude"] * torch.nn.functional.softplus(
        physics["separatorSteepness"] * (h - physics["separatorThreshold"])
    ) / max(heat_norm, 1e-6)
    return torch.stack([torque / OUTPUT_SCALES[0], separator / OUTPUT_SCALES[1]], dim=1)


def export_layer(layer: nn.Linear) -> dict[str, list]:
    return {
        "weight": layer.weight.detach().cpu().numpy().round(7).tolist(),
        "bias": layer.bias.detach().cpu().numpy().round(7).tolist(),
    }


def export_model(model: ResidualMLP) -> dict[str, object]:
    return {
        "input": export_layer(model.input),
        "blocks": [{"fc1": export_layer(block.fc1), "fc2": export_layer(block.fc2)} for block in model.blocks],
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
    config: dict[str, Any],
) -> tuple[ResidualMLP, dict[str, float]]:
    training = config["training"]
    physics_multiplier = config["gp"]["physicsMultiplier"]
    torch.manual_seed(training["seed"] + stage * 37 + (1 if mode == "physics" else 0))
    model = ResidualMLP(config)
    optimizer_class = torch.optim.AdamW if training["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(
        model.parameters(), lr=training["learningRate"], weight_decay=training["weightDecay"]
    )

    tx = torch.tensor(x_train, dtype=torch.float32)
    traw = torch.tensor(raw_train, dtype=torch.float32)
    ty = torch.tensor(y_train / OUTPUT_SCALES, dtype=torch.float32)

    rng = np.random.default_rng(training["seed"] + stage * 101)
    colloc_norm = rng.uniform(-1.0, 1.0, size=(training["collocationPoints"], 3)).astype(np.float32)
    colloc_conf = gp_confidence(colloc_norm, x_train, inverse, config)
    tcx = torch.tensor(colloc_norm, dtype=torch.float32)
    tcconf = torch.tensor(colloc_conf[:, None], dtype=torch.float32)
    train_confidence = gp_confidence(x_train, x_train, inverse, config)
    ttrain_conf = torch.tensor(np.minimum(1.0, physics_multiplier * train_confidence)[:, None], dtype=torch.float32)

    final_data = 0.0
    final_anchor = 0.0
    for _ in range(training["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        raw_output = model(tx)
        if mode == "physics":
            prediction = tensor_anchor(traw, energy_bounds, config) + ttrain_conf * raw_output
            residual_colloc = model(tcx)
            low_support = 1.0 - torch.clamp(physics_multiplier * tcconf, 0.0, 1.0)
            anchor_loss = torch.mean(low_support * residual_colloc.square())
            loss = torch.mean((prediction - ty).square()) + training["anchorPenalty"] * anchor_loss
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
    for candidate in (package / "package_data" / "plotly.min.js", package / "package_data" / "plotly.js"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Plotly JavaScript bundle was not found in the installed package")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--progress", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    write_progress(args.progress, {"status": "running", "stage": -1, "totalStages": 24})

    rows = load_rows()
    raw_x = np.array([[row["p1"], row["p2"], row["t"]] for row in rows], dtype=np.float32)
    y = np.array([[row["T"], row["S"]] for row in rows], dtype=np.float32)

    observed_lo = raw_x.min(axis=0)
    observed_hi = raw_x.max(axis=0)
    padding = np.maximum((observed_hi - observed_lo) * 0.08, np.array([4.0, 20.0, 1.5]))
    input_lo = observed_lo - padding
    input_hi = observed_hi + padding
    norm_x = 2.0 * (raw_x - input_lo) / (input_hi - input_lo) - 1.0

    corner_energies = [
        (p1 + p2) * duration
        for p1 in (input_lo[0], input_hi[0])
        for p2 in (input_lo[1], input_hi[1])
        for duration in (input_lo[2], input_hi[2])
    ]
    energy_bounds = (float(min(corner_energies)), float(max(corner_energies)))
    raw_candidates = make_candidates(config)

    stages = []
    for stage in range(24):
        count = stage + 1
        stage_x, stage_raw, stage_y = norm_x[:count], raw_x[:count], y[:count]
        inverse = rbf_inverse(stage_x, config)
        modes = {}
        for mode in ("plain", "physics"):
            model, metrics = train_one(
                stage, mode, stage_x, stage_raw, stage_y, inverse,
                input_lo, input_hi, energy_bounds, config,
            )
            modes[mode] = {"network": export_model(model), "metrics": metrics}
        stages.append({
            "id": stage,
            "count": count,
            "trainRows": list(range(count)),
            "gpInverse": inverse.round(7).tolist(),
            "modes": modes,
            "recommendations": select_recommendations(
                raw_candidates, stage_raw, stage_y, config
            ),
        })
        write_progress(args.progress, {"status": "running", "stage": stage, "totalStages": 24})
        print(f"trained id 0..{stage:02d} ({count:2d} points)", flush=True)

    model_config = config["model"]
    bundle = {
        "schemaVersion": 3,
        "generatedBy": "train_models.py",
        "config": config,
        "architecture": {
            "type": "fully-connected residual MLP",
            "layers": [3] + [model_config["hiddenWidth"]] * (1 + 2 * model_config["residualBlocks"]) + [2],
            "hiddenWidth": model_config["hiddenWidth"],
            "residualBlocks": model_config["residualBlocks"],
            "activation": model_config["activation"],
            "residualScale": model_config["residualScale"],
            "optimizer": config["training"]["optimizer"],
        },
        "inputs": ["p1", "p2", "t"],
        "outputs": ["T", "S"],
        "outputLabels": ["トルク強度 T", "セパ熱 S"],
        "outputScales": OUTPUT_SCALES.tolist(),
        "inputBounds": {"min": input_lo.tolist(), "max": input_hi.tolist()},
        "observedBounds": {"min": observed_lo.tolist(), "max": observed_hi.tolist()},
        "energyBounds": list(energy_bounds),
        "gp": {
            "kernel": "RBF",
            "lengthScale": config["gp"]["lengthScale"],
            "noise": config["gp"]["noise"],
        },
        "confidence": {
            "plainMultiplier": config["gp"]["plainMultiplier"],
            "physicsMultiplier": config["gp"]["physicsMultiplier"],
            "definition": "GP posterior variance reduction; physics mode multiplier is clipped at 1",
        },
        "physics": {
            "source": "docs/model_abstraction.md and docs/process_theory.md",
            "summary": "T: threshold/saturation with overheat decline; S: thresholded heat rise",
            "prediction": "anchor(x) + confidence(x) * residual_mlp(x)",
            "loss": "data_mse + anchorPenalty * (1-confidence) * residual^2 on collocation points",
        },
        "optimization": {
            "method": "physics-mean Gaussian processes with constrained expected improvement",
            "constraint": "T >= torqueThreshold",
            "objective": "minimize S",
            "candidateCount": len(raw_candidates),
        },
        "rows": rows,
        "normalizedInputs": norm_x.round(7).tolist(),
        "stages": stages,
    }

    json_text = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    atomic_write_text(ARTIFACT_DIR / "models.json", json_text)
    atomic_write_text(GENERATED_DIR / "models-data.js", "window.MODEL_DATA=" + json_text + ";\n")
    CONFIG_PATH.parent.mkdir(exist_ok=True)
    atomic_write_text(CONFIG_PATH, json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(locate_plotly_bundle(), VENDOR_DIR / "plotly.min.js")
    write_progress(args.progress, {"status": "complete", "stage": 23, "totalStages": 24})
    print(f"wrote {ARTIFACT_DIR / 'models.json'}", flush=True)
    print(f"wrote {GENERATED_DIR / 'models-data.js'}", flush=True)


if __name__ == "__main__":
    main()
