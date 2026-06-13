"""Improved fault-aware graph placement model."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .baseline import fastest_feasible_assignment
from .evaluation import evaluate_assignment


def _objective(metrics: Dict[str, float]) -> float:
    """Multi-objective scalar cost used by local search."""
    return (
        metrics["latency_ms"]
        + 0.08 * metrics["transfer_ms_sum"]
        + 0.015 * metrics["energy_units"]
        + 55.0 * metrics["risk_weighted_runtime"]
        + 0.08 * metrics["load_imbalance"]
        + 4.0 * metrics["memory_penalty"]
    )


def _device_memory_usage(nodes: pd.DataFrame, assignment: Dict[str, str]) -> Dict[str, float]:
    usage: Dict[str, float] = {}
    for row in nodes.itertuples(index=False):
        usage[assignment[row.node_id]] = usage.get(assignment[row.node_id], 0.0) + float(row.memory_gb)
    return usage


def _is_memory_feasible(nodes: pd.DataFrame, devices: pd.DataFrame, assignment: Dict[str, str]) -> bool:
    usage = _device_memory_usage(nodes, assignment)
    caps = dict(zip(devices["device_id"], devices["memory_gb"]))
    return all(usage.get(dev, 0.0) <= float(cap) + 1e-9 for dev, cap in caps.items())


def fault_aware_critical_path_assignment(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    devices: pd.DataFrame,
    random_seed: int = 42,
    iterations: int = 180,
) -> Tuple[Dict[str, str], pd.DataFrame]:
    """Search for a reliability-aware cross-device graph placement.

    The method is intentionally lightweight and transparent:
    1. Initialize with the fastest feasible baseline.
    2. Prefer perturbing critical nodes and nodes causing cross-device transfers.
    3. Accept improving moves and occasional non-improving moves early in search.
    4. Return the best assignment and an optimization trace.
    """
    rng = np.random.default_rng(random_seed)
    devices_sorted = devices.copy().sort_values(["failure_prob", "throughput"], ascending=[True, False])
    device_ids = devices_sorted["device_id"].tolist()
    current = fastest_feasible_assignment(nodes, devices)
    current_metrics = evaluate_assignment(nodes, edges, devices, current)
    current_score = _objective(current_metrics)
    best = dict(current)
    best_score = current_score
    best_metrics = current_metrics

    criticality = dict(zip(nodes["node_id"], nodes.get("criticality", pd.Series(1.0, index=nodes.index))))
    node_ids = nodes.sort_values("criticality", ascending=False)["node_id"].tolist()
    trace = []

    for it in range(iterations):
        candidate = dict(current)
        if rng.random() < 0.70:
            weights = np.array([criticality[n] for n in node_ids], dtype=float)
            weights = weights / weights.sum()
            chosen = str(rng.choice(node_ids, p=weights))
        else:
            chosen = str(rng.choice(node_ids))

        old_device = candidate[chosen]
        possible = [d for d in device_ids if d != old_device]
        if not possible:
            continue
        if rng.random() < 0.65:
            # Bias toward reliable and moderately fast devices.
            scores = []
            for d in possible:
                dev = devices[devices["device_id"] == d].iloc[0]
                scores.append(float(dev["throughput"]) / (1.0 + 45.0 * float(dev["failure_prob"])))
            probs = np.asarray(scores) / np.sum(scores)
            new_device = str(rng.choice(possible, p=probs))
        else:
            new_device = str(rng.choice(possible))
        candidate[chosen] = new_device

        if not _is_memory_feasible(nodes, devices, candidate):
            continue

        metrics = evaluate_assignment(nodes, edges, devices, candidate)
        score = _objective(metrics)
        temperature = max(0.05, 1.0 - it / max(iterations, 1))
        accept_probability = np.exp(-(score - current_score) / max(temperature * 35.0, 1e-9)) if score > current_score else 1.0
        if score < current_score or rng.random() < accept_probability:
            current = candidate
            current_score = score
            current_metrics = metrics
        if score < best_score:
            best = dict(candidate)
            best_score = score
            best_metrics = metrics
        trace.append(
            {
                "iteration": it,
                "current_score": float(current_score),
                "best_score": float(best_score),
                "best_latency_ms": float(best_metrics["latency_ms"]),
                "best_risk_weighted_runtime": float(best_metrics["risk_weighted_runtime"]),
            }
        )
    return best, pd.DataFrame(trace)
