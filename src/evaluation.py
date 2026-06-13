"""Evaluation metrics for graph placement assignments."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .preprocessing import predecessor_map, topological_order


def _op_affinity(op_type: str, device_kind: str, device_id: str) -> float:
    """Return abstract operator-device affinity multiplier."""
    if op_type == "embedding_lookup" and device_id == "accel_embedding":
        return 1.95
    if op_type in {"feature_cross", "attention_pooling"} and device_id == "accel_embedding":
        return 1.30
    if op_type in {"projection", "ranking_mlp"} and device_kind == "GPU":
        return 1.22
    if op_type in {"calibration", "post_filter", "normalization"} and device_kind == "CPU":
        return 1.18
    return 1.0


def _lookups(nodes: pd.DataFrame, devices: pd.DataFrame):
    node_lookup = {row.node_id: row for row in nodes.itertuples(index=False)}
    dev_lookup = {row.device_id: row for row in devices.itertuples(index=False)}
    return node_lookup, dev_lookup


def evaluate_assignment(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    devices: pd.DataFrame,
    assignment: Dict[str, str],
    sla_ms: float = 160.0,
) -> Dict[str, float]:
    """Evaluate latency, transfer, energy, memory, and reliability metrics."""
    node_lookup, dev_lookup = _lookups(nodes, devices)
    edge_lookup: Dict[Tuple[str, str], float] = {}
    for edge in edges.itertuples(index=False):
        edge_lookup[(edge.src, edge.dst)] = float(edge.tensor_mb)

    preds = predecessor_map(nodes, edges)
    finish_times: Dict[str, float] = {}
    transfer_total = 0.0
    compute_total = 0.0
    energy_total = 0.0
    risk_weighted_runtime = 0.0

    for node_id in topological_order(nodes):
        node = node_lookup[node_id]
        dev = dev_lookup[assignment[node_id]]
        ready_time = 0.0
        for pred in preds[node_id]:
            pred_dev = assignment[pred]
            transfer = 0.0
            if pred_dev != assignment[node_id]:
                src_dev = dev_lookup[pred_dev]
                tensor_mb = edge_lookup[(pred, node_id)]
                effective_bandwidth = 900.0 * min(float(src_dev.bandwidth_factor), float(dev.bandwidth_factor))
                transfer = 1000.0 * tensor_mb / effective_bandwidth
            transfer_total += transfer
            ready_time = max(ready_time, finish_times[pred] + transfer)
        affinity = _op_affinity(str(node.op_type), str(dev.kind), str(dev.device_id))
        compute_ms = 2.3 * float(node.compute_units) / (float(dev.throughput) * affinity)
        compute_total += compute_ms
        energy_total += float(node.compute_units) * float(dev.energy_per_compute)
        risk_weighted_runtime += compute_ms * float(dev.failure_prob) * float(getattr(node, "criticality", 1.0))
        finish_times[node_id] = ready_time + compute_ms

    memory_by_device = {d: 0.0 for d in devices["device_id"]}
    for node in nodes.itertuples(index=False):
        memory_by_device[assignment[node.node_id]] += float(node.memory_gb)
    memory_penalty = 0.0
    for dev in devices.itertuples(index=False):
        excess = max(0.0, memory_by_device[dev.device_id] - float(dev.memory_gb))
        memory_penalty += excess * 80.0

    graph_latency = max(finish_times.values()) + memory_penalty
    device_loads = np.array(list(memory_by_device.values()), dtype=float)
    load_imbalance = float(device_loads.std()) if len(device_loads) else 0.0
    sla_violation = float(graph_latency > sla_ms)

    return {
        "latency_ms": float(graph_latency),
        "compute_ms_sum": float(compute_total),
        "transfer_ms_sum": float(transfer_total),
        "energy_units": float(energy_total),
        "risk_weighted_runtime": float(risk_weighted_runtime),
        "memory_penalty": float(memory_penalty),
        "load_imbalance": load_imbalance,
        "sla_violation": sla_violation,
    }


def compare_methods(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate graph-level results by method."""
    grouped = results.groupby("method").agg(
        mean_latency_ms=("latency_ms", "mean"),
        p95_latency_ms=("latency_ms", lambda x: float(np.percentile(x, 95))),
        mean_transfer_ms=("transfer_ms_sum", "mean"),
        mean_energy_units=("energy_units", "mean"),
        mean_risk_weighted_runtime=("risk_weighted_runtime", "mean"),
        sla_violation_rate=("sla_violation", "mean"),
        mean_load_imbalance=("load_imbalance", "mean"),
    )
    return grouped.reset_index()
