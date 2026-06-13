"""Synthetic recommender inference graph and accelerator generator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic experiment generation."""

    n_graphs: int = 24
    min_nodes: int = 18
    max_nodes: int = 34
    random_seed: int = 42


OP_TYPES = [
    "embedding_lookup",
    "feature_cross",
    "normalization",
    "projection",
    "attention_pooling",
    "ranking_mlp",
    "calibration",
    "post_filter",
]


def generate_devices(seed: int = 42) -> pd.DataFrame:
    """Create a small heterogeneous accelerator pool.

    The values are abstract units designed for reproducible algorithm testing.
    They should not be interpreted as measurements from real hardware.
    """
    _ = np.random.default_rng(seed)
    records = [
        {
            "device_id": "cpu_general",
            "kind": "CPU",
            "throughput": 0.85,
            "memory_gb": 32.0,
            "energy_per_compute": 1.15,
            "failure_prob": 0.004,
            "bandwidth_factor": 0.70,
        },
        {
            "device_id": "gpu_dense",
            "kind": "GPU",
            "throughput": 3.30,
            "memory_gb": 24.0,
            "energy_per_compute": 0.72,
            "failure_prob": 0.012,
            "bandwidth_factor": 1.20,
        },
        {
            "device_id": "accel_embedding",
            "kind": "CUSTOM_ACCEL",
            "throughput": 2.45,
            "memory_gb": 16.0,
            "energy_per_compute": 0.55,
            "failure_prob": 0.018,
            "bandwidth_factor": 1.45,
        },
        {
            "device_id": "gpu_reserve",
            "kind": "GPU",
            "throughput": 2.70,
            "memory_gb": 20.0,
            "energy_per_compute": 0.80,
            "failure_prob": 0.007,
            "bandwidth_factor": 1.05,
        },
    ]
    return pd.DataFrame(records)


def _sample_op(rng: np.random.Generator, index: int, n_nodes: int) -> str:
    if index < max(2, n_nodes // 6):
        return "embedding_lookup"
    if index > int(n_nodes * 0.72):
        return rng.choice(["ranking_mlp", "calibration", "post_filter"], p=[0.55, 0.25, 0.20])
    return str(rng.choice(OP_TYPES[:-1]))


def generate_single_graph(graph_id: int, n_nodes: int, rng: np.random.Generator) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate one directed acyclic graph of recommender inference operators."""
    nodes: List[Dict[str, float | str | int]] = []
    for i in range(n_nodes):
        op_type = _sample_op(rng, i, n_nodes)
        if op_type == "embedding_lookup":
            compute = rng.uniform(12, 28)
            memory = rng.uniform(1.2, 3.6)
            output = rng.uniform(4.0, 12.0)
        elif op_type in {"attention_pooling", "feature_cross"}:
            compute = rng.uniform(18, 42)
            memory = rng.uniform(0.8, 2.2)
            output = rng.uniform(2.0, 7.0)
        elif op_type == "ranking_mlp":
            compute = rng.uniform(28, 60)
            memory = rng.uniform(0.6, 1.6)
            output = rng.uniform(0.4, 1.5)
        else:
            compute = rng.uniform(6, 24)
            memory = rng.uniform(0.2, 1.2)
            output = rng.uniform(0.2, 3.0)
        nodes.append(
            {
                "graph_id": graph_id,
                "node_id": f"g{graph_id}_n{i}",
                "topo_index": i,
                "op_type": op_type,
                "compute_units": round(float(compute), 4),
                "memory_gb": round(float(memory), 4),
                "output_mb": round(float(output), 4),
            }
        )

    edges: List[Dict[str, float | str | int]] = []
    for dst in range(1, n_nodes):
        parent_count = int(rng.integers(1, min(4, dst) + 1))
        possible = np.arange(max(0, dst - 8), dst)
        parents = rng.choice(possible, size=min(parent_count, len(possible)), replace=False)
        for src in parents:
            tensor_mb = float(nodes[int(src)]["output_mb"]) * rng.uniform(0.60, 1.25)
            edges.append(
                {
                    "graph_id": graph_id,
                    "src": f"g{graph_id}_n{int(src)}",
                    "dst": f"g{graph_id}_n{dst}",
                    "tensor_mb": round(tensor_mb, 4),
                }
            )
    return pd.DataFrame(nodes), pd.DataFrame(edges)


def generate_dataset(config: GeneratorConfig = GeneratorConfig()) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate synthetic graphs, edges, and device profiles."""
    rng = np.random.default_rng(config.random_seed)
    all_nodes: List[pd.DataFrame] = []
    all_edges: List[pd.DataFrame] = []
    for graph_id in range(config.n_graphs):
        n_nodes = int(rng.integers(config.min_nodes, config.max_nodes + 1))
        nodes, edges = generate_single_graph(graph_id, n_nodes, rng)
        all_nodes.append(nodes)
        all_edges.append(edges)
    return pd.concat(all_nodes, ignore_index=True), pd.concat(all_edges, ignore_index=True), generate_devices(config.random_seed)
