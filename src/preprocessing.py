"""Preprocessing utilities for graph scheduling experiments."""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def split_graphs(nodes: pd.DataFrame, edges: pd.DataFrame) -> Iterable[Tuple[int, pd.DataFrame, pd.DataFrame]]:
    """Yield node and edge tables for each graph."""
    for graph_id in sorted(nodes["graph_id"].unique()):
        g_nodes = nodes[nodes["graph_id"] == graph_id].copy().sort_values("topo_index")
        g_edges = edges[edges["graph_id"] == graph_id].copy()
        yield int(graph_id), g_nodes, g_edges


def predecessor_map(nodes: pd.DataFrame, edges: pd.DataFrame) -> Dict[str, List[str]]:
    """Return predecessors for every node."""
    preds = {node: [] for node in nodes["node_id"]}
    for row in edges.itertuples(index=False):
        preds[row.dst].append(row.src)
    return preds


def successor_map(nodes: pd.DataFrame, edges: pd.DataFrame) -> Dict[str, List[str]]:
    """Return successors for every node."""
    succs = {node: [] for node in nodes["node_id"]}
    for row in edges.itertuples(index=False):
        succs[row.src].append(row.dst)
    return succs


def compute_criticality(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Estimate node criticality from downstream reach and compute intensity.

    The score is intentionally lightweight. It rewards high-compute nodes that lie
    on many downstream paths, because bad placement of such nodes can amplify
    graph-level latency and failure impact.
    """
    nodes = nodes.copy().sort_values("topo_index")
    succs = successor_map(nodes, edges)
    downstream_count: Dict[str, int] = {}
    for node_id in reversed(nodes["node_id"].tolist()):
        total = 0
        for child in succs[node_id]:
            total += 1 + downstream_count.get(child, 0)
        downstream_count[node_id] = total

    raw = []
    for row in nodes.itertuples(index=False):
        raw.append(float(row.compute_units) * (1.0 + np.log1p(downstream_count[row.node_id])))
    raw_arr = np.asarray(raw, dtype=float)
    if raw_arr.max() == raw_arr.min():
        scaled = np.ones_like(raw_arr)
    else:
        scaled = (raw_arr - raw_arr.min()) / (raw_arr.max() - raw_arr.min())
    nodes["criticality"] = 0.2 + 0.8 * scaled
    return nodes


def topological_order(nodes: pd.DataFrame) -> List[str]:
    """Return the existing topological node order."""
    return nodes.sort_values("topo_index")["node_id"].tolist()
