"""Baseline scheduler implementations."""
from __future__ import annotations

from typing import Dict

import pandas as pd


def fastest_feasible_assignment(nodes: pd.DataFrame, devices: pd.DataFrame) -> Dict[str, str]:
    """Assign each node to the device with the lowest isolated compute time.

    This baseline respects individual memory feasibility but does not optimize
    transfer cost, tail latency, or reliability.
    """
    assignment: Dict[str, str] = {}
    memory_used = {row.device_id: 0.0 for row in devices.itertuples(index=False)}
    device_lookup = {row.device_id: row for row in devices.itertuples(index=False)}
    sorted_devices = devices.sort_values("throughput", ascending=False)

    for node in nodes.sort_values("topo_index").itertuples(index=False):
        placed = False
        for dev in sorted_devices.itertuples(index=False):
            if memory_used[dev.device_id] + float(node.memory_gb) <= float(dev.memory_gb):
                assignment[node.node_id] = dev.device_id
                memory_used[dev.device_id] += float(node.memory_gb)
                placed = True
                break
        if not placed:
            # Fall back to largest memory device and let evaluation record penalty.
            largest = max(device_lookup.values(), key=lambda d: d.memory_gb)
            assignment[node.node_id] = largest.device_id
            memory_used[largest.device_id] += float(node.memory_gb)
    return assignment
