"""Run the complete fault-aware cross-accelerator scheduling experiment."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import fastest_feasible_assignment
from src.data_generator import GeneratorConfig, generate_dataset
from src.evaluation import compare_methods, evaluate_assignment
from src.model import fault_aware_critical_path_assignment
from src.preprocessing import compute_criticality, split_graphs
from src.visualization import save_all_charts


def assignment_rows(graph_id: int, method: str, assignment: dict[str, str]) -> list[dict[str, str | int]]:
    return [
        {"graph_id": graph_id, "method": method, "node_id": node_id, "device_id": device_id}
        for node_id, device_id in assignment.items()
    ]


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    config = GeneratorConfig(n_graphs=24, min_nodes=18, max_nodes=34, random_seed=73)
    nodes, edges, devices = generate_dataset(config)
    nodes.to_csv(output_dir / "synthetic_nodes.csv", index=False)
    edges.to_csv(output_dir / "synthetic_edges.csv", index=False)
    devices.to_csv(output_dir / "synthetic_devices.csv", index=False)

    result_rows = []
    assignment_records = []
    all_traces = []

    for graph_id, g_nodes, g_edges in split_graphs(nodes, edges):
        g_nodes = compute_criticality(g_nodes, g_edges)

        base_assign = fastest_feasible_assignment(g_nodes, devices)
        base_metrics = evaluate_assignment(g_nodes, g_edges, devices, base_assign)
        base_metrics.update({"graph_id": graph_id, "method": "baseline_fastest_feasible"})
        result_rows.append(base_metrics)
        assignment_records.extend(assignment_rows(graph_id, "baseline_fastest_feasible", base_assign))

        improved_assign, trace = fault_aware_critical_path_assignment(
            g_nodes, g_edges, devices, random_seed=1000 + graph_id, iterations=190
        )
        improved_metrics = evaluate_assignment(g_nodes, g_edges, devices, improved_assign)
        improved_metrics.update({"graph_id": graph_id, "method": "fault_aware_critical_path"})
        result_rows.append(improved_metrics)
        assignment_records.extend(assignment_rows(graph_id, "fault_aware_critical_path", improved_assign))
        trace["graph_id"] = graph_id
        all_traces.append(trace)

    results = pd.DataFrame(result_rows)
    summary = compare_methods(results)
    assignments = pd.DataFrame(assignment_records)
    trace_df = pd.concat(all_traces, ignore_index=True) if all_traces else pd.DataFrame()

    results.to_csv(output_dir / "graph_level_results.csv", index=False)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    assignments.to_csv(output_dir / "assignment_summary.csv", index=False)
    trace_df.to_csv(output_dir / "optimization_history.csv", index=False)
    save_all_charts(summary, trace_df[trace_df["graph_id"] == 0] if not trace_df.empty else trace_df, output_dir)

    baseline = summary[summary["method"] == "baseline_fastest_feasible"].iloc[0]
    improved = summary[summary["method"] == "fault_aware_critical_path"].iloc[0]
    latency_reduction = 100.0 * (baseline["mean_latency_ms"] - improved["mean_latency_ms"]) / baseline["mean_latency_ms"]
    risk_reduction = 100.0 * (baseline["mean_risk_weighted_runtime"] - improved["mean_risk_weighted_runtime"]) / baseline["mean_risk_weighted_runtime"]

    print(f"Generated {config.n_graphs} synthetic inference graphs.")
    print(f"Baseline mean latency: {baseline['mean_latency_ms']:.2f} ms")
    print(f"Improved mean latency: {improved['mean_latency_ms']:.2f} ms")
    print(f"Latency reduction: {latency_reduction:.2f} %")
    print(f"Risk-weighted runtime reduction: {risk_reduction:.2f} %")
    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
