"""Visualization helpers for experiment outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def bar_metric(summary: pd.DataFrame, metric: str, output_path: Path, title: str) -> None:
    """Save a simple bar chart for a metric grouped by method."""
    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(111)
    ax.bar(summary["method"], summary[metric])
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.set_xlabel("Method")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def line_trace(trace: pd.DataFrame, output_path: Path) -> None:
    """Save optimization trace chart."""
    if trace.empty:
        return
    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(111)
    ax.plot(trace["iteration"], trace["best_score"])
    ax.set_title("Optimization Trace")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best objective score")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_all_charts(summary: pd.DataFrame, trace: pd.DataFrame, output_dir: Path) -> None:
    """Save all standard experiment charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bar_metric(summary, "mean_latency_ms", output_dir / "latency_comparison.png", "Mean Latency")
    bar_metric(summary, "p95_latency_ms", output_dir / "p95_latency_comparison.png", "P95 Latency")
    bar_metric(summary, "mean_risk_weighted_runtime", output_dir / "risk_comparison.png", "Risk-Weighted Runtime")
    bar_metric(summary, "mean_energy_units", output_dir / "energy_comparison.png", "Energy Proxy")
    bar_metric(summary, "mean_transfer_ms", output_dir / "transfer_comparison.png", "Transfer Overhead")
    line_trace(trace, output_dir / "optimization_trace.png")
