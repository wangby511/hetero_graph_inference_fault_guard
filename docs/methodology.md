# Methodology

## Research objective

This prototype studies a focused scheduling question for recommender-system inference: how to place a directed graph of inference operators across heterogeneous accelerators when latency, memory, data transfer, energy, and reliability all matter.

The objective is not to build a full production runtime. The objective is to create a reproducible technical experiment that tests whether a graph-aware and reliability-aware placement method can outperform a simple fastest-device baseline under a transparent cost model.

## Synthetic inference graph

Each generated graph represents an abstract recommender inference DAG. Nodes correspond to operators such as:

- embedding lookup
- feature crossing
- normalization
- projection
- attention pooling
- ranking MLP
- calibration
- post-filtering

Each node has:

- compute units
- memory demand
- output tensor size
- topological position
- estimated criticality score

Edges represent tensor dependencies between operators and include an approximate tensor transfer size.

## Accelerator model

The synthetic hardware pool includes CPU-like, GPU-like, and custom-accelerator-like devices. Each device has:

- throughput
- memory capacity
- energy-per-compute coefficient
- transient failure probability
- bandwidth factor

These values are abstract modeling parameters. They are not presented as real measurements.

## Baseline method

The baseline method is `fastest_feasible_assignment`.

For each node in topological order, it chooses the feasible device with the highest throughput. It only checks local memory feasibility and does not account for graph-level transfer cost, tail latency, device reliability, or critical-path concentration.

This baseline is intentionally simple because it represents a common first-order scheduling heuristic.

## Improved method

The improved method is `fault_aware_critical_path_assignment`.

It uses a lightweight local-search strategy:

1. Start from the fastest-feasible assignment.
2. Compute node criticality from downstream reachability and compute intensity.
3. Prefer perturbations on high-criticality nodes.
4. Bias candidate device moves toward reliable and sufficiently fast devices.
5. Evaluate each candidate with a multi-objective cost.
6. Accept improving moves and occasional non-improving moves early in the search.
7. Return the assignment with the lowest objective score.

The objective combines:

- graph latency
- transfer overhead
- energy proxy
- risk-weighted runtime
- memory penalty
- load imbalance

## Evaluation metrics

The experiment reports:

- mean latency
- p95 latency
- mean transfer overhead
- mean energy proxy
- mean risk-weighted runtime
- SLA violation rate
- mean load imbalance

The most important metrics are latency and risk-weighted runtime because they capture the main tradeoff between fast inference and robust service behavior.

## Reproducibility

The experiment uses fixed random seeds. Running:

```bash
python experiments/run_experiment.py
```

regenerates the synthetic data, assignments, metrics, and plots.

## Operator-device affinity

The evaluator includes a small abstract affinity model: embedding-heavy operators are better matched to the custom accelerator, dense ranking and projection operators are better matched to GPU-like devices, and lightweight calibration/post-filtering can be efficient on CPU-like resources. The baseline does not explicitly reason about this affinity, while the improved method can discover better assignments through objective-based search.
