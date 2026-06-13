# HeteroGraph Inference Fault Guard

## Project overview

`hetero_graph_inference_fault_guard` is a lightweight Python research prototype for **fault-aware cross-accelerator placement of recommender-system inference graphs**. It studies a narrow but practical problem: how to assign operators in a recommendation inference graph to heterogeneous accelerators when devices differ in speed, energy cost, memory capacity, interconnect bandwidth, and transient failure probability.

The repository compares a simple baseline scheduler against an improved topology-aware and reliability-calibrated placement method. It uses synthetic but realistic graph data and runs on a normal laptop in a few minutes.

This is a research prototype, not a production scheduler.

## Research problem

Large-scale recommender-system inference often consists of a directed operator graph: embedding lookup, feature interaction, compression, dense projection, ranking, and post-processing. In heterogeneous environments, different subgraphs may run on GPU-like, custom accelerator-like, or CPU-like resources. A naive fastest-device placement can create bottlenecks, overload memory, increase cross-device transfer time, or concentrate computation on less reliable devices.

The research question is:

> Can a lightweight graph-aware scheduler reduce tail latency and failure-adjusted runtime risk for recommender inference DAGs by jointly considering operator criticality, device reliability, memory capacity, and transfer overhead?

## Why the topic matters

Efficient and reliable recommender inference is important for digital services, commerce, cloud infrastructure, public information systems, and mission-critical AI deployment. As AI workloads become more heterogeneous, better placement methods can reduce latency, energy use, hardware waste, and service instability. This prototype focuses on a specific technical problem rather than a broad platform.

## Repository structure

```text
hetero_graph_inference_fault_guard/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
git clone <your-repo-url>
cd hetero_graph_inference_fault_guard
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

The experiment generates multiple synthetic recommender inference DAGs. Each graph contains operators with compute cost, memory demand, output tensor size, and a criticality score. The synthetic accelerator pool contains heterogeneous devices with different throughput, memory capacity, bandwidth profile, energy coefficient, and failure probability.

Two scheduling methods are evaluated:

1. **Baseline: Fastest Feasible Device**
   - Assigns each operator to the feasible device with the lowest isolated compute time.
   - Ignores global graph transfer cost and failure concentration.

2. **Improved model: Fault-Aware Critical-Path Placement**
   - Starts from a feasibility-aware assignment.
   - Computes operator criticality from graph topology and workload attributes.
   - Uses local search to minimize a multi-objective cost combining mean latency, p95 latency proxy, transfer overhead, memory penalty, energy use, and failure-adjusted runtime risk.
   - Penalizes placing many critical operators on a high-failure or near-capacity device.

## Example output

After running the experiment, the following files are written to `outputs/`:

```text
metrics_summary.csv
assignment_summary.csv
synthetic_nodes.csv
synthetic_edges.csv
latency_comparison.png
risk_comparison.png
energy_comparison.png
transfer_comparison.png
```

Typical console output:

```text
Generated 24 synthetic inference graphs.
Baseline mean latency: ... ms
Improved mean latency: ... ms
Latency reduction: ... %
Risk-weighted runtime reduction: ... %
Saved outputs to outputs/
```

Actual numbers depend on the random seed and experiment configuration.

## Limitations

This prototype uses synthetic data and an abstract cost model. It does not execute real kernels, integrate with a production compiler, or measure physical accelerator telemetry. The goal is to make the scheduling idea reproducible and testable in a small environment.

## Future work

Future versions could integrate real model traces, runtime telemetry, online adaptation, hardware-specific kernel profiles, and a larger family of graph partitioning methods.

## Disclaimer

This repository is a research prototype intended to demonstrate a reproducible technical approach. It does not claim production deployment, commercial adoption, or measured performance on real accelerator clusters.
