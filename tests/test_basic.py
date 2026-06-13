from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import fastest_feasible_assignment
from src.data_generator import GeneratorConfig, generate_dataset
from src.evaluation import evaluate_assignment
from src.model import fault_aware_critical_path_assignment
from src.preprocessing import compute_criticality, split_graphs


def test_data_generation_shapes():
    nodes, edges, devices = generate_dataset(GeneratorConfig(n_graphs=2, min_nodes=8, max_nodes=10, random_seed=7))
    assert not nodes.empty
    assert not edges.empty
    assert len(devices) >= 2
    assert {"node_id", "compute_units", "memory_gb"}.issubset(nodes.columns)


def test_baseline_assignment_covers_all_nodes():
    nodes, edges, devices = generate_dataset(GeneratorConfig(n_graphs=1, min_nodes=8, max_nodes=8, random_seed=3))
    _, g_nodes, g_edges = next(split_graphs(nodes, edges))
    g_nodes = compute_criticality(g_nodes, g_edges)
    assignment = fastest_feasible_assignment(g_nodes, devices)
    assert set(assignment.keys()) == set(g_nodes["node_id"])


def test_evaluation_returns_positive_latency():
    nodes, edges, devices = generate_dataset(GeneratorConfig(n_graphs=1, min_nodes=8, max_nodes=8, random_seed=4))
    _, g_nodes, g_edges = next(split_graphs(nodes, edges))
    g_nodes = compute_criticality(g_nodes, g_edges)
    assignment = fastest_feasible_assignment(g_nodes, devices)
    metrics = evaluate_assignment(g_nodes, g_edges, devices, assignment)
    assert metrics["latency_ms"] > 0
    assert metrics["energy_units"] > 0


def test_improved_model_runs():
    nodes, edges, devices = generate_dataset(GeneratorConfig(n_graphs=1, min_nodes=8, max_nodes=10, random_seed=5))
    _, g_nodes, g_edges = next(split_graphs(nodes, edges))
    g_nodes = compute_criticality(g_nodes, g_edges)
    assignment, trace = fault_aware_critical_path_assignment(g_nodes, g_edges, devices, random_seed=8, iterations=20)
    assert set(assignment.keys()) == set(g_nodes["node_id"])
    assert not trace.empty
