"""Checks that the vectorized uncontrolled simulator in
experiments/run_structural_dynamics.py agrees in distribution with the reference
im_lab.simulator.simulate under empty action dicts (all nodes NONE).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np

from im_lab.simulator import simulate

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "run_structural_dynamics", REPO / "experiments" / "run_structural_dynamics.py"
)
rsd = importlib.util.module_from_spec(_spec)
sys.modules["run_structural_dynamics"] = rsd
_spec.loader.exec_module(rsd)

N = 40
P = 0.2
Q = 0.1
BETA = 0.5
T = 10
N_RUNS = 2000
N_ACTIVE0 = 10


def _graph():
    G = nx.gnp_random_graph(N, 0.15, seed=7, directed=True)
    assert G.number_of_edges() > 100
    return G


def test_vectorized_matches_reference_mean_at_round_10():
    G = _graph()
    src, dst = rsd.arc_arrays(G)
    p_arc = np.full(src.shape[0], P)
    q_node = np.full(N, Q)
    active0 = np.zeros(N, dtype=bool)
    active0[:N_ACTIVE0] = True

    p_plus = {(u, v): P for u, v in G.edges()}
    q = {v: Q for v in G.nodes()}
    init = {v: bool(active0[v]) for v in G.nodes()}
    empty_actions = [{} for _ in range(T)]

    ref_vals = np.empty(N_RUNS)
    for i in range(N_RUNS):
        rng = np.random.default_rng(10_000 + i)
        traj, _ = simulate(G, init, p_plus, q, BETA, empty_actions, rng)
        ref_vals[i] = sum(traj[T].values()) / N

    vec_vals = np.empty(N_RUNS)
    for i in range(N_RUNS):
        rng = np.random.default_rng(20_000 + i)
        frac, _, _ = rsd.simulate_uncontrolled(
            src, dst, N, p_arc, q_node, BETA, active0, T, rng, record_from=T + 1
        )
        vec_vals[i] = frac[T]

    m_ref, m_vec = ref_vals.mean(), vec_vals.mean()
    se_ref = ref_vals.std(ddof=1) / math.sqrt(N_RUNS)
    se_vec = vec_vals.std(ddof=1) / math.sqrt(N_RUNS)
    se_comb = math.sqrt(se_ref**2 + se_vec**2)
    assert abs(m_ref - m_vec) <= 4 * se_comb, (m_ref, m_vec, se_comb)


def test_deactivation_frequency_at_m0_equals_q():
    G = _graph()
    src, dst = rsd.arc_arrays(G)
    p_arc = np.full(src.shape[0], P)
    q_node = np.full(N, Q)
    active0 = np.zeros(N, dtype=bool)
    active0[:N_ACTIVE0] = True

    total_active = 0
    total_deact = 0
    for i in range(N_RUNS):
        rng = np.random.default_rng(30_000 + i)
        _, anr, dea = rsd.simulate_uncontrolled(
            src, dst, N, p_arc, q_node, BETA, active0, T, rng, record_from=1
        )
        total_active += int(anr[0])
        total_deact += int(dea[0])

    assert total_active > 1000
    freq = total_deact / total_active
    se = math.sqrt(Q * (1 - Q) / total_active)
    assert abs(freq - Q) <= 4 * se, (freq, Q, se)
