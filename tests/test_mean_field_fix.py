"""Regression tests for the corrected mean-field one-step map (rescue path), the
transient field, and the MFBWIFair configuration options.

The simulator (im_lab/simulator.py) rescues an active node from natural
deactivation when an active in-neighbour's positive trial succeeds in the same
round. The mean-field map must include that path; these tests pin it down.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from im_lab import graphs
from im_lab.actions import Action
from im_lab.mf_bwi_fair import (
    MFBWIFair,
    field_transition_probs,
    mean_field_beliefs,
    run_mf_bwi_fair,
    transient_field,
)
from im_lab.simulator import simulate_step


def _old_one_step(G, state, pp, pm, q):
    """The OLD (buggy) one-step formula, which drops the rescue path:
    m_v (1-q_v) D_v + (1-m_v)(1-A_v). Kept only to document the bug."""
    out = {}
    for v in G.nodes():
        A = 1.0
        D = 1.0
        for u in G.predecessors(v):
            A *= 1.0 - pp[(u, v)] * float(state[u])
            D *= 1.0 - pm[(u, v)] * float(state[u])
        mv = float(state[v])
        out[v] = mv * (1.0 - q[v]) * D + (1.0 - mv) * (1.0 - A)
    return out


def test_counterexample_active_node_is_rescued():
    """u -> v, both active, positive trial u->v always succeeds, v recovers
    w.p. 1 naturally. The simulator keeps v active w.p. 1 (rescue), so p10_v must be
    exactly 0 and the stationary belief m_v must converge to 1."""
    G = nx.DiGraph()
    G.add_edge("u", "v")
    state = {"u": True, "v": True}
    pp = {("u", "v"): 1.0}
    pm = {("u", "v"): 0.3}
    q = {"u": 0.0, "v": 1.0}

    _p01, p10 = field_transition_probs(G, {"u": 1.0, "v": 1.0}, pp, pm, q)
    assert p10["v"] == 0.0

    m = mean_field_beliefs(G, state, pp, pm, q)
    assert abs(m["v"] - 1.0) < 1e-6


def test_one_step_map_matches_monte_carlo_on_deterministic_states():
    """With 0/1 neighbour states, the corrected one-step map must equal the true
    one-step activation probability of every node. Compared against a Monte Carlo
    estimate from simulate_step with all actions NONE."""
    rng = np.random.default_rng(12345)
    G = nx.gnm_random_graph(8, 16, seed=12345, directed=True)
    nodes = list(G.nodes())
    pp = {e: float(rng.uniform(0.1, 0.9)) for e in G.edges()}
    q = {v: float(rng.uniform(0.0, 0.5)) for v in nodes}
    beta = 0.4
    pm = {e: beta * pp[e] for e in G.edges()}
    state = {v: bool(rng.integers(0, 2)) for v in nodes}

    # Sanity: the case the bug affects must actually occur in this instance.
    affected = [
        v for v in nodes
        if state[v] and any(state[u] for u in G.predecessors(v))
    ]
    assert affected, "test instance has no active node with an active in-neighbour"

    f_one_step = mean_field_beliefs(G, state, pp, pm, q, max_iter=1)

    n_samples = 40000
    mc_rng = np.random.default_rng(999)
    actions = {v: Action.NONE for v in nodes}
    counts = {v: 0 for v in nodes}
    for _ in range(n_samples):
        new_state, _obs = simulate_step(G, state, pp, q, beta, actions, mc_rng)
        for v in nodes:
            counts[v] += int(new_state[v])
    mc = {v: counts[v] / n_samples for v in nodes}

    max_err = max(abs(f_one_step[v] - mc[v]) for v in nodes)
    assert max_err < 0.02, f"corrected one-step map disagrees with MC: max err {max_err:.4f}"

    # The OLD formula must visibly disagree on at least one affected active node
    # (documents the bug this fixes).
    old = _old_one_step(G, state, pp, pm, q)
    old_gap = max(abs(old[v] - mc[v]) for v in affected)
    assert old_gap > 0.05, f"old formula unexpectedly matched MC (gap {old_gap:.4f})"


def test_transient_field_keeps_upstream_activity_on_dag():
    """Chain a -> b -> c, all q=0.5, p_plus=0.8, p_minus=0, a active, b and c inactive.
    The stationary field drives m_a to 0 (a has no in-neighbours and recovers), so
    p01_b vanishes. The transient field starts from the observed state and keeps
    p01_b clearly positive."""
    G = nx.DiGraph()
    G.add_edges_from([("a", "b"), ("b", "c")])
    pp = {("a", "b"): 0.8, ("b", "c"): 0.8}
    pm = {e: 0.0 for e in pp}
    q = {v: 0.5 for v in "abc"}
    state = {"a": True, "b": False, "c": False}

    m_stat = mean_field_beliefs(G, state, pp, pm, q)
    assert m_stat["a"] < 1e-3
    p01_stat, _ = field_transition_probs(G, m_stat, pp, pm, q)
    assert p01_stat["b"] < 1e-3

    field = transient_field(G, state, pp, pm, q, gamma=0.9)
    assert field["a"] > 0.05
    p01_tr, _ = field_transition_probs(G, field, pp, pm, q)
    assert p01_tr["b"] > 0.04


def test_policy_rejects_invalid_field_mode_and_welfare():
    G = graphs.erdos_renyi_graph(10, 0.3, num_groups=2, seed=1)
    graphs.assign_true_parameters(G, seed=1)
    with pytest.raises(ValueError):
        MFBWIFair(G, budget=5.0, alpha_fair=0.0, field_mode="bogus")
    with pytest.raises(ValueError):
        MFBWIFair(G, budget=5.0, alpha_fair=0.0, welfare="bogus")


@pytest.mark.parametrize("field_mode", ["transient", "stationary", "current"])
def test_run_end_to_end_each_field_mode_respects_budget(field_mode):
    G = graphs.erdos_renyi_graph(20, 0.2, num_groups=2, seed=3)
    graphs.assign_true_parameters(G, seed=3)
    budget = 7.0
    T = 6
    result = run_mf_bwi_fair(
        G, true_beta=0.2, T=T, budget=budget, alpha_fair=0.0, seed=3, field_mode=field_mode,
    )
    assert len(result["budget_usage_log"]) == T
    for spend in result["budget_usage_log"]:
        assert spend <= budget + 1e-9


def test_run_end_to_end_without_leftover_fill_respects_budget():
    G = graphs.erdos_renyi_graph(20, 0.2, num_groups=2, seed=4)
    graphs.assign_true_parameters(G, seed=4)
    budget = 7.0
    T = 6
    result = run_mf_bwi_fair(
        G, true_beta=0.2, T=T, budget=budget, alpha_fair=0.0, seed=4, fill_leftover=False,
    )
    assert len(result["budget_usage_log"]) == T
    for spend in result["budget_usage_log"]:
        assert spend <= budget + 1e-9
