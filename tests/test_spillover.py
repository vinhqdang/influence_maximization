"""Tests for the optional first-order spillover correction in MFBWIFair.

(a) spillover=0.0 reproduces the default policy exactly (actions and trajectory).
(b) Delta[v,j] matches a hand-computed value on a 3-node example, and matches a
    brute-force enumeration of the one-round layered dynamics on random graphs.
(c) The budget invariant still holds with spillover=1.0.
"""

from __future__ import annotations

import itertools

import networkx as nx
import numpy as np

from im_lab import graphs
from im_lab.mf_bwi_fair import (
    MFBWIFair,
    _spillover_deltas,
    _spillover_weights,
    run_mf_bwi_fair,
    spillover_deltas,
)


def _brute_active_prob(G, j, state, pp, pm, q):
    """Exact P(j active next round) from the layered one-round dynamics, by
    enumerating every trial outcome (recovery trial of j if active; positive and
    backfire trial of each active in-neighbour). Independent of the closed forms."""
    trials = []  # (probability of success, kind, source)
    if state[j]:
        trials.append((q[j], "rec", None))
    for u in G.predecessors(j):
        if state[u]:
            trials.append((pp[(u, j)], "pos", u))
            trials.append((pm[(u, j)], "back", u))
    total = 0.0
    for outcome in itertools.product([True, False], repeat=len(trials)):
        prob = 1.0
        pos = False
        recovered = False
        backfire = False
        for (p, kind, _u), succ in zip(trials, outcome):
            prob *= p if succ else (1.0 - p)
            if kind == "pos" and succ:
                pos = True
            if kind == "back" and succ:
                backfire = True
            if kind == "rec" and succ:
                recovered = True
        if state[j]:
            nxt = (not (recovered or backfire)) or pos
        else:
            nxt = pos
        if nxt:
            total += prob
    return total


def _brute_delta(G, v, j, state, pp, pm, q):
    on = dict(state)
    off = dict(state)
    on[v] = True
    off[v] = False
    return _brute_active_prob(G, j, on, pp, pm, q) - _brute_active_prob(G, j, off, pp, pm, q)


def test_spillover_zero_reproduces_default_exactly():
    G = graphs.erdos_renyi_graph(40, 0.1, num_groups=2, seed=1)
    graphs.assign_true_parameters(G, p_plus_range=(0.05, 0.2), q_range=(0.05, 0.2), seed=2)
    kwargs = dict(G=G, true_beta=0.3, T=12, budget=6.0, alpha_fair=0.0, seed=7)

    default = run_mf_bwi_fair(**kwargs)
    explicit = run_mf_bwi_fair(**kwargs, spillover=0.0)

    assert explicit["trajectory"] == default["trajectory"]
    assert explicit["actions_history"] == default["actions_history"]
    assert explicit["budget_usage_log"] == default["budget_usage_log"]
    assert explicit["lambda_star_log"] == default["lambda_star_log"]


def test_hand_computed_delta_three_node_example():
    # v -> j and u -> j; u is the one other in-neighbour of j.
    G = nx.DiGraph()
    G.add_edges_from([("v", "j"), ("u", "j")])
    pp = {("v", "j"): 0.3, ("u", "j"): 0.4}
    pm = {("v", "j"): 0.2, ("u", "j"): 0.5}
    q = {"v": 0.1, "u": 0.1, "j": 0.1}

    # Case s_j = 0, s_u = 1: Delta = pp[v,j] * (1 - pp[u,j]) = 0.3 * 0.6 = 0.18.
    state0 = {"v": False, "u": True, "j": False}
    d0 = spillover_deltas(G, state0, pp, pm, q)
    assert abs(d0[("v", "j")] - 0.18) < 1e-12
    assert abs(d0[("v", "j")] - _brute_delta(G, "v", "j", state0, pp, pm, q)) < 1e-12

    # Case s_j = 1, s_u = 1:
    #   A' = 1 - 0.4 = 0.6, D' = 1 - 0.5 = 0.5, (1-q) D' = 0.45
    #   stay(v active)   = 1 - (1 - 0.45*(1-0.2)) * 0.6 * (1-0.3) = 0.7312
    #   stay(v inactive) = 1 - (1 - 0.45) * 0.6                    = 0.67
    #   Delta = 0.0612
    state1 = {"v": False, "u": True, "j": True}
    d1 = spillover_deltas(G, state1, pp, pm, q)
    assert abs(d1[("v", "j")] - 0.0612) < 1e-12
    assert abs(d1[("v", "j")] - _brute_delta(G, "v", "j", state1, pp, pm, q)) < 1e-12


def test_delta_can_be_negative_in_backfire_dominated_regime():
    G = nx.DiGraph()
    G.add_edges_from([("v", "j")])
    pp = {("v", "j"): 0.05}
    pm = {("v", "j"): 0.9}
    q = {"v": 0.0, "j": 0.0}
    state = {"v": False, "j": True}
    d = spillover_deltas(G, state, pp, pm, q)[("v", "j")]
    assert d < 0.0
    assert abs(d - _brute_delta(G, "v", "j", {"v": False, "j": True}, pp, pm, q)) < 1e-12


def test_vectorized_deltas_match_brute_force_on_random_graphs():
    rng = np.random.default_rng(11)
    for trial in range(6):
        G = graphs.erdos_renyi_graph(9, 0.35, num_groups=2, seed=100 + trial)
        # Keep in-degrees small so the brute-force enumeration stays cheap.
        for j in list(G.nodes()):
            preds = list(G.predecessors(j))
            for u in preds[4:]:
                G.remove_edge(u, j)
        pp = {e: float(rng.uniform(0.02, 0.9)) for e in G.edges()}
        pm = {e: float(rng.uniform(0.0, 0.9)) for e in G.edges()}
        q = {v: float(rng.uniform(0.0, 0.6)) for v in G.nodes()}
        state = {v: bool(rng.integers(2)) for v in G.nodes()}
        deltas = spillover_deltas(G, state, pp, pm, q)
        for (v, j), d in deltas.items():
            brute = _brute_delta(G, v, j, state, pp, pm, q)
            assert abs(d - brute) < 1e-10, (trial, v, j, d, brute)


def test_spillover_weights_aggregate_over_out_neighbours():
    # Path-like example: v -> j1, v -> j2; j1 and j2 each have no other in-neighbour.
    G = nx.DiGraph()
    G.add_edges_from([("v", "j1"), ("v", "j2")])
    nodes = list(G.nodes())
    pp = {("v", "j1"): 0.3, ("v", "j2"): 0.2}
    pm = {("v", "j1"): 0.1, ("v", "j2"): 0.1}
    q = {v: 0.0 for v in nodes}
    state = {"v": True, "j1": False, "j2": True}
    w = {"v": 1.0, "j1": 2.0, "j2": 3.0}
    from im_lab.mf_bwi_fair import _GraphArrays

    ga = _GraphArrays(G)
    s = ga.node_vec(state)
    w_arr = ga.node_vec(w)
    ppv, pmv, qv = ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)
    gamma, c = 0.9, 0.5
    w_eff = _spillover_weights(ga, w_arr, s, ppv, pmv, qv, gamma, c)
    # j1 (s=0): Delta = pp = 0.3 ; j2 (s=1): Delta = stay(on) - stay(off) with no other in-nbrs.
    d_j2 = _brute_delta(G, "v", "j2", state, pp, pm, q)
    expected_v = max(0.0, 1.0 + c * gamma * (2.0 * 0.3 + 3.0 * d_j2))
    assert abs(w_eff[ga.index["v"]] - expected_v) < 1e-12
    # Nodes with no out-arcs keep their weight.
    assert abs(w_eff[ga.index["j1"]] - 2.0) < 1e-12
    assert abs(w_eff[ga.index["j2"]] - 3.0) < 1e-12


def test_budget_invariant_holds_with_spillover_one():
    G = graphs.erdos_renyi_graph(60, 0.08, num_groups=3, seed=5)
    graphs.assign_true_parameters(G, p_plus_range=(0.05, 0.25), q_range=(0.05, 0.2), seed=6)
    budget = 7.0
    result = run_mf_bwi_fair(G, true_beta=0.5, T=25, budget=budget, alpha_fair=0.0, seed=9, spillover=1.0)
    usage = result["budget_usage_log"]
    assert len(usage) == 25
    assert all(u <= budget + 1e-9 for u in usage)
    assert max(usage) > 0.0
    for spend in result["group_spend_log"]:
        assert sum(spend.values()) <= budget + 1e-9


def test_spillover_constructor_stores_value_and_rejects_non_finite():
    import pytest

    G = graphs.erdos_renyi_graph(10, 0.3, num_groups=2, seed=21)
    assert MFBWIFair(G, budget=5.0, alpha_fair=0.0).spillover == 0.0
    assert MFBWIFair(G, budget=5.0, alpha_fair=0.0, spillover=2.0).spillover == 2.0
    with pytest.raises(ValueError):
        MFBWIFair(G, budget=5.0, alpha_fair=0.0, spillover=float("nan"))


def test_positive_mode_clips_negative_delta_to_zero():
    G = nx.DiGraph()
    G.add_edges_from([("v", "j")])
    pp = {("v", "j"): 0.05}
    pm = {("v", "j"): 0.9}
    q = {"v": 0.0, "j": 0.0}
    state = {"v": False, "j": True}
    exact = spillover_deltas(G, state, pp, pm, q, mode="exact")[("v", "j")]
    positive = spillover_deltas(G, state, pp, pm, q, mode="positive")[("v", "j")]
    assert exact < 0.0
    assert positive == 0.0

    # On a random graph, positive mode is exactly max(0, exact) arc by arc,
    # and leaves the positive (s_j = 0) deltas untouched.
    rng = np.random.default_rng(3)
    H = graphs.erdos_renyi_graph(9, 0.35, num_groups=2, seed=300)
    pp2 = {e: float(rng.uniform(0.02, 0.9)) for e in H.edges()}
    pm2 = {e: float(rng.uniform(0.0, 0.9)) for e in H.edges()}
    q2 = {v: float(rng.uniform(0.0, 0.6)) for v in H.nodes()}
    st = {v: bool(rng.integers(2)) for v in H.nodes()}
    ex = spillover_deltas(H, st, pp2, pm2, q2, mode="exact")
    po = spillover_deltas(H, st, pp2, pm2, q2, mode="positive")
    for e in ex:
        assert abs(po[e] - max(0.0, ex[e])) < 1e-15
        assert po[e] >= 0.0


def test_degree_mode_is_state_independent_and_equals_pp():
    G = nx.DiGraph()
    G.add_edges_from([("v", "j"), ("u", "j")])
    pp = {("v", "j"): 0.3, ("u", "j"): 0.4}
    pm = {("v", "j"): 0.2, ("u", "j"): 0.5}
    q = {"v": 0.1, "u": 0.1, "j": 0.1}
    for state in (
        {"v": False, "u": True, "j": False},
        {"v": False, "u": True, "j": True},
        {"v": True, "u": False, "j": True},
    ):
        d = spillover_deltas(G, state, pp, pm, q, mode="degree")
        assert abs(d[("v", "j")] - 0.3) < 1e-15
        assert abs(d[("u", "j")] - 0.4) < 1e-15


def test_degree_mode_weights_use_posterior_positive_probability():
    G = nx.DiGraph()
    G.add_edges_from([("v", "j1"), ("v", "j2")])
    nodes = list(G.nodes())
    pp = {("v", "j1"): 0.3, ("v", "j2"): 0.2}
    pm = {("v", "j1"): 0.1, ("v", "j2"): 0.1}
    q = {v: 0.0 for v in nodes}
    state = {"v": True, "j1": False, "j2": True}
    w = {"v": 1.0, "j1": 2.0, "j2": 3.0}
    from im_lab.mf_bwi_fair import _GraphArrays

    ga = _GraphArrays(G)
    gamma, c = 0.9, 0.5
    w_eff = _spillover_weights(
        ga, ga.node_vec(w), ga.node_vec(state), ga.edge_vec(pp), ga.edge_vec(pm),
        ga.node_vec(q), gamma, c, mode="degree",
    )
    expected_v = max(0.0, 1.0 + c * gamma * (2.0 * 0.3 + 3.0 * 0.2))
    assert abs(w_eff[ga.index["v"]] - expected_v) < 1e-12


def test_default_spillover_mode_is_exact_and_invalid_mode_rejected():
    import pytest

    G = graphs.erdos_renyi_graph(40, 0.1, num_groups=2, seed=1)
    graphs.assign_true_parameters(G, p_plus_range=(0.05, 0.2), q_range=(0.05, 0.2), seed=2)
    assert MFBWIFair(G, budget=5.0, alpha_fair=0.0).spillover_mode == "exact"
    kwargs = dict(G=G, true_beta=0.5, T=10, budget=6.0, alpha_fair=0.0, seed=4, spillover=1.0)
    default = run_mf_bwi_fair(**kwargs)
    explicit = run_mf_bwi_fair(**kwargs, spillover_mode="exact")
    assert explicit["trajectory"] == default["trajectory"]
    assert explicit["actions_history"] == default["actions_history"]
    with pytest.raises(ValueError):
        MFBWIFair(G, budget=5.0, alpha_fair=0.0, spillover=1.0, spillover_mode="bogus")
