"""Tests for the TwoStepPolicy options: terminal="finite" (A1), local_search (A2) and
recompute_every=None (A3), in im_lab/twostep_policy.py.

A1: finite_omega(R) = max(Tmap^min(R,60)(0), 0): R=0 gives 0, R=1 gives w, and the
    Tmap^60(0) value is within gamma^60 * |D| of the index-gap fixed point D.
    Policy level: the number of later rounds R = N - 1 - k, the round-1 weight w of every
    decision, and the "spend nothing" case for calls k >= N.
A2: local search never decreases F, keeps the budget, and returns a set that is at least as
    good as the plain greedy set.
A3: recompute_every=None evaluates the gradient once (at the empty set) and takes the
    candidates in ratio order, skipping those that do not fit.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

import im_lab.twostep_policy as TP
from im_lab.actions import Action
from im_lab.costate_policy import index_gap
from im_lab.mf_bwi_fair import _GraphArrays
from im_lab.twostep_policy import (
    TwoStepPolicy, _gain_and_candidates, finite_omega, first_round_probs, twostep_objective,
)

GAMMA = 0.9
_C, _M = 5.0, 1.0


def _random_digraph(n, p, seed):
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < p:
                G.add_edge(u, v)
    for v in G.nodes():
        G.nodes[v]["group"] = int(v % 2)
    return G


class Fixed(TwoStepPolicy):
    """TwoStepPolicy with posterior means pinned to given values (no learning)."""

    def __init__(self, G, pp, pm, q, **kwargs):
        super().__init__(G, **kwargs)
        self._pp, self._pm, self._q = dict(pp), dict(pm), dict(q)

    def posterior_means(self):
        return dict(self._pp), dict(self._pm), dict(self._q)


def _params(G, seed, beta=0.3):
    rng = np.random.default_rng(seed + 17)
    pp = {e: float(rng.uniform(0.05, 0.5)) for e in G.edges()}
    pm = {e: beta * pp[e] for e in G.edges()}
    q = {v: float(rng.uniform(0.05, 0.4)) for v in G.nodes()}
    return pp, pm, q


def _state(n, seed, k=2):
    rng = np.random.default_rng(seed + 5)
    act = rng.choice(n, size=k, replace=False)
    return {v: (v in set(act.tolist())) for v in range(n)}


def _fixed_instance(seed, n=10, budget=7.0, **kw):
    G = _random_digraph(n, 0.3, seed)
    pp, pm, q = _params(G, seed)
    pol = Fixed(G, pp, pm, q, budget=budget, alpha_fair=1.0, gamma=GAMMA, **kw)
    return G, pol, pp, pm, q


# ------------------------------------------------------------------ A1: finite_omega

def _tmap(z, w, a, b, lam, g=GAMMA):
    return w + np.maximum(g * (1 - b) * z, g * z - lam * _M) - np.maximum(g * a * z, g * z - lam * _C)


def _random_kernels(n, seed):
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.5, 2.0, size=n)
    a = rng.uniform(0.0, 1.0, size=n)
    b = rng.uniform(0.0, 1.0, size=n)
    lam = float(rng.uniform(0.0, 3.0))
    return w, a, b, lam


def test_finite_omega_zero_and_one_step():
    w, a, b, lam = _random_kernels(12, 0)
    assert np.all(finite_omega(w, a, b, lam, GAMMA, _C, _M, 0) == 0.0)
    # Tmap(0) = w exactly, because lam >= 0 and the costs are >= 0
    np.testing.assert_allclose(finite_omega(w, a, b, lam, GAMMA, _C, _M, 1), w, rtol=0, atol=1e-15)


def test_finite_omega_matches_explicit_iteration():
    w, a, b, lam = _random_kernels(12, 1)
    z = np.zeros_like(w)
    for R in range(1, 6):
        z = _tmap(z, w, a, b, lam)
        np.testing.assert_allclose(finite_omega(w, a, b, lam, GAMMA, _C, _M, R), np.maximum(z, 0.0),
                                   rtol=0, atol=1e-12)


def test_finite_omega_large_R_approaches_index_gap():
    w, a, b, lam = _random_kernels(12, 2)
    D = index_gap(w, a, b, lam, GAMMA, _C, _M)
    omega = finite_omega(w, a, b, lam, GAMMA, _C, _M, 10_000)   # capped at 60 applications
    bound = GAMMA ** 60 * np.max(np.abs(D)) + 1e-9
    assert np.max(np.abs(np.maximum(D, 0.0) - omega)) <= bound
    assert np.max(np.abs(np.maximum(D, 0.0) - omega)) < 1e-2 * np.max(np.abs(D))


def test_finite_omega_cap_is_60():
    w, a, b, lam = _random_kernels(8, 3)
    np.testing.assert_array_equal(finite_omega(w, a, b, lam, GAMMA, _C, _M, 61),
                                  finite_omega(w, a, b, lam, GAMMA, _C, _M, 60))


# ------------------------------------------------------------------ A1: counting at policy level

def test_finite_requires_total_rounds():
    G = _random_digraph(6, 0.3, 0)
    with pytest.raises(ValueError):
        TwoStepPolicy(G, budget=5, alpha_fair=1.0, terminal="finite")
    with pytest.raises(ValueError):
        TwoStepPolicy(G, budget=5, alpha_fair=1.0, terminal="bogus")


def test_single_round_campaign_is_greedy_on_round1_weight_only():
    # N = 1: R = 0, so omega = 0 and the only decision is greedy on w (round-1 weight always w)
    G, pol, pp, pm, q = _fixed_instance(3, terminal="finite", total_rounds=1)
    st = _state(10, 3)
    acts = pol.choose_actions(st, np.random.default_rng(0))
    chosen = {v for v, a in acts.items() if a != Action.NONE}
    ga = _GraphArrays(G)
    s = ga.node_vec(st)
    pv, mv, qv = ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)
    w = pol._weights(st)
    sel, spend = pol._run_greedy(ga, s, s > 0.5, np.where(s > 0.5, _M, _C), pv, mv, qv,
                                 w, np.zeros(ga.n))
    assert chosen == {ga.nodes[i] for i in np.nonzero(sel)[0]}
    assert pol.budget_usage_log[-1] == pytest.approx(spend)
    assert spend > 0.0


def test_calls_beyond_total_rounds_spend_nothing():
    G, pol, *_ = _fixed_instance(4, terminal="finite", total_rounds=2)
    st = _state(10, 4)
    rng = np.random.default_rng(0)
    pol.choose_actions(st, rng)
    pol.choose_actions(st, rng)
    acts = pol.choose_actions(st, rng)   # k = 2 >= N
    assert all(a == Action.NONE for a in acts.values())


def test_last_decision_uses_zero_terminal_and_round1_weight_only():
    """Decision k = N-1 (R = 0): omega = 0 and the set is greedy on w alone."""
    N = 3
    G, pol, pp, pm, q = _fixed_instance(5, terminal="finite", total_rounds=N)
    st = _state(10, 5)
    rng = np.random.default_rng(0)
    pol.choose_actions(st, rng)
    pol.choose_actions(st, rng)
    acts = pol.choose_actions(st, rng)
    chosen = {v for v, a in acts.items() if a != Action.NONE}

    ga = _GraphArrays(G)
    s = ga.node_vec(st)
    pv, mv, qv = ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)
    w = pol._weights(st)
    sel, spend = pol._run_greedy(ga, s, s > 0.5, np.where(s > 0.5, _M, _C), pv, mv, qv,
                                 w, np.zeros(ga.n))
    expected = {ga.nodes[i] for i in np.nonzero(sel)[0]}
    assert chosen == expected


def test_first_decision_uses_round1_weight_w_and_omega_R_equals_N_minus_1():
    """Decision 0 (R = N - 1): the round-1 weight is w, as for every decision, and
    omega = Tmap^(N-1)(0)."""
    N = 4
    G, pol, pp, pm, q = _fixed_instance(6, terminal="finite", total_rounds=N)
    st = _state(10, 6)
    rng = np.random.default_rng(0)
    acts = pol.choose_actions(st, rng)
    chosen = {v for v, a in acts.items() if a != Action.NONE}
    ga = _GraphArrays(G)
    s = ga.node_vec(st)
    pv, mv, qv = ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)
    w = pol._weights(st)
    omega = pol._omega_finite(ga, s, w, pv, mv, qv, N - 1)
    sel, _ = pol._run_greedy(ga, s, s > 0.5, np.where(s > 0.5, _M, _C), pv, mv, qv, w, omega)
    assert chosen == {ga.nodes[i] for i in np.nonzero(sel)[0]}


def test_finite_omega_counts_R_equal_N_minus_1_minus_k():
    """Call k uses R = N - 1 - k: the terminal weights of call k equal Tmap^(N-1-k)(0)."""
    N = 5
    G, pol, pp, pm, q = _fixed_instance(7, terminal="finite", total_rounds=N)
    st = _state(10, 7)
    ga = _GraphArrays(G)
    s = ga.node_vec(st)
    pv, mv, qv = ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)
    w = pol._weights(st)
    seen = []
    orig = pol._omega_finite

    def spy(ga_, s_, w_, pv_, mv_, qv_, R):
        seen.append(R)
        return orig(ga_, s_, w_, pv_, mv_, qv_, R)

    pol._omega_finite = spy
    for _ in range(N):
        pol.choose_actions(st, np.random.default_rng(0))
    assert seen == [N - 1 - k for k in range(N)]


# ------------------------------------------------------------------ A2: local search

@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_local_search_never_decreases_F_and_keeps_budget(seed):
    G, pol_g, pp, pm, q = _fixed_instance(seed, n=12, budget=8.0)
    _, pol_l, *_ = _fixed_instance(seed, n=12, budget=8.0, local_search=True)
    st = _state(12, seed)
    ga = _GraphArrays(G)
    s = ga.node_vec(st)
    pv, mv, qv = ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)
    w = pol_g._weights(st)
    omega = pol_g._omega(ga, s, w, pv, mv, qv)
    cost = np.where(s > 0.5, _M, _C)
    sel_g, spend_g = pol_g._run_greedy(ga, s, s > 0.5, cost, pv, mv, qv, w, omega)
    sel_l, spend_l = pol_l._run_greedy(ga, s, s > 0.5, cost, pv, mv, qv, w, omega)
    F_g = pol_g._objective(ga, s, sel_g, pv, mv, qv, w, omega)
    F_l = pol_l._objective(ga, s, sel_l, pv, mv, qv, w, omega)
    assert F_l >= F_g - 1e-12
    assert spend_l <= 8.0 + 1e-9
    assert abs(float(cost[sel_l].sum()) - spend_l) < 1e-9


def test_local_search_policy_respects_budget_and_action_types():
    G, pol, *_ = _fixed_instance(9, n=12, budget=8.0, local_search=True)
    st = _state(12, 9)
    rng = np.random.default_rng(0)
    for _ in range(3):
        acts = pol.choose_actions(st, rng)
        spend = sum(_C if a == Action.CONVERT else _M for a in acts.values() if a != Action.NONE)
        assert spend <= 8.0 + 1e-9
        for v, a in acts.items():
            if a == Action.MAINTAIN:
                assert st[v]
            if a == Action.CONVERT:
                assert not st[v]


def test_local_search_step_readds_removed_node_on_small_instances():
    """Diagnostic, not a claim about all instances: on these random instances the refill after
    removing the smallest-(loss/cost) node re-adds that same node, so the search returns the
    greedy set unchanged (see the probe reported in the pilot notes). The test pins that the
    local search is never worse than greedy on the sweep, and that the step itself keeps the
    refilled set feasible."""
    for seed in range(12):
        G, pol_g, pp, pm, q = _fixed_instance(seed, n=14, budget=8.0)
        _, pol_l, *_ = _fixed_instance(seed, n=14, budget=8.0, local_search=True)
        st = _state(14, seed, k=2)
        ga = _GraphArrays(G)
        s = ga.node_vec(st)
        pv, mv, qv = ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)
        w = pol_g._weights(st)
        omega = pol_g._omega(ga, s, w, pv, mv, qv)
        cost = np.where(s > 0.5, _M, _C)
        sel_g, _ = pol_g._run_greedy(ga, s, s > 0.5, cost, pv, mv, qv, w, omega)
        sel_l, spend_l = pol_l._run_greedy(ga, s, s > 0.5, cost, pv, mv, qv, w, omega)
        F_g = pol_g._objective(ga, s, sel_g, pv, mv, qv, w, omega)
        F_l = pol_l._objective(ga, s, sel_l, pv, mv, qv, w, omega)
        assert F_l >= F_g - 1e-12
        assert spend_l <= 8.0 + 1e-9


# ------------------------------------------------------------------ A3: static ranking

def test_static_ranking_uses_one_gradient_evaluation_and_ratio_order(monkeypatch):
    G, pol, pp, pm, q = _fixed_instance(11, n=10, budget=7.0, recompute_every=None)
    st = _state(10, 11)
    ga = _GraphArrays(G)
    s = ga.node_vec(st)
    pv, mv, qv = ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)
    w = pol._weights(st)
    omega = pol._omega(ga, s, w, pv, mv, qv)
    cost = np.where(s > 0.5, _M, _C)

    calls = {"n": 0}
    orig = TP._gain_and_candidates

    def counting(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    monkeypatch.setattr(TP, "_gain_and_candidates", counting)
    sel, spend = pol._run_greedy(ga, s, s > 0.5, cost, pv, mv, qv, w, omega)
    assert calls["n"] == 1

    gain0 = orig(ga, s, np.zeros(ga.n, dtype=bool), pv, mv, qv, w, omega, GAMMA)
    expected = np.zeros(ga.n, dtype=bool)
    spend_e = 0.0
    cand = np.nonzero((gain0 > 0.0))[0]
    for i in cand[np.argsort(-(gain0[cand] / cost[cand]), kind="stable")].tolist():
        if spend_e + cost[i] <= 7.0 + 1e-9:
            expected[i] = True
            spend_e += float(cost[i])
    np.testing.assert_array_equal(sel, expected)
    assert spend == spend_e <= 7.0 + 1e-9


def test_static_policy_runs_and_respects_budget():
    G, pol, *_ = _fixed_instance(12, n=12, budget=9.0, recompute_every=None)
    st = _state(12, 12)
    acts = pol.choose_actions(st, np.random.default_rng(0))
    assert pol.budget_usage_log[-1] <= 9.0 + 1e-9
    assert all(v in G.nodes for v in acts)
