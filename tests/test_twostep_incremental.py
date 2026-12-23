"""Tests for the incremental greedy of im_lab/twostep_policy.py (TwoStepPolicy(incremental=True)).

(a) On random instances (digraphs of 20-200 nodes with hubs, beta in {0, 0.3, 0.7}, random states,
    budgets 5-60, terminal none / index_gap / finite, select ratio / gain / best2) the incremental
    path returns the same action set as the existing full-recompute path. If the sets differ, the
    test requires that the two selections have |F difference| < 1e-9 (an exact floating-point tie)
    and counts the case in TIE_CASES.
(b) The gradient maintained by the incremental pass equals twostep_grad at the final round-1 vector
    to 1e-9 for every unselected node, and the final x1 equals first_round_probs.
(c) The CSR layouts are built once per policy object, and only when incremental=True.
(d) The multiplicative update of A and J falls back to a from-scratch product when a factor is
    degenerate (pp = 1 makes a numerator 0); the fallback is exercised by the instances above.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from im_lab import twostep_policy as tp
from im_lab.actions import Action
from im_lab.costate_policy import _C_COST, _M_COST
from im_lab.mf_bwi_fair import _GraphArrays
from im_lab.twostep_policy import (
    TwoStepPolicy, _adjacency, _incremental_greedy, first_round_probs, twostep_grad,
)

GAMMA = 0.9
N_SEEDS = 12
TERMINALS = ("none", "index_gap", "finite")
SELECTS = ("ratio", "gain", "best2")
BETAS = (0.0, 0.3, 0.7)
TIE_CASES: list = []          # (terminal, select, beta, seed, |dF|) for action sets that differ
FALLBACK_COUNT = {"n": 0}     # calls of _node_prod_in in the direct greedy tests


class Pinned(TwoStepPolicy):
    """TwoStepPolicy with posterior means pinned to given dictionaries (no learning)."""

    def __init__(self, G, pp, pm, q, **kwargs):
        super().__init__(G, **kwargs)
        self._pp, self._pm, self._q = dict(pp), dict(pm), dict(q)

    def posterior_means(self):
        return dict(self._pp), dict(self._pm), dict(self._q)


def _hub_instance(seed):
    """Random digraph on 20-200 nodes with a few hubs, pinned parameters and a random state.
    Some edges have pp = 1 (degenerate factors) and some q = 0."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 201))
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    p_edge = min(0.5, 4.0 / n)
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < p_edge:
                G.add_edge(u, v)
    for h in rng.choice(n, size=int(rng.integers(1, 4)), replace=False).tolist():
        reach = rng.choice(n, size=max(2, n // 3), replace=False).tolist()
        for v in reach:
            if v != h:
                G.add_edge(h, v)
                if rng.random() < 0.5:
                    G.add_edge(v, h)
    for v in G.nodes():
        G.nodes[v]["group"] = int(v % 3)
    return G, rng


def _params(G, rng, beta):
    pp, pm = {}, {}
    for e in G.edges():
        p = 1.0 if rng.random() < 0.05 else float(rng.uniform(0.02, 0.8))
        pp[e] = p
        pm[e] = beta * float(rng.uniform(0.0, 1.0))
    q = {v: (0.0 if rng.random() < 0.1 else float(rng.uniform(0.0, 0.6))) for v in G.nodes()}
    state = {v: bool(rng.random() < 0.3) for v in G.nodes()}
    return pp, pm, q, state


def _actions_set(actions):
    return {v: a for v, a in actions.items()}


def _selected_mask(policy, actions):
    return np.array([actions[v] != Action.NONE for v in policy.nodes])


def _F_of(policy, state, selected, terminal):
    """Exact F of a set under the policy's own weights and terminal weights (round 1 = state)."""
    ga = policy._ga
    p_plus, p_minus, q_hat = policy.posterior_means()
    pp, pm, qv = ga.edge_vec(p_plus), ga.edge_vec(p_minus), ga.node_vec(q_hat)
    s = ga.node_vec(state)
    w = policy._weights(state)
    if terminal == "none":
        omega = w.copy()
    elif terminal == "index_gap":
        omega = policy._omega(ga, s, w, pp, pm, qv)
    else:
        omega = policy._omega_finite(ga, s, w, pp, pm, qv, policy.total_rounds - 1)
    return policy._objective(ga, s, selected, pp, pm, qv, w, omega)


@pytest.mark.parametrize("select", SELECTS)
@pytest.mark.parametrize("terminal", TERMINALS)
@pytest.mark.parametrize("beta", BETAS)
def test_incremental_same_actions(terminal, select, beta):
    """12 random instances per (terminal, select, beta): 27 configurations, 324 instances."""
    for seed in range(N_SEEDS):
        G, rng = _hub_instance(1000 * seed + int(10 * beta) + 7 * TERMINALS.index(terminal)
                               + 3 * SELECTS.index(select))
        pp, pm, q, state = _params(G, rng, beta)
        kwargs = dict(budget=int(rng.integers(5, 61)), alpha_fair=float(rng.choice([0.0, 1.0])),
                      terminal=terminal, select=select, gamma=GAMMA, recompute_every=1)
        if terminal == "finite":
            kwargs["total_rounds"] = int(rng.integers(2, 12))
        full = Pinned(G, pp, pm, q, incremental=False, **kwargs)
        inc = Pinned(G, pp, pm, q, incremental=True, **kwargs)
        acts_full = full.choose_actions(state)
        acts_inc = inc.choose_actions(state)
        assert set(acts_full) == set(acts_inc)
        if acts_full != acts_inc:
            sel_f = _selected_mask(full, acts_full)
            sel_i = _selected_mask(inc, acts_inc)
            dF = abs(_F_of(full, state, sel_f, terminal) - _F_of(full, state, sel_i, terminal))
            TIE_CASES.append((terminal, select, beta, seed, dF))
            assert dF < 1e-9, f"action sets differ with |dF|={dF:.3e} (terminal={terminal}, select={select}, beta={beta}, seed={seed})"
        if acts_full == acts_inc:
            assert full.budget_usage_log[-1] == inc.budget_usage_log[-1]


def _count_fallbacks(monkeypatch):
    real = tp._node_prod_in

    def counted(*args, **kwargs):
        FALLBACK_COUNT["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(tp, "_node_prod_in", counted)


@pytest.mark.parametrize("mode", ("ratio", "gain"))
def test_maintained_gradient_matches_full(mode, monkeypatch):
    """At the end of an incremental pass, the maintained gradient equals twostep_grad at the final
    x1 (1e-9) for every unselected node, and x1 equals first_round_probs of the final set."""
    _count_fallbacks(monkeypatch)
    for seed in range(60):
        G, rng = _hub_instance(5000 + seed)
        pp_p, pm_p, q_p, _state = _params(G, rng, float(rng.choice(BETAS)))
        pol = Pinned(G, pp_p, pm_p, q_p, budget=10, alpha_fair=0.0, gamma=GAMMA)
        ga = pol._ga
        pp_d, pm_d, q_d = pol.posterior_means()
        pp, pm, qv = ga.edge_vec(pp_d), ga.edge_vec(pm_d), ga.node_vec(q_d)
        s = ga.node_vec({v: bool(rng.random() < 0.3) for v in G.nodes()})
        w = rng.uniform(0.1, 1.0, size=ga.n)
        omega = w * rng.uniform(0.0, 1.0, size=ga.n)
        cost = np.where(s > 0.5, _M_COST, _C_COST)
        adj = _adjacency(ga)
        budget = float(rng.integers(5, 61))
        start = np.zeros(ga.n, dtype=bool)
        if seed % 2:   # also start from a non-empty set (the convert-then-fill use)
            start[rng.choice(ga.n, size=min(3, ga.n), replace=False)] = True
        spend0 = float(np.sum(cost[start]))
        if spend0 > budget:          # a starting set must itself fit the budget
            start[:] = False
            spend0 = 0.0
        sel, spend, g, x1 = _incremental_greedy(adj, ga, s, start, spend0, budget, cost, None, mode,
                                                pp, pm, qv, w, omega, GAMMA)
        x1_full = first_round_probs(ga, s, sel, pp, pm, qv)
        assert np.array_equal(x1, x1_full) or np.max(np.abs(x1 - x1_full)) < 1e-12
        g_full = twostep_grad(ga, s, x1_full, pp, pm, qv, w, omega, GAMMA)
        free = ~sel
        if free.any():
            assert np.max(np.abs(g[free] - g_full[free])) < 1e-9
        assert spend <= budget + 1e-9
    assert FALLBACK_COUNT["n"] > 0, "the from-scratch fallback was never exercised"


def test_csr_built_once_and_only_when_incremental(monkeypatch):
    G, rng = _hub_instance(42)
    pp, pm, q, state = _params(G, rng, 0.3)
    calls = {"n": 0}
    real = tp._adjacency

    def counted(ga):
        calls["n"] += 1
        return real(ga)

    monkeypatch.setattr(tp, "_adjacency", counted)
    plain = Pinned(G, pp, pm, q, budget=20, alpha_fair=0.0, terminal="none", select="best2")
    assert plain.incremental is False and plain._adj is None
    assert calls["n"] == 0
    inc = Pinned(G, pp, pm, q, budget=20, alpha_fair=0.0, terminal="none", select="best2",
                 incremental=True)
    assert calls["n"] == 1
    inc.choose_actions(state)
    inc.choose_actions(state)
    assert calls["n"] == 1, "CSR layouts must not be rebuilt per call"


def test_tie_report():
    """Runs after the instance test (module order). Reports how many instance pairs had different
    action sets; each such pair must be an exact tie with |dF| < 1e-9 (asserted above)."""
    print(f"\nTIE_CASES={len(TIE_CASES)} fallback_calls={FALLBACK_COUNT['n']}")
    for case in TIE_CASES:
        print("  differing pair:", case)
    assert all(dF < 1e-9 for *_rest, dF in TIE_CASES)
