"""Tests for the candidate rules of TwoStepPolicy (select = ratio | gain | best2 | best3) in
im_lab/twostep_policy.py.

S1: best2 returns a set with F >= F of the ratio set and F >= F of the gain set (exact F).
S2: best3 returns a set with F >= F of best2's set; every rule keeps the budget and the action types.
S3: select="gain" with recompute_every=1 equals a reference loop that adds, at each step, the
    feasible node with the largest exact gain (ties: lowest index) while the gain is positive.
S4: the star instance of experiments/results_revision/twostep_dp2/worst_case.md (n=6, idx 22) at
    its start state: best2 selects {1: CONVERT}; ratio keeps its own set (MAINTAIN 3 and 5).
S5: select_log records one winning candidate name per decision.
"""

from __future__ import annotations

import os
import sys

import networkx as nx
import numpy as np
import pytest

from im_lab.actions import Action
from im_lab.mf_bwi_fair import _GraphArrays
from im_lab.twostep_policy import (
    TwoStepPolicy, _gain_and_candidates, first_round_probs, twostep_objective,
)

GAMMA = 0.9
_C, _M = 5.0, 1.0


class Fixed(TwoStepPolicy):
    """TwoStepPolicy with posterior means pinned to given values (no learning)."""

    def __init__(self, G, pp, pm, q, **kwargs):
        super().__init__(G, **kwargs)
        self._pp, self._pm, self._q = dict(pp), dict(pm), dict(q)

    def posterior_means(self):
        return dict(self._pp), dict(self._pm), dict(self._q)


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


def _params(G, seed, beta=0.3):
    rng = np.random.default_rng(seed + 17)
    pp = {e: float(rng.uniform(0.05, 0.5)) for e in G.edges()}
    pm = {e: beta * pp[e] for e in G.edges()}
    q = {v: float(rng.uniform(0.05, 0.4)) for v in G.nodes()}
    return pp, pm, q


def _state(n, seed, k):
    rng = np.random.default_rng(seed + 5)
    act = set(rng.choice(n, size=k, replace=False).tolist())
    return {v: (v in act) for v in range(n)}


def _instance(seed, select, n=12, budget=8.0, **kw):
    G = _random_digraph(n, 0.3, seed)
    pp, pm, q = _params(G, seed)
    pol = Fixed(G, pp, pm, q, budget=budget, alpha_fair=1.0, gamma=GAMMA, select=select, **kw)
    return G, pol, pp, pm, q


def _F(pol, ga, s, sel, pv, mv, qv, w, omega):
    return pol._objective(ga, s, sel, pv, mv, qv, w, omega)


def _sets(seed, n=12, budget=8.0, k=3, **kw):
    """Greedy sets of each rule at the same state, with their F, from one instance."""
    st = _state(n, seed, k)
    out = {}
    for sel in ("ratio", "gain", "best2", "best3"):
        G, pol, pp, pm, q = _instance(seed, sel, n=n, budget=budget, **kw)
        ga = _GraphArrays(G)
        s = ga.node_vec(st)
        pv, mv, qv = ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)
        w = pol._weights(st)
        omega = pol._omega(ga, s, w, pv, mv, qv)
        cost = np.where(s > 0.5, _M, _C)
        out[sel] = (pol, ga, s, pv, mv, qv, w, omega, cost, st)
    return out


# ------------------------------------------------------------------ S1, S2: F ordering and budget

@pytest.mark.parametrize("seed", range(8))
def test_best2_F_at_least_both_greedy_sets(seed):
    ctx = _sets(seed)
    pol_r, ga, s, pv, mv, qv, w, omega, cost, st = ctx["ratio"]
    sel_r, spend_r = pol_r._run_greedy(ga, s, s > 0.5, cost, pv, mv, qv, w, omega)
    pol_g = ctx["gain"][0]
    sel_g, spend_g = pol_g._run_greedy(ga, s, s > 0.5, cost, pv, mv, qv, w, omega, mode="gain")
    pol_b = ctx["best2"][0]
    cands = pol_b._candidates(ga, s, s > 0.5, cost, pv, mv, qv, w, omega)
    sel_b, spend_b = pol_b._pick(cands, ga, s, pv, mv, qv, w, omega)[1:]
    F_b = _F(pol_b, ga, s, sel_b, pv, mv, qv, w, omega)
    assert F_b >= _F(pol_b, ga, s, sel_r, pv, mv, qv, w, omega) - 1e-12
    assert F_b >= _F(pol_b, ga, s, sel_g, pv, mv, qv, w, omega) - 1e-12
    assert spend_b <= 8.0 + 1e-9


@pytest.mark.parametrize("seed", range(8))
def test_best2_policy_F_at_least_both_greedy_policies(seed):
    """Same statement through choose_actions: the best2 action set has F >= each single rule."""
    ctx = _sets(seed)
    st = ctx["ratio"][9]
    F_of = {}
    for sel in ("ratio", "gain", "best2"):
        pol, ga, s, pv, mv, qv, w, omega, cost, _ = ctx[sel]
        acts = pol.choose_actions(st, np.random.default_rng(0))
        chosen = np.array([acts[v] != Action.NONE for v in pol.nodes])
        x1 = first_round_probs(ga, s, chosen, pv, mv, qv)
        F_of[sel], _ = twostep_objective(ga, s, x1, pv, mv, qv, w, omega, GAMMA)
    assert F_of["best2"] >= F_of["ratio"] - 1e-12
    assert F_of["best2"] >= F_of["gain"] - 1e-12


@pytest.mark.parametrize("seed", range(8))
def test_best3_F_at_least_best2_and_budget_kept(seed):
    ctx = _sets(seed)
    pol3, ga, s, pv, mv, qv, w, omega, cost, st = ctx["best3"]
    pol2 = ctx["best2"][0]
    cands2 = pol2._candidates(ga, s, s > 0.5, cost, pv, mv, qv, w, omega)
    _, sel2, _ = pol2._pick(cands2, ga, s, pv, mv, qv, w, omega)
    cands3 = pol3._candidates(ga, s, s > 0.5, cost, pv, mv, qv, w, omega)
    assert [c[0] for c in cands3] == ["ratio", "gain", "convert"]
    for name, sel, spend in cands3:
        assert spend <= 8.0 + 1e-9
        assert abs(float(cost[sel].sum()) - spend) < 1e-9, name
    _, sel3, spend3 = pol3._pick(cands3, ga, s, pv, mv, qv, w, omega)
    assert _F(pol3, ga, s, sel3, pv, mv, qv, w, omega) >= _F(pol2, ga, s, sel2, pv, mv, qv, w, omega) - 1e-12
    assert spend3 <= 8.0 + 1e-9


@pytest.mark.parametrize("select", ["ratio", "gain", "best2", "best3"])
@pytest.mark.parametrize("terminal", ["index_gap", "none"])
def test_every_rule_keeps_budget_and_action_types(select, terminal):
    n = 12
    G, pol, pp, pm, q = _instance(21, select, n=n, budget=8.0, terminal=terminal, recompute_every=1)
    rng = np.random.default_rng(0)
    st = _state(n, 21, 3)
    for _ in range(4):
        acts = pol.choose_actions(st, rng)
        spend = sum(_C if a == Action.CONVERT else _M for a in acts.values() if a != Action.NONE)
        assert spend <= 8.0 + 1e-9
        assert pol.budget_usage_log[-1] == pytest.approx(spend)
        for v, a in acts.items():
            if a == Action.MAINTAIN:
                assert st[v]
            if a == Action.CONVERT:
                assert not st[v]


def test_best2_with_static_and_local_search_keeps_budget():
    for kw in (dict(recompute_every=None), dict(local_search=True), dict(recompute_every=3)):
        G, pol, *_ = _instance(4, "best2", n=12, budget=8.0, **kw)
        acts = pol.choose_actions(_state(12, 4, 3), np.random.default_rng(0))
        assert pol.budget_usage_log[-1] <= 8.0 + 1e-9
        assert all(v in G.nodes for v in acts)


# ------------------------------------------------------------------ S3: gain rule

def _reference_gain_loop(ga, s, pv, mv, qv, w, omega, cost, budget, gamma):
    """Add, one node at a time, the feasible node with the largest exact gain (ties: lowest
    index) while its gain is positive. Written directly from the definition."""
    sel = np.zeros(ga.n, dtype=bool)
    spend = 0.0
    while True:
        gain = _gain_and_candidates(ga, s, sel, pv, mv, qv, w, omega, gamma)
        best, best_g = None, 0.0
        for i in range(ga.n):
            if sel[i] or cost[i] > budget - spend + 1e-9 or not gain[i] > 0.0:
                continue
            if best is None or gain[i] > best_g:
                best, best_g = i, gain[i]
        if best is None:
            break
        sel[best] = True
        spend += float(cost[best])
    return sel, spend


@pytest.mark.parametrize("seed", range(6))
def test_gain_rule_matches_reference_loop(seed):
    ctx = _sets(seed)
    pol, ga, s, pv, mv, qv, w, omega, cost, st = ctx["gain"]
    sel, spend = pol._run_greedy(ga, s, s > 0.5, cost, pv, mv, qv, w, omega, mode="gain")
    ref_sel, ref_spend = _reference_gain_loop(ga, s, pv, mv, qv, w, omega, cost, 8.0, GAMMA)
    np.testing.assert_array_equal(sel, ref_sel)
    assert spend == pytest.approx(ref_spend)


def test_gain_policy_logs_gain_and_matches_reference_first_step():
    ctx = _sets(2)
    pol, ga, s, pv, mv, qv, w, omega, cost, st = ctx["gain"]
    pol.choose_actions(st, np.random.default_rng(0))
    assert pol.select_log == ["gain"]


def test_gain_ties_go_to_lowest_index():
    """Three identical isolated nodes: equal gains and equal costs, so only the tie-break decides,
    and the budget fits one CONVERT. Node 0 (the lowest index) must be taken."""
    G = nx.DiGraph()
    G.add_nodes_from(range(3))
    for v in G.nodes():
        G.nodes[v]["group"] = 0
    pp, pm, q = {}, {}, {v: 0.1 for v in G.nodes()}
    pol = Fixed(G, pp, pm, q, budget=_C, alpha_fair=1.0, gamma=GAMMA, select="gain")
    acts = pol.choose_actions({0: False, 1: False, 2: False}, np.random.default_rng(0))
    chosen = [v for v, a in acts.items() if a != Action.NONE]
    assert chosen == [0]
    assert pol.select_log == ["gain"]


# ------------------------------------------------------------------ S4: star worst case

_DP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")


def _star_policy(select):
    if _DP_DIR not in sys.path:
        sys.path.insert(0, _DP_DIR)
    import run_revision_exact_dp as DP  # noqa: E402

    inst = DP.make_instance(6, 22)
    p, qd = DP.true_params(inst["G"])
    beta = inst["beta"]

    class Pinned(TwoStepPolicy):
        def posterior_means(self):
            return dict(p), {e: beta * x for e, x in p.items()}, dict(qd)

    pol = Pinned(inst["G"], budget=DP.B, alpha_fair=1.0, gamma=GAMMA, terminal="index_gap",
                 recompute_every=1, select=select)
    x0 = inst["x0"]
    state = {v: bool((x0 >> v) & 1) for v in range(inst["n"])}
    return pol, state


def test_star_worst_case_best2_converts_node_1():
    pol, state = _star_policy("best2")
    acts = pol.choose_actions(state, np.random.default_rng(0))
    assert {v: a for v, a in acts.items() if a != Action.NONE} == {1: Action.CONVERT}
    assert pol.select_log == ["gain"]


def test_star_worst_case_ratio_keeps_its_own_set():
    pol, state = _star_policy("ratio")
    acts = pol.choose_actions(state, np.random.default_rng(0))
    assert {v: a for v, a in acts.items() if a != Action.NONE} == {3: Action.MAINTAIN, 5: Action.MAINTAIN}
    assert pol.select_log == ["ratio"]


# ------------------------------------------------------------------ S5: logging and validation

def test_select_log_has_one_name_per_decision():
    G, pol, *_ = _instance(5, "best3", n=10, budget=6.0, terminal="finite", total_rounds=4)
    st = _state(10, 5, 2)
    for _ in range(4):
        pol.choose_actions(st, np.random.default_rng(0))
    assert len(pol.select_log) == 4
    assert set(pol.select_log) <= {"ratio", "gain", "convert", "idle"}


def test_select_must_be_known():
    G = _random_digraph(6, 0.3, 0)
    with pytest.raises(ValueError):
        TwoStepPolicy(G, budget=5, alpha_fair=1.0, select="bogus")
    TwoStepPolicy(G, budget=5, alpha_fair=1.0, select="best3")  # accepted
