"""Tests for the learning variants in im_lab/eb_pooling.py (B1-B3).

B1 EBSharedBetaMixin: beta_hat recovers the simulated backfire ratio; p_minus = beta_hat * p_plus.
B2 EBDegreeMixin: with p = 1/d, degree-binned pooling has lower MSE than global pooling.
   Small bins (< 50 trials) are merged into one pool.
B3 EBDegreeSharedBetaMixin: p_plus by degree bins, p_minus shares beta_hat.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from im_lab.eb_pooling import (
    EBDegreeMixin, EBDegreeSharedBetaMixin, EBPoolingMixin, EBSharedBetaMixin, degree_bin,
    eb_pooled_means, pooled_by_group, shared_beta,
)
from im_lab.mf_bwi_fair import MFBWIFair


class _Pool(EBPoolingMixin, MFBWIFair):
    pass


class _BetaPol(EBSharedBetaMixin, MFBWIFair):
    pass


class _DegPol(EBDegreeMixin, MFBWIFair):
    pass


class _DegBetaPol(EBDegreeSharedBetaMixin, MFBWIFair):
    pass


def _feed(policy, G, p_plus, p_minus, q, n_trials, rng):
    obs = []
    for (u, v) in G.edges():
        for _ in range(n_trials):
            obs.append({"param": "p_plus", "u": u, "v": v, "success": bool(rng.random() < p_plus[(u, v)])})
            obs.append({"param": "p_minus", "u": u, "v": v, "success": bool(rng.random() < p_minus[(u, v)])})
    for v in G.nodes():
        for _ in range(n_trials):
            obs.append({"param": "q", "u": None, "v": v, "success": bool(rng.random() < q[v])})
    policy.observe(obs)


def _random_graph(n, p, seed):
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < p:
                G.add_edge(u, v)
    for v in G.nodes():
        G.nodes[v]["group"] = 0
    return G


# ------------------------------------------------------------------ B1

def test_shared_beta_recovers_backfire_ratio():
    beta = 0.3
    G = _random_graph(40, 0.15, 0)
    rng = np.random.default_rng(1)
    p_plus = {e: float(rng.uniform(0.1, 0.5)) for e in G.edges()}
    p_minus = {e: beta * p_plus[e] for e in G.edges()}
    q = {v: 0.2 for v in G.nodes()}
    pol = _BetaPol(G, budget=5, alpha_fair=1.0)
    _feed(pol, G, p_plus, p_minus, q, n_trials=300, rng=rng)
    pp, pm, qh = pol.posterior_means()
    b = pol.beta_log[-1]
    assert abs(b - beta) < 0.03
    for e in G.edges():
        assert abs(pm[e] - b * pp[e]) < 1e-12


def test_shared_beta_log_and_initial_value():
    G = _random_graph(6, 0.5, 2)
    pol = _BetaPol(G, budget=5, alpha_fair=1.0)
    pol.posterior_means()          # no trials at all
    assert pol.beta_log == [0.5]   # (0 + 0.5) / (0 + 1)
    assert len(pol.eb_log) == 1


def test_shared_beta_formula_and_clip():
    assert shared_beta(0.0, 0.0) == 0.5
    assert shared_beta(1e9, 1.0) == 1.0           # clipped to 1
    assert shared_beta(0.0, 1e9) >= 0.0
    np.testing.assert_allclose(shared_beta(29.5, 99.0), 0.3, rtol=0, atol=1e-12)


def test_eb_p_plus_and_q_match_pooling_mixin_with_same_counts():
    """p_plus and q are pooled exactly as EBPoolingMixin does."""
    G = _random_graph(20, 0.2, 3)
    rng = np.random.default_rng(4)
    p_plus = {e: float(rng.uniform(0.05, 0.4)) for e in G.edges()}
    p_minus = {e: 0.2 * p_plus[e] for e in G.edges()}
    q = {v: float(rng.uniform(0.05, 0.3)) for v in G.nodes()}
    a = _Pool(G, budget=5, alpha_fair=1.0)
    b = _BetaPol(G, budget=5, alpha_fair=1.0)
    _feed(a, G, p_plus, p_minus, q, 30, np.random.default_rng(9))
    _feed(b, G, p_plus, p_minus, q, 30, np.random.default_rng(9))
    pa, _, qa = a.posterior_means()
    pb, _, qb = b.posterior_means()
    assert pa == pb and qa == qb


# ------------------------------------------------------------------ B2

def _degree_graph(seed):
    """60 targets with in-degrees 1,2,4,8,16,32 (10 each); edge probability 1/d of the target."""
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    sources = list(range(64))
    G.add_nodes_from(sources)
    targets = []
    t = 64
    for d in (1, 2, 4, 8, 16, 32):
        for _ in range(10):
            G.add_node(t)
            for u in rng.choice(sources, size=d, replace=False).tolist():
                G.add_edge(u, t)
            targets.append(t)
            t += 1
    for v in G.nodes():
        G.nodes[v]["group"] = 0
    return G


def test_degree_bins_pool_better_than_global_when_p_is_one_over_d():
    G = _degree_graph(0)
    edges = list(G.edges())
    true = np.array([1.0 / G.in_degree(v) for _u, v in edges])
    rng = np.random.default_rng(5)
    succ = rng.binomial(40, true).astype(float)
    n = np.full(len(edges), 40.0)
    global_means, _mu, _k = eb_pooled_means(succ, n)
    bins = np.array([degree_bin(G.in_degree(v)) for _u, v in edges])
    binned, info = pooled_by_group(succ, n, bins)
    mse_global = float(np.mean((global_means - true) ** 2))
    mse_binned = float(np.mean((binned - true) ** 2))
    assert mse_binned < 0.5 * mse_global
    assert len(info) == 6  # six bins, none small


def test_degree_policy_matches_manual_binned_pooling():
    G = _degree_graph(1)
    edges = list(G.edges())
    rng = np.random.default_rng(6)
    true = {e: 1.0 / G.in_degree(e[1]) for e in edges}
    pol = _DegPol(G, budget=5, alpha_fair=1.0)
    obs = []
    for e in edges:
        for _ in range(40):
            obs.append({"param": "p_plus", "u": e[0], "v": e[1], "success": bool(rng.random() < true[e])})
            obs.append({"param": "p_minus", "u": e[0], "v": e[1], "success": False})
    pol.observe(obs)
    pp, pm, qh = pol.posterior_means()
    bins = np.array([degree_bin(G.in_degree(v)) for _u, v in edges])
    succ = np.array([pol.tracker._alpha[("p_plus",) + e] - 1.0 for e in edges])
    n = np.array([pol.tracker._alpha[("p_plus",) + e] - 1.0 + pol.tracker._beta[("p_plus",) + e] - 1.0
                  for e in edges])
    manual, _ = pooled_by_group(succ, n, bins)
    np.testing.assert_allclose([pp[e] for e in edges], manual, rtol=0, atol=1e-12)


def test_small_bins_are_pooled_together():
    succ = np.array([0, 1, 2, 3, 10, 20, 30, 40], dtype=float)
    n = np.array([10, 10, 10, 10, 100, 100, 100, 100], dtype=float)
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])        # group 0 and 1 have 40 trials each < 50
    means, info = pooled_by_group(succ, n, groups)
    pools = {d["pool"]: d for d in info}
    assert set(pools) == {-1, 2, 3}
    assert pools[-1]["items"] == 4
    # the merged pool equals EB pooling of those four items alone
    ref, _, _ = eb_pooled_means(succ[:4], n[:4])
    np.testing.assert_allclose(means[:4], ref, rtol=0, atol=1e-12)


# ------------------------------------------------------------------ B3

def test_degree_shared_beta_combines_bins_and_shared_beta():
    G = _degree_graph(2)
    edges = list(G.edges())
    rng = np.random.default_rng(7)
    true = {e: 1.0 / G.in_degree(e[1]) for e in edges}
    beta = 0.4
    pol = _DegBetaPol(G, budget=5, alpha_fair=1.0)
    obs = []
    for e in edges:
        for _ in range(200):
            obs.append({"param": "p_plus", "u": e[0], "v": e[1], "success": bool(rng.random() < true[e])})
            obs.append({"param": "p_minus", "u": e[0], "v": e[1], "success": bool(rng.random() < beta * true[e])})
    pol.observe(obs)
    pp, pm, qh = pol.posterior_means()
    b = pol.beta_log[-1]
    assert abs(b - beta) < 0.05
    for e in edges:
        assert abs(pm[e] - b * pp[e]) < 1e-12
    assert len(pol.eb_log[-1]["p_plus"]) == 6
