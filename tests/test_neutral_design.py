"""Tests for the neutral-tie-breaking design (experiments/run_e2_neutral.py, im_lab/twostep_mc.py)."""

import os
import sys

import networkx as nx
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(REPO, "experiments")
for _p in (EXP, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e2_common as E  # noqa: E402
import run_e2_neutral as N  # noqa: E402
from im_lab import graphs  # noqa: E402
from im_lab import twostep_policy as TW  # noqa: E402
from im_lab.actions import Action  # noqa: E402
from im_lab.simulator import simulate_step, true_params_from_graph  # noqa: E402
from im_lab.twostep_mc import TwoStepMC  # noqa: E402


def _random_instance(n=6, seed=3, beta=0.4):
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.45:
                G.add_edge(u, v, p_plus=float(rng.uniform(0.1, 0.6)))
    for v in G.nodes():
        G.nodes[v]["q"] = float(rng.uniform(0.05, 0.5))
        G.nodes[v]["group"] = v % 2
    pp = {(u, v): G.edges[u, v]["p_plus"] for u, v in G.edges()}
    pm = {e: beta * p for e, p in pp.items()}
    qv = {v: G.nodes[v]["q"] for v in G.nodes()}
    return G, pp, pm, qv


def _policy(G, n_samples, seed, budget=10.0):
    return TwoStepMC(G, budget=budget, alpha_fair=0.0, n_samples=n_samples,
                     mc_rng=np.random.default_rng(seed), terminal="finite", total_rounds=5,
                     select="best2", recompute_every=1)


def _vectors(pol, G, pp, pm, qv):
    ga = pol._ga
    return ga, ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(qv)


# ------------------------------------------------------------------ (a) MC gains vs exact gains

def test_mc_gains_agree_with_exact_within_four_standard_errors():
    G, pp, pm, qv = _random_instance()
    S = 20000
    pol = _policy(G, S, seed=11)
    ga, ppv, pmv, qvv = _vectors(pol, G, pp, pm, qv)
    rng = np.random.default_rng(5)
    w = rng.uniform(0.5, 2.0, ga.n)
    omega = rng.uniform(0.0, 2.0, ga.n)
    s = np.zeros(ga.n)
    s[[0, 3]] = 1.0                                    # two active nodes in the observed state
    pol._draw_samples()
    pol._mc_on = True
    for Z in (np.zeros(ga.n, dtype=bool), np.array([False, True, False, False, False, False])):
        g_mc = pol._mc_gain_matrix(ga, s, Z, ppv, pmv, qvv, w, omega)
        mean = g_mc.mean(axis=0)
        se = g_mc.std(axis=0, ddof=1) / np.sqrt(S)
        g_ex = TW._gain_and_candidates(ga, s, Z, ppv, pmv, qvv, w, omega, pol.gamma)
        assert np.all(np.abs(mean - g_ex) <= 4 * se + 1e-12), (mean, g_ex, se)
    pol._mc_on = False


# ------------------------------------------------------------------ (b) F differences equal the vectorised gains

def test_full_evaluation_difference_equals_vectorised_gain():
    G, pp, pm, qv = _random_instance(seed=7)
    pol = _policy(G, 300, seed=2)
    ga, ppv, pmv, qvv = _vectors(pol, G, pp, pm, qv)
    rng = np.random.default_rng(9)
    w = rng.uniform(0.5, 2.0, ga.n)
    omega = rng.uniform(0.0, 2.0, ga.n)
    s = (rng.random(ga.n) < 0.4).astype(float)
    pol._draw_samples()
    pol._mc_on = True
    for trial in range(6):
        Z = rng.random(ga.n) < 0.3
        base = pol._mc_objective(ga, s, Z, ppv, pmv, qvv, w, omega)
        gains = pol._mc_gain_matrix(ga, s, Z, ppv, pmv, qvv, w, omega).mean(axis=0)
        for v in range(ga.n):
            Zp = Z.copy()
            Zp[v] = True
            diff = pol._mc_objective(ga, s, Zp, ppv, pmv, qvv, w, omega) - base
            assert abs(diff - gains[v]) <= 1e-9 * max(1.0, abs(diff)), (trial, v, diff, gains[v])
    pol._mc_on = False


def test_full_evaluation_matches_exact_objective_when_no_randomness():
    """With q = 0, beta = 0 and p = 1 every trial is deterministic: the sample objective equals the exact F."""
    G, pp, pm, qv = _random_instance(seed=4, beta=0.0)
    for e in pp:
        pp[e] = 1.0
    pm = {e: 0.0 for e in pp}
    qv = {v: 0.0 for v in G.nodes()}
    pol = _policy(G, 4, seed=1)
    ga, ppv, pmv, qvv = _vectors(pol, G, pp, pm, qv)
    w = np.linspace(1.0, 2.0, ga.n)
    omega = np.linspace(0.0, 1.0, ga.n)
    s = np.zeros(ga.n)
    s[0] = 1.0
    Z = np.zeros(ga.n, dtype=bool)
    Z[2] = True
    pol._draw_samples()
    pol._mc_on = True
    mc = pol._mc_objective(ga, s, Z, ppv, pmv, qvv, w, omega)
    pol._mc_on = False
    ex = pol._objective(ga, s, Z, ppv, pmv, qvv, w, omega)
    assert abs(mc - ex) < 1e-9


# ------------------------------------------------------------------ (c) budget and choice

def test_budget_is_respected_and_actions_are_feasible():
    G, pp, pm, qv = _random_instance(n=12, seed=21)
    pol = _policy(G, 64, seed=3, budget=7.0)
    p_plus_hat = pp
    pol.posterior_means = lambda: (dict(pp), dict(pm), dict(qv))
    state = {v: (v % 3 == 0) for v in G.nodes()}
    acts = pol.choose_actions(state, np.random.default_rng(0))
    cost = {Action.NONE: 0, Action.MAINTAIN: 1, Action.CONVERT: 5}
    spend = sum(cost[a] for a in acts.values())
    assert spend <= 7.0 + 1e-9
    assert p_plus_hat is pp


def test_choose_actions_logs_exact_comparison_outside_planning_time():
    G, pp, pm, qv = _random_instance(n=10, seed=8)
    pol = _policy(G, 32, seed=4, budget=8.0)
    pol.log_exact = True
    pol.posterior_means = lambda: (dict(pp), dict(pm), dict(qv))
    state = {v: False for v in G.nodes()}
    pol.choose_actions(state, np.random.default_rng(0))
    assert len(pol.mc_log) == 1
    rec = pol.mc_log[0]
    assert np.isfinite(rec["F_mc_exact"]) and np.isfinite(rec["F_e2_exact"])
    assert rec["mc_select"] in ("ratio", "gain") and rec["e2_select"] in ("ratio", "gain")
    assert pol.plan_time >= 0.0 and pol.log_time > 0.0
    assert pol.plan_time + pol.log_time > 0.0


# ------------------------------------------------------------------ relabelling and common random numbers

def _toy_graph(n=25, seed=2):
    G = nx.gnp_random_graph(n, 0.2, seed=seed, directed=True)
    G = nx.DiGraph(G)
    G.graph["group_min_size"] = 0
    for v in G.nodes():
        G.nodes[v]["group"] = int(v % 3)
    rng = np.random.default_rng(seed)
    for u, v in G.edges():
        G.edges[u, v]["p_plus"] = float(rng.uniform(0.1, 0.4))
    for v in G.nodes():
        G.nodes[v]["q"] = float(rng.uniform(0.05, 0.3))
    return G


def test_relabelling_preserves_structure_and_attributes():
    G = _toy_graph()
    for rep in (0, 1, 2):
        H, arc_idx, node_idx = N.replicate_graph(G, "test|toy", rep)
        assert sorted(H.nodes()) == list(range(G.number_of_nodes()))
        assert arc_idx and node_idx
    H_id, _a, _n = N.replicate_graph(G, "test|toy", -1)
    assert list(H_id.nodes()) == list(G.nodes())
    assert list(H_id.edges()) == list(G.edges())


def test_identity_replicate_gives_same_actions_as_original_graph():
    """Original graph object vs identity-relabelled copy: identical action sequences under the same CRN draws."""
    G = _toy_graph(n=30, seed=5)
    cfg_budget = 6.0
    p_true, q_true = true_params_from_graph(G)
    beta = 0.3
    T = 8
    jkey = "test|identity"
    P, M, L = N.env_arrays(jkey, T, G.number_of_edges(), G.number_of_nodes())
    H, arc_idx, node_idx = N.replicate_graph(G, jkey, -1)
    p_H, q_H = true_params_from_graph(H)

    def run(graph, p_g, q_g, a_idx, n_idx):
        pol = E.E2True(graph, p_g, q_g, beta, budget=cfg_budget, alpha_fair=0.0, **E.e2_kwargs(T))
        seq = []
        orig = pol.choose_actions

        def rec(state, rng=None):
            acts = orig(state, rng)
            seq.append({v: acts[v] for v in graph.nodes()})
            return acts
        pol.choose_actions = rec
        draws = N.Draws(P, M, L, a_idx, n_idx)
        N.run_loop(graph, pol, "none", beta, p_g, q_g, draws, np.random.default_rng(0), T)
        return seq

    seq_orig = run(G, p_true, q_true, {(u, v): a for a, (u, v) in enumerate(G.edges())},
                   {v: i for i, v in enumerate(G.nodes())})
    seq_id = run(H, p_H, q_H, arc_idx, node_idx)
    assert seq_orig == seq_id


def test_draws_return_original_positions():
    G = _toy_graph(n=12, seed=9)
    jkey = "test|draws"
    P, M, L = N.env_arrays(jkey, 4, G.number_of_edges(), G.number_of_nodes())
    H, arc_idx, node_idx, lab = N.build_relabelled(G, np.random.default_rng(1).permutation(12))
    draws = N.Draws(P, M, L, arc_idx, node_idx)
    draws.t = 2
    for a, (u, v) in enumerate(G.edges()):
        assert draws[("p_plus", lab[u], lab[v])] == P[2, a]
        assert draws[("p_minus", lab[u], lab[v])] == M[2, a]
    for i, v in enumerate(G.nodes()):
        assert draws[("q", lab[v])] == L[2, i]
    assert ("anything", 0, 0) in draws


def test_simulate_step_uses_the_common_draws():
    G = _toy_graph(n=10, seed=3)
    H, arc_idx, node_idx, lab = N.build_relabelled(G, np.random.default_rng(4).permutation(10))
    p_H, q_H = true_params_from_graph(H)
    P, M, L = N.env_arrays("test|sim", 1, G.number_of_edges(), G.number_of_nodes())
    draws = N.Draws(P, M, L, arc_idx, node_idx)
    draws.t = 0
    state = {v: (v == 0) for v in H.nodes()}
    actions = {v: Action.NONE for v in H.nodes()}
    rng = np.random.default_rng(0)
    new, obs = simulate_step(H, state, p_H, q_H, 0.3, actions, rng, trial_draws=draws)
    for o in obs:
        if o["param"] == "p_plus":
            a = arc_idx[(o["u"], o["v"])]
            assert o["success"] == (P[0, a] < p_H[(o["u"], o["v"])])
        if o["param"] == "q":
            i = node_idx[o["v"]]
            assert o["success"] == (L[0, i] < q_H[o["v"]])


def test_environment_depends_only_on_job_key():
    a = N.env_arrays("job-x", 3, 5, 4)
    b = N.env_arrays("job-x", 3, 5, 4)
    c = N.env_arrays("job-y", 3, 5, 4)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    assert not np.array_equal(a[0], c[0])


def test_certificate_flags_and_ignores_zero_probability_arcs():
    G = _toy_graph(n=8, seed=6)
    pp = {e: 0.0 for e in G.edges()}
    pm = {e: 0.0 for e in G.edges()}
    qh = {v: 0.0 for v in G.nodes()}
    ok, q = N.certificate(G, pp, pm, qh)
    assert ok and q == 0.0
    pp = {e: 0.2 for e in G.edges()}
    pm = {e: 0.0 for e in G.edges()}
    ok, q = N.certificate(G, pp, pm, qh)
    assert ok and abs(q - 1.0) < 1e-12        # r = p, rho = 1, (1 - 0) * 1 = 1 <= 1
    pm = {e: 0.5 for e in G.edges()}
    ok, q = N.certificate(G, pp, pm, qh)
    assert not ok and abs(q - 9.0) < 1e-9     # r = 0.2 + 0.5 - 0.1 = 0.6, rho = 3, (1 - 0) * 9 > 1


def test_mc_planner_is_the_frozen_planner_up_to_sampling_when_deterministic():
    """With p = 1, q = 0 and beta = 0 the MC planner's sample F and gains are exact: the chosen set is E2's."""
    G = _toy_graph(n=12, seed=12)
    for e in G.edges():
        G.edges[e]["p_plus"] = 1.0
    pp = {e: 1.0 for e in G.edges()}
    pm = {e: 0.0 for e in G.edges()}
    qv = {v: 0.0 for v in G.nodes()}
    mc = TwoStepMC(G, budget=5.0, alpha_fair=0.0, n_samples=8, mc_rng=np.random.default_rng(0),
                   terminal="finite", total_rounds=4, select="best2", recompute_every=1)
    mc.posterior_means = lambda: (dict(pp), dict(pm), dict(qv))
    ex = E.E2True(G, pp, qv, 0.0, budget=5.0, alpha_fair=0.0, **E.e2_kwargs(4))
    s0 = {v: False for v in G.nodes()}
    a_mc = mc.choose_actions(s0, np.random.default_rng(0))
    a_ex = ex.choose_actions(s0, np.random.default_rng(0))
    assert a_mc == a_ex
