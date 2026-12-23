"""Tests for im_lab/twostep_policy.py.

(a) the closed-form two-round objective equals a brute-force expectation computed from the
    simulator's transition rule (per-node trial enumeration through simulator.simulate_step);
(b) the marginal gain of adding a node equals g_v (1 - x1_v) (exact, since F is multilinear);
(c) TwoStepPolicy and CostateJointPolicy keep the budget and action-type invariants and are
    deterministic on a small simulated run; joint-gradient finite-difference check.
"""

from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pytest

from im_lab import graphs
from im_lab.actions import Action, ACTION_COST, is_valid_action
from im_lab.costate_policy import forward, objective_and_grads
from im_lab.mf_bwi_fair import _GraphArrays
from im_lab.simulator import initial_state, simulate_step, true_params_from_graph
from im_lab.twostep_policy import (
    CostateJointPolicy, TwoStepPolicy, first_round_probs, forward_joint,
    objective_and_grads_joint, twostep_grad, twostep_objective,
)

GAMMA = 0.9


# ----------------------------------------------------------------- instances

def _random_digraph(n, p, seed):
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < p:
                G.add_edge(u, v)
    return G


def _random_params(G, beta, seed):
    rng = np.random.default_rng(seed + 1000)
    pp = {e: float(rng.uniform(0.05, 0.5)) for e in G.edges()}
    pm = {e: float(beta) * pp[e] for e in G.edges()}
    q = {v: float(rng.uniform(0.05, 0.5)) for v in G.nodes()}
    return pp, pm, q


def _arrays(ga, pp, pm, q):
    return ga.edge_vec(pp), ga.edge_vec(pm), ga.node_vec(q)


# ----------------------------------------------------------------- brute force

def _node_active_prob(G, state, actions, v, pp, pm, q, beta, cache):
    """P(v active next round | state, actions), by enumerating v's own trials and running
    simulator.simulate_step with those trial outcomes forced. Trial success is
    `U < p`, so U = 0 forces success and U = 1 forces failure (for 0 < p < 1).
    Trials of different nodes are disjoint, so only v's trials are enumerated."""
    key = (v, bool(state[v]), tuple(bool(state[u]) for u in G.predecessors(v)),
           actions.get(v, Action.NONE))
    if key in cache:
        return cache[key]
    act = actions.get(v, Action.NONE)
    if (not state[v] and act == Action.CONVERT) or (state[v] and act == Action.MAINTAIN):
        cache[key] = 1.0
        return 1.0
    keys, probs = [], []
    for u in G.predecessors(v):
        if not state[u]:
            continue
        keys.append(("p_plus", u, v))
        probs.append(pp[(u, v)])
        if state[v]:
            keys.append(("p_minus", u, v))
            probs.append(beta * pp[(u, v)])
    if state[v]:
        keys.append(("q", v))
        probs.append(q[v])
    rng = np.random.default_rng(0)  # unused: every trial of v is forced
    total = 0.0
    for bits in itertools.product((0, 1), repeat=len(keys)):
        weight = 1.0
        draws = {}
        for k, p, b in zip(keys, probs, bits):
            weight *= p if b else (1.0 - p)
            draws[k] = 0.0 if b else 1.0
        if weight == 0.0:
            continue
        new_state, _ = simulate_step(G, state, pp, q, beta, actions, rng, trial_draws=draws)
        if new_state[v]:
            total += weight
    cache[key] = total
    return total


def _brute_objective(G, s, Z, pp, pm, q, beta, w, omega, gamma):
    """E[sum_v w_v 1{active at t=1}] + gamma E[sum_v omega_v 1{active at t=2}] under the exact
    distribution. Round 1 applies the forced actions on Z and no action elsewhere, with
    s the observed state. The t=1 states are enumerated over all 2^n patterns, with
    probability the product of the per-node marginals (independent given s and Z)."""
    n = G.number_of_nodes()
    cache = {}
    actions1 = {}
    for v in G.nodes():
        if v in Z:
            actions1[v] = Action.MAINTAIN if s[v] else Action.CONVERT
        else:
            actions1[v] = Action.NONE
    x1 = np.array([_node_active_prob(G, s, actions1, v, pp, pm, q, beta, cache) for v in range(n)])
    x2 = np.zeros(n)
    F = 0.0
    for bits in itertools.product((0, 1), repeat=n):
        y = {v: bool(bits[v]) for v in range(n)}
        p_y = 1.0
        for v in range(n):
            p_y *= x1[v] if bits[v] else (1.0 - x1[v])
        if p_y == 0.0:
            continue
        p2 = np.array([_node_active_prob(G, y, {}, v, pp, pm, q, beta, cache) for v in range(n)])
        x2 += p_y * p2
        F += p_y * (float(np.dot(w, bits)) + gamma * float(np.dot(omega, p2)))
    return F, x2, x1


CASES = [(seed, 6 + seed % 2) for seed in range(6)]


@pytest.mark.parametrize("seed,n", CASES)
def test_objective_matches_brute_force_expectation(seed, n):
    rng = np.random.default_rng(seed)
    G = _random_digraph(n, 0.35, seed)
    beta = float(rng.uniform(0.2, 0.9))
    pp, pm, q = _random_params(G, beta, seed)
    ga = _GraphArrays(G)
    assert ga.nodes == list(range(n))
    s_arr = rng.integers(0, 2, n).astype(float)
    s = {v: bool(s_arr[v]) for v in range(n)}
    Zmask = rng.random(n) < 0.35
    Z = {v for v in range(n) if Zmask[v]}
    w = rng.uniform(0.5, 2.0, n)
    omega = rng.uniform(0.2, 2.0, n)
    pp_a, pm_a, q_a = _arrays(ga, pp, pm, q)

    x1 = first_round_probs(ga, s_arr, Zmask, pp_a, pm_a, q_a)
    F, x2 = twostep_objective(ga, s_arr, x1, pp_a, pm_a, q_a, w, omega, GAMMA)
    F_bf, x2_bf, x1_bf = _brute_objective(G, s, Z, pp, pm, q, beta, w, omega, GAMMA)

    np.testing.assert_allclose(x1, x1_bf, rtol=0, atol=1e-10)
    np.testing.assert_allclose(x2, x2_bf, rtol=0, atol=1e-10)
    assert abs(F - F_bf) < 1e-10, (F, F_bf)


def test_old_mean_field_formula_differs_when_beta_positive():
    diffs = []
    for seed in range(6):
        n = 6 + seed % 2
        rng = np.random.default_rng(100 + seed)
        G = _random_digraph(n, 0.35, 100 + seed)
        beta = float(rng.uniform(0.2, 0.9))
        pp, pm, q = _random_params(G, beta, 100 + seed)
        ga = _GraphArrays(G)
        pp_a, pm_a, q_a = _arrays(ga, pp, pm, q)
        s_arr = rng.integers(0, 2, n).astype(float)
        Zmask = rng.random(n) < 0.35
        w = rng.uniform(0.5, 2.0, n)
        omega = rng.uniform(0.2, 2.0, n)
        # Old formula: costate_policy.forward with H = 2, controls set from Z.
        C = np.zeros((2, n))
        M = np.zeros((2, n))
        for v in range(n):
            if Zmask[v]:
                if s_arr[v] > 0.5:
                    M[0, v] = 1.0
                else:
                    C[0, v] = 1.0
        X, A, D = forward(ga, s_arr, C, M, pp_a, pm_a, q_a)
        J_old, _, _, _ = objective_and_grads(ga, X, A, D, C, M, pp_a, pm_a, q_a, w, GAMMA, omega)
        x1 = first_round_probs(ga, s_arr, Zmask, pp_a, pm_a, q_a)
        F_new, _ = twostep_objective(ga, s_arr, x1, pp_a, pm_a, q_a, w, omega, GAMMA)
        diffs.append(abs(J_old - F_new))
    assert max(diffs) > 1e-4, diffs


def test_old_and_new_objective_agree_when_beta_zero():
    # With pm = 0 the joint product equals A and D = 1, so the two formulas coincide.
    n, seed = 7, 77
    rng = np.random.default_rng(seed)
    G = _random_digraph(n, 0.35, seed)
    pp, pm, q = _random_params(G, 0.0, seed)
    ga = _GraphArrays(G)
    pp_a, pm_a, q_a = _arrays(ga, pp, pm, q)
    s_arr = rng.integers(0, 2, n).astype(float)
    Zmask = rng.random(n) < 0.4
    w = rng.uniform(0.5, 2.0, n)
    omega = rng.uniform(0.2, 2.0, n)
    C = np.zeros((2, n))
    M = np.zeros((2, n))
    for v in range(n):
        if Zmask[v]:
            (M if s_arr[v] > 0.5 else C)[0, v] = 1.0
    X, A, D = forward(ga, s_arr, C, M, pp_a, pm_a, q_a)
    J_old, _, _, _ = objective_and_grads(ga, X, A, D, C, M, pp_a, pm_a, q_a, w, GAMMA, omega)
    x1 = first_round_probs(ga, s_arr, Zmask, pp_a, pm_a, q_a)
    F_new, _ = twostep_objective(ga, s_arr, x1, pp_a, pm_a, q_a, w, omega, GAMMA)
    assert abs(J_old - F_new) < 1e-12


# ----------------------------------------------------------------- (b) gains

@pytest.mark.parametrize("seed,n", CASES)
def test_marginal_gain_equals_gradient_times_remaining_probability(seed, n):
    rng = np.random.default_rng(200 + seed)
    G = _random_digraph(n, 0.35, 200 + seed)
    beta = float(rng.uniform(0.2, 0.9))
    pp, pm, q = _random_params(G, beta, 200 + seed)
    ga = _GraphArrays(G)
    pp_a, pm_a, q_a = _arrays(ga, pp, pm, q)
    s_arr = rng.integers(0, 2, n).astype(float)
    w = rng.uniform(0.5, 2.0, n)
    omega = rng.uniform(0.2, 2.0, n)
    for _trial in range(3):
        Zmask = rng.random(n) < 0.3
        x1 = first_round_probs(ga, s_arr, Zmask, pp_a, pm_a, q_a)
        g = twostep_grad(ga, s_arr, x1, pp_a, pm_a, q_a, w, omega, GAMMA)
        F0, _ = twostep_objective(ga, s_arr, x1, pp_a, pm_a, q_a, w, omega, GAMMA)
        for v in range(n):
            if Zmask[v]:
                continue
            Zp = Zmask.copy()
            Zp[v] = True
            x1p = first_round_probs(ga, s_arr, Zp, pp_a, pm_a, q_a)
            F1, _ = twostep_objective(ga, s_arr, x1p, pp_a, pm_a, q_a, w, omega, GAMMA)
            gain = g[v] * (1.0 - x1[v])
            assert abs(gain - (F1 - F0)) < 1e-10, (v, gain, F1 - F0)


# ----------------------------------------------------------------- joint gradient

def test_joint_costate_gradients_match_central_differences():
    H, n = 3, 8
    rng = np.random.default_rng(5)
    G = _random_digraph(n, 0.4, 5)
    beta = 0.4
    pp, pm, q = _random_params(G, beta, 5)
    ga = _GraphArrays(G)
    pp_a, pm_a, q_a = _arrays(ga, pp, pm, q)
    s_arr = rng.integers(0, 2, n).astype(float)
    C = rng.uniform(0.0, 1.0, (H, n))
    M = rng.uniform(0.0, 1.0, (H, n))
    w = rng.uniform(0.5, 2.0, n)
    w_T = rng.uniform(0.1, 3.0, n)

    def J_of(C_, M_):
        X_, A_, J_ = forward_joint(ga, s_arr, C_, M_, pp_a, pm_a, q_a)
        val, _, _, _ = objective_and_grads_joint(ga, X_, A_, J_, C_, M_, pp_a, pm_a, q_a, w,
                                                 GAMMA, w_T)
        return val

    X, A, J = forward_joint(ga, s_arr, C, M, pp_a, pm_a, q_a)
    _v, gC, gM, _lam = objective_and_grads_joint(ga, X, A, J, C, M, pp_a, pm_a, q_a, w, GAMMA, w_T)
    eps = 1e-6
    for _ in range(15):
        t = int(rng.integers(H))
        v = int(rng.integers(n))
        for name, grad in (("C", gC), ("M", gM)):
            arr = C if name == "C" else M
            base = arr[t, v]
            arr[t, v] = base + eps
            Jp = J_of(C, M)
            arr[t, v] = base - eps
            Jm = J_of(C, M)
            arr[t, v] = base
            fd = (Jp - Jm) / (2 * eps)
            assert np.isclose(fd, grad[t, v], rtol=1e-5, atol=1e-8), (name, t, v, fd, grad[t, v])


# ----------------------------------------------------------------- (c) policy runs

def _small_graph(seed=7):
    G = graphs.erdos_renyi_graph(40, 0.1, num_groups=2, seed=seed)
    graphs.assign_true_parameters(G, seed=seed)
    return G


def _run(make_policy, G, seed=3, rounds=8, budget=20.0, beta=0.3):
    p_plus, q = true_params_from_graph(G)
    rng = np.random.default_rng(seed)
    policy = make_policy()
    state = initial_state(G, [0, 1, 2])
    history = []
    n_actions = 0
    for _ in range(rounds):
        actions = policy.choose_actions(state, rng)
        cost = 0.0
        for v in G.nodes():
            a = actions[v]
            assert is_valid_action(a, state[v]), (v, a, state[v])
            cost += ACTION_COST[a]
            if a != Action.NONE:
                n_actions += 1
        assert cost <= budget + 1e-9
        assert abs(cost - policy.budget_usage_log[-1]) < 1e-9
        history.append(tuple((v, actions[v].value) for v in G.nodes()))
        new_state, obs = simulate_step(G, state, p_plus, q, beta, actions, rng)
        policy.observe(obs)
        policy.update_group_reach(new_state)
        state = new_state
    assert len(policy.budget_usage_log) == rounds
    assert n_actions > 0
    return history, list(policy.budget_usage_log)


@pytest.mark.parametrize("kwargs", [
    dict(terminal="index_gap", recompute_every=1),
    dict(terminal="none", recompute_every=1),
    dict(terminal="index_gap", recompute_every=10),
])
def test_twostep_budget_invariant_and_determinism(kwargs):
    G = _small_graph()
    make = lambda: TwoStepPolicy(G, budget=20.0, alpha_fair=1.0, **kwargs)  # noqa: E731
    h1, b1 = _run(make, G)
    h2, b2 = _run(make, G)
    assert h1 == h2
    assert b1 == b2
    assert all(0.0 <= b <= 20.0 + 1e-9 for b in b1)


def test_cost_joint_policy_runs_with_budget_invariant():
    G = _small_graph(seed=8)
    make = lambda: CostateJointPolicy(  # noqa: E731
        G, budget=20.0, alpha_fair=1.0, horizon=2, sweeps=4, future_control=False,
        commit_batches=10, terminal="index_gap")
    h1, b1 = _run(make, G)
    h2, b2 = _run(make, G)
    assert h1 == h2 and b1 == b2


def test_twostep_rejects_bad_arguments():
    G = _small_graph(seed=9)
    with pytest.raises(ValueError):
        TwoStepPolicy(G, budget=20.0, alpha_fair=1.0, terminal="bogus")
    with pytest.raises(ValueError):
        TwoStepPolicy(G, budget=20.0, alpha_fair=1.0, recompute_every=0)
