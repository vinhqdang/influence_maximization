import networkx as nx
import numpy as np

from im_lab import graphs
from im_lab.actions import Action, ACTION_COST, is_valid_action
import im_lab.costate_policy as cp
from im_lab.costate_policy import (
    CostatePolicy, _commit_stage, _stage_stop, forward, index_gap, objective_and_grads,
)
from im_lab.mf_bwi_fair import _GraphArrays, _one_step
from im_lab.simulator import initial_state, simulate_step, true_params_from_graph


def _random_instance(seed=0, n=30, m=120, H=4):
    rng = np.random.default_rng(seed)
    G = nx.gnm_random_graph(n, m, seed=seed, directed=True)
    ga = _GraphArrays(G)
    E = len(ga.edges)
    pp = rng.uniform(0.05, 0.3, E)
    pm = 0.4 * pp
    qv = rng.uniform(0.02, 0.1, n)
    s = rng.integers(0, 2, n).astype(float)
    C = rng.uniform(0.0, 1.0, (H, n))
    M = rng.uniform(0.0, 1.0, (H, n))
    w = rng.uniform(0.5, 2.0, n)
    return ga, pp, pm, qv, s, C, M, w, rng


def _J(ga, s, C, M, pp, pm, qv, w, gamma_plan, w_terminal=None):
    X, A, D = forward(ga, s, C, M, pp, pm, qv)
    J, _, _, _ = objective_and_grads(
        ga, X, A, D, C, M, pp, pm, qv, w, gamma_plan, w_terminal
    )
    return J


def test_zero_control_forward_equals_repeated_one_step():
    ga, pp, pm, qv, s, _C, _M, _w, _rng = _random_instance(seed=1, H=4)
    H, n = 4, ga.n
    C = np.zeros((H, n))
    M = np.zeros((H, n))
    X, _A, _D = forward(ga, s, C, M, pp, pm, qv)
    m = s.copy()
    for t in range(H):
        m = _one_step(ga, m, pp, pm, qv)
        np.testing.assert_allclose(X[t + 1], m, rtol=0, atol=1e-12)


def test_gradients_match_central_differences():
    H = 4
    gamma_plan = 0.9
    ga, pp, pm, qv, s, C, M, w, rng = _random_instance(seed=2, H=H)
    X, A, D = forward(ga, s, C, M, pp, pm, qv)
    _J0, gC, gM, _lam = objective_and_grads(ga, X, A, D, C, M, pp, pm, qv, w, gamma_plan)
    eps = 1e-6
    n = ga.n
    for _ in range(20):
        t = int(rng.integers(H))
        v = int(rng.integers(n))
        for name, grad in (("C", gC), ("M", gM)):
            arr = C if name == "C" else M
            base = arr[t, v]
            arr[t, v] = base + eps
            Jp = _J(ga, s, C, M, pp, pm, qv, w, gamma_plan)
            arr[t, v] = base - eps
            Jm = _J(ga, s, C, M, pp, pm, qv, w, gamma_plan)
            arr[t, v] = base
            fd = (Jp - Jm) / (2 * eps)
            assert np.isclose(fd, grad[t, v], rtol=1e-5, atol=1e-8), (name, t, v, fd, grad[t, v])


def _run_policy(G, policy_kwargs, rounds=10, budget=20.0, seed=5, init=(0, 1, 2)):
    p_plus, q = true_params_from_graph(G)
    beta = 0.3
    rng = np.random.default_rng(seed)
    policy = CostatePolicy(G, budget=budget, alpha_fair=0.0, **policy_kwargs)
    state = initial_state(G, list(init))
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
        new_state, obs = simulate_step(G, state, p_plus, q, beta, actions, rng)
        policy.observe(obs)
        policy.update_group_reach(new_state)
        state = new_state
    assert len(policy.budget_usage_log) == rounds
    assert n_actions > 0
    return policy


def _small_graph(seed=7):
    G = graphs.erdos_renyi_graph(40, 0.1, num_groups=2, seed=seed)
    graphs.assign_true_parameters(G, seed=seed)
    return G


def test_policy_budget_and_action_types_over_ten_rounds():
    G = _small_graph()
    _run_policy(G, dict(horizon=3, sweeps=3))


def test_policy_budget_and_action_types_with_commit_batches_3():
    G = _small_graph(seed=8)
    _run_policy(G, dict(horizon=3, sweeps=3, commit_batches=3))


def test_default_terminal_none_equals_terminal_weight_w():
    H = 3
    gamma_plan = 0.9
    ga, pp, pm, qv, s, C, M, w, _rng = _random_instance(seed=3, H=H)
    X, A, D = forward(ga, s, C, M, pp, pm, qv)
    J0, gC0, gM0, lam0 = objective_and_grads(ga, X, A, D, C, M, pp, pm, qv, w, gamma_plan)
    J1, gC1, gM1, lam1 = objective_and_grads(
        ga, X, A, D, C, M, pp, pm, qv, w, gamma_plan, w_terminal=w
    )
    assert J0 == J1
    np.testing.assert_array_equal(gC0, gC1)
    np.testing.assert_array_equal(gM0, gM1)
    np.testing.assert_array_equal(lam0, lam1)


def test_gradients_match_central_differences_with_terminal_weight():
    H = 4
    gamma_plan = 0.9
    ga, pp, pm, qv, s, C, M, w, rng = _random_instance(seed=4, H=H)
    w_terminal = rng.uniform(0.1, 3.0, ga.n)
    X, A, D = forward(ga, s, C, M, pp, pm, qv)
    _J0, gC, gM, _lam = objective_and_grads(
        ga, X, A, D, C, M, pp, pm, qv, w, gamma_plan, w_terminal
    )
    eps = 1e-6
    n = ga.n
    for _ in range(20):
        t = int(rng.integers(H))
        v = int(rng.integers(n))
        for name, grad in (("C", gC), ("M", gM)):
            arr = C if name == "C" else M
            base = arr[t, v]
            arr[t, v] = base + eps
            Jp = _J(ga, s, C, M, pp, pm, qv, w, gamma_plan, w_terminal)
            arr[t, v] = base - eps
            Jm = _J(ga, s, C, M, pp, pm, qv, w, gamma_plan, w_terminal)
            arr[t, v] = base
            fd = (Jp - Jm) / (2 * eps)
            assert np.isclose(fd, grad[t, v], rtol=1e-5, atol=1e-8), (name, t, v, fd, grad[t, v])


def test_terminal_weight_enters_only_last_step_objective():
    H = 3
    gamma_plan = 0.9
    ga, pp, pm, qv, s, C, M, w, rng = _random_instance(seed=5, H=H)
    w_terminal = rng.uniform(0.1, 3.0, ga.n)
    X, A, D = forward(ga, s, C, M, pp, pm, qv)
    J, _, _, _ = objective_and_grads(
        ga, X, A, D, C, M, pp, pm, qv, w, gamma_plan, w_terminal
    )
    expected = (
        float(np.dot(w, X[1]))
        + gamma_plan * float(np.dot(w, X[2]))
        + gamma_plan ** 2 * float(np.dot(w_terminal, X[3]))
    )
    assert np.isclose(J, expected, rtol=1e-12, atol=1e-12)


def test_index_gap_satisfies_fixed_point_equation():
    rng = np.random.default_rng(11)
    for trial in range(20):
        n = 50
        w = rng.uniform(0.0, 3.0, n)
        a = rng.uniform(0.0, 1.0, n)
        b = rng.uniform(0.0, 1.0, n)
        lam = float(rng.uniform(0.0, 2.0))
        gamma = float(rng.uniform(0.5, 0.95))
        c_C, c_M = 5.0, 1.0
        D = index_gap(w, a, b, lam, gamma, c_C, c_M)
        rhs = (
            w
            + np.maximum(gamma * (1.0 - b) * D, gamma * D - lam * c_M)
            - np.maximum(gamma * a * D, gamma * D - lam * c_C)
        )
        assert np.max(np.abs(D - rhs)) < 1e-8, trial


def test_index_gap_with_zero_price_and_no_transitions_returns_w():
    # a = b = 0 and lam = 0: D = w + max(g D, g D) - max(0, g D) = w + gD - gD = w.
    # (With lam > 0 the convert penalty lam * c_C is active and D = w + lam * c_C.)
    w = np.array([0.5, 1.0, 2.0])
    zeros = np.zeros(3)
    D = index_gap(w, zeros, zeros, 0.0, 0.9, 5.0, 1.0)
    np.testing.assert_allclose(D, w, rtol=0, atol=1e-10)


def test_policy_invariants_with_index_gap_terminal_horizon_one():
    G = _small_graph(seed=9)
    _run_policy(G, dict(horizon=1, sweeps=1, future_control=False, commit_batches=4,
                        terminal="index_gap"))


def test_policy_invariants_with_index_gap_terminal_horizon_two():
    G = _small_graph(seed=10)
    _run_policy(G, dict(horizon=2, sweeps=3, future_control=False, commit_batches=4,
                        terminal="index_gap"))


def test_policy_rejects_unknown_terminal_and_scale_without_terminal():
    G = _small_graph(seed=12)
    import pytest
    with pytest.raises(ValueError):
        CostatePolicy(G, budget=20.0, alpha_fair=0.0, terminal="bogus")
    with pytest.raises(ValueError):
        CostatePolicy(G, budget=20.0, alpha_fair=0.0, terminal="none", terminal_scale=0.5)


def test_commit_stage_skips_unfitting_candidate_and_continues():
    # Budget 7: the second cost-5 candidate does not fit the total budget and is skipped,
    # the later cost-1 candidate still fits.
    cost0 = np.array([5.0, 5.0, 1.0])
    stage_new = np.zeros(3, dtype=bool)
    spend = _commit_stage(np.array([0, 1, 2]), cost0, stage_new, 0.0, 7.0, stop_at=np.inf)
    assert stage_new.tolist() == [True, False, True]
    assert spend == 6.0


def test_commit_stage_ends_at_crossing_candidate():
    # Stage 1 of 10 with budget 20 has target 2: the cost-1 candidates stop once spend
    # reaches 2, so exactly two are taken.
    cost0 = np.ones(5)
    stage_new = np.zeros(5, dtype=bool)
    spend = _commit_stage(np.arange(5), cost0, stage_new, 0.0, 20.0, stop_at=_stage_stop(20.0, 1, 10))
    assert stage_new.tolist() == [True, True, False, False, False]
    assert spend == 2.0


def test_commit_stage_crossing_convert_is_included_in_stage_one():
    # budget 20, costs 5 (CONVERT) / 1 (MAINTAIN), commit_batches=10: stage 1 target is 2.
    # A CONVERT ranked first is taken even though its cost exceeds the stage target.
    cost0 = np.array([5.0, 1.0, 1.0, 1.0])
    stage_new = np.zeros(4, dtype=bool)
    spend = _commit_stage(np.array([0, 1, 2, 3]), cost0, stage_new, 0.0, 20.0,
                          stop_at=_stage_stop(20.0, 1, 10))
    assert stage_new.tolist() == [True, False, False, False]
    assert spend == 5.0


def test_last_stage_has_no_target_and_fills_budget():
    cost0 = np.array([1.0] * 25)
    stage_new = np.zeros(25, dtype=bool)
    spend = _commit_stage(np.arange(25), cost0, stage_new, 0.0, 20.0,
                          stop_at=_stage_stop(20.0, 10, 10))
    assert np.isinf(_stage_stop(20.0, 10, 10))
    assert spend == 20.0 and stage_new.sum() == 20


def test_policy_selects_highest_ratio_convert_in_stage_one(monkeypatch):
    # Fake gradients: the first node (all inactive, so CONVERT cost 5) has the highest
    # ratio. With budget 20 and commit_batches=10 it must be committed in stage 1.
    G = _small_graph(seed=13)
    policy = CostatePolicy(G, budget=20.0, alpha_fair=0.0, horizon=1, sweeps=0,
                           future_control=False, commit_batches=10)

    def fake_objective(ga, X, A, D, C, M, pp, pm, qv, w, gamma_plan, w_terminal=None):
        H, n = C.shape
        gC = np.zeros((H, n))
        gM = np.zeros((H, n))
        gC[0] = np.arange(n, 0, -1, dtype=float)
        return 0.0, gC, gM, None

    monkeypatch.setattr(cp, "objective_and_grads", fake_objective)
    state = initial_state(G, [])
    actions = policy.choose_actions(state, np.random.default_rng(0))
    assert actions[policy.nodes[0]] == Action.CONVERT
    assert policy.budget_usage_log[-1] <= 20.0 + 1e-9

