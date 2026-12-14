import networkx as nx
import numpy as np

from im_lab import graphs
from im_lab.actions import ACTION_COST, Action
from im_lab.baselines.repeated_greedy import _rollout_value
from im_lab.baselines.repeated_greedy_vec import _VecGraph, run_repeated_greedy_vec
from im_lab.simulator import simulate_step, true_params_from_graph


def _small_random_graph(seed=1, n=12):
    G = graphs.erdos_renyi_graph(n, 0.3, num_groups=2, seed=seed)
    graphs.assign_true_parameters(G, p_plus_range=(0.2, 0.6), q_range=(0.1, 0.4), seed=seed)
    return G


def _assert_actions_valid(actions, state):
    for v, a in actions.items():
        if a == Action.CONVERT:
            assert not state[v], f"CONVERT on active node {v}"
        elif a == Action.MAINTAIN:
            assert state[v], f"MAINTAIN on inactive node {v}"


def test_one_step_marginals_match_simulator():
    G = _small_random_graph(seed=1, n=12)
    p_plus, q = true_params_from_graph(G)
    beta = 0.5
    nodes = list(G.nodes())
    state = {v: (i % 3 == 0) for i, v in enumerate(nodes)}

    inactive_nodes = [v for v in nodes if not state[v]]
    active_nodes = [v for v in nodes if state[v]]
    forced_conv = inactive_nodes[0]
    forced_maint = active_nodes[0]
    actions = {v: Action.NONE for v in nodes}
    actions[forced_conv] = Action.CONVERT
    actions[forced_maint] = Action.MAINTAIN

    vg = _VecGraph(G, p_plus, q)
    x0 = vg.state_vector(state)
    R = 20000
    rng = np.random.default_rng(0)
    X = np.broadcast_to(x0, (R, vg.n)).copy()
    conv = np.zeros((R, vg.n), dtype=bool)
    maint = np.zeros((R, vg.n), dtype=bool)
    conv[:, vg.index[forced_conv]] = True
    maint[:, vg.index[forced_maint]] = True
    U1 = rng.random((R, vg.E))
    U2 = rng.random((R, vg.E))
    U3 = rng.random((R, vg.n))
    vec_next = vg.step(X, conv, maint, U1, U2, U3, beta)
    vec_marg = vec_next.mean(axis=0)

    sim_rng = np.random.default_rng(1)
    counts = np.zeros(vg.n)
    for _ in range(R):
        new_state, _obs = simulate_step(G, state, p_plus, q, beta, actions, sim_rng)
        counts += np.array([new_state[v] for v in nodes], dtype=float)
    sim_marg = counts / R

    assert np.max(np.abs(vec_marg - sim_marg)) < 0.02


def test_step_forced_actions_only_apply_to_matching_state():
    # Deterministic: p=1 on every edge, q=0, beta=0.
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2)])
    G.add_node(3)  # no in-edges: exercises the reduceat-empty-segment guard
    p_plus = {(0, 1): 1.0, (1, 2): 1.0}
    q = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    vg = _VecGraph(G, p_plus, q)

    X = np.array([[True, False, False, False]])
    conv = np.array([[False, False, False, True]])     # CONVERT node 3 (inactive)
    maint = np.array([[True, False, False, False]])    # MAINTAIN node 0 (active)
    Xn = vg.step(X, conv, maint, np.zeros(vg.E), np.zeros(vg.E), np.zeros(vg.n), beta=0.0)
    # node 1 receives a successful positive trial from active node 0; node 2 has
    # an inactive in-neighbour only; node 3 is converted; node 0 stays active.
    assert Xn.tolist() == [[True, True, False, True]]

    # Node 0 is active and recovers deterministically (q=1, U3=0 < q). A forced
    # CONVERT on an active node must be ignored, so node 0 deactivates.
    vg.q[0] = 1.0
    conv2 = np.array([[True, False, False, False]])
    Xn2 = vg.step(X, conv2, np.zeros_like(conv2), np.zeros(vg.E), np.zeros(vg.E), np.zeros(vg.n), beta=0.0)
    assert not Xn2[0, 0]
    # Symmetrically, a forced MAINTAIN on an inactive node is ignored: node 2
    # (inactive, no active in-neighbour) stays inactive.
    maint2 = np.array([[False, False, True, False]])
    Xn3 = vg.step(X, np.zeros_like(maint2), maint2, np.zeros(vg.E), np.zeros(vg.E), np.zeros(vg.n), beta=0.0)
    assert not Xn3[0, 2]


def test_gains_match_scalar_rollout_gains():
    G = graphs.stochastic_block_model_graph([4, 4], p_in=0.5, p_out=0.1, seed=2)
    graphs.assign_true_parameters(G, p_plus_range=(0.2, 0.5), q_range=(0.1, 0.3), seed=2)
    p_plus, q = true_params_from_graph(G)
    beta = 0.2
    lookahead, num_sims = 2, 4000
    state = {v: (i < 2) for i, v in enumerate(G.nodes())}

    vg = _VecGraph(G, p_plus, q)
    _base, vec_gains = vg.candidate_gains(
        vg.state_vector(state), beta, lookahead, num_sims, np.random.default_rng(3)
    )

    none = {v: Action.NONE for v in G.nodes()}
    rng = np.random.default_rng(4)
    ref_sims = 20000
    base = _rollout_value(G, state, none, none, p_plus, q, beta, lookahead, ref_sims, rng)
    ref_gains = []
    for v in G.nodes():
        acts = dict(none)
        acts[v] = Action.MAINTAIN if state[v] else Action.CONVERT
        ref_gains.append(_rollout_value(G, state, acts, none, p_plus, q, beta, lookahead, ref_sims, rng) - base)

    assert np.max(np.abs(np.array(ref_gains) - vec_gains)) < 0.05


def _chain_graph_deterministic():
    # p=1, q=0, beta=0: an active node's out-neighbours activate and nothing
    # deactivates, so every candidate's gain is a deterministic function of state.
    G = nx.DiGraph()
    G.add_nodes_from(range(5))
    G.add_edges_from([(0, 1), (1, 2)])
    p_plus = {(0, 1): 1.0, (1, 2): 1.0}
    q = {v: 0.0 for v in G.nodes()}
    for (u, v), p in p_plus.items():
        G.edges[u, v]["p_plus"] = p
    for v, qv in q.items():
        G.nodes[v]["q"] = qv
    return G, p_plus, q


def test_decision_rule_stable_ties_stop_and_skip(monkeypatch):
    G, p_plus, q = _chain_graph_deterministic()
    vg = _VecGraph(G, p_plus, q)
    # Nodes 0 and 1 active (MAINTAIN, cost 1); 2, 3, 4 inactive (CONVERT, cost 5).
    state = {0: True, 1: True, 2: False, 3: False, 4: False}

    # Ratios: node0 = 2.0 (cost 1), node1 = 2.0 (cost 1), node2 = 10/5 = 2.0 (cost 5),
    # node3 = 3/5 = 0.6 (cost 5), node4 = 0 (ratio 0 -> stop).
    fixed_gains = np.array([2.0, 2.0, 10.0, 3.0, 0.0])
    monkeypatch.setattr(vg, "candidate_gains", lambda *a, **k: (0.0, fixed_gains.copy()))

    # Budget 7: node0 (rem 6), node1 (rem 5), node2 affordable (rem 0). Ties broken by node order.
    actions, spend = vg.choose_actions(state, 0.0, 7.0, np.random.default_rng(0))
    assert actions[0] == Action.MAINTAIN and actions[1] == Action.MAINTAIN
    assert actions[2] == Action.CONVERT
    assert actions[3] == Action.NONE and actions[4] == Action.NONE
    assert spend == 7.0

    # Budget 6: node2 (cost 5) is unaffordable after node0 and node1 (rem 4) -> skipped;
    # node3 also skipped; node4 stops the loop.
    actions, spend = vg.choose_actions(state, 0.0, 6.0, np.random.default_rng(0))
    assert actions[0] == Action.MAINTAIN and actions[1] == Action.MAINTAIN
    assert actions[2] == Action.NONE and actions[3] == Action.NONE
    assert spend == 2.0


def test_decision_rule_stops_at_first_nonpositive_ratio(monkeypatch):
    G, p_plus, q = _chain_graph_deterministic()
    vg = _VecGraph(G, p_plus, q)
    state = {0: True, 1: True, 2: False, 3: False, 4: False}
    # Positive node0, then a zero-ratio node1, then a positive-looking but
    # lower-ranked node that must NOT be reached because the loop stops at node1.
    # Ratios: node0 = 2.0, node1 = 0.0, node2 = -1.0 (cost 5), node3 = -0.5, node4 = 0.
    fixed_gains = np.array([2.0, 0.0, -5.0, -2.5, 0.0])
    monkeypatch.setattr(vg, "candidate_gains", lambda *a, **k: (0.0, fixed_gains.copy()))
    actions, spend = vg.choose_actions(state, 0.0, 100.0, np.random.default_rng(0))
    assert actions[0] == Action.MAINTAIN
    assert all(actions[v] == Action.NONE for v in (1, 2, 3, 4))
    assert spend == 1.0


def test_budget_never_exceeded_on_deterministic_graph():
    G, p_plus, q = _chain_graph_deterministic()
    rng = np.random.default_rng(0)
    for budget in (0.0, 1.0, 4.0, 5.0, 6.0, 9.0, 12.0, 50.0):
        for init in ((), (0,), (0, 1)):
            res = run_repeated_greedy_vec(
                G, true_beta=0.0, T=4, budget=budget, init_active=init, seed=int(rng.integers(1 << 30)),
            )
            for t, actions in enumerate(res["actions_history"]):
                total = sum(ACTION_COST[a] for a in actions.values())
                assert total <= budget + 1e-9
                _assert_actions_valid(actions, res["trajectory"][t])
            assert all(s <= budget + 1e-9 for s in res["budget_usage_log"])


def test_run_end_to_end_on_sbm_respects_budget_every_round():
    G = graphs.stochastic_block_model_graph([10, 10], p_in=0.25, p_out=0.05, seed=5)
    graphs.assign_true_parameters(G, p_plus_range=(0.1, 0.4), q_range=(0.05, 0.2), seed=5)
    budget = 12.0
    T = 5
    res = run_repeated_greedy_vec(G, true_beta=0.2, T=T, budget=budget, init_active=(0,), seed=7)

    assert len(res["trajectory"]) == T + 1
    assert len(res["actions_history"]) == T
    assert len(res["budget_usage_log"]) == T
    for t, actions in enumerate(res["actions_history"]):
        total = sum(ACTION_COST[a] for a in actions.values())
        assert total <= budget + 1e-9
        assert abs(total - res["budget_usage_log"][t]) < 1e-9
        _assert_actions_valid(actions, res["trajectory"][t])


def test_chunking_does_not_change_results():
    G = graphs.stochastic_block_model_graph([8, 8], p_in=0.3, p_out=0.05, seed=9)
    graphs.assign_true_parameters(G, p_plus_range=(0.1, 0.4), q_range=(0.05, 0.3), seed=9)
    p_plus, q = true_params_from_graph(G)
    vg = _VecGraph(G, p_plus, q)
    state = {v: (i % 4 == 0) for i, v in enumerate(G.nodes())}
    x0 = vg.state_vector(state)

    _b1, g_small = vg.candidate_gains(x0, 0.2, 2, 3, np.random.default_rng(21), chunk_size=1)
    _b2, g_large = vg.candidate_gains(x0, 0.2, 2, 3, np.random.default_rng(21), chunk_size=10_000)
    assert np.array_equal(g_small, g_large)

    a1, s1 = vg.choose_actions(state, 0.2, 15.0, np.random.default_rng(5), 2, 3, chunk_size=1)
    a2, s2 = vg.choose_actions(state, 0.2, 15.0, np.random.default_rng(5), 2, 3, chunk_size=10_000)
    assert a1 == a2 and s1 == s2

    r1 = run_repeated_greedy_vec(G, 0.2, 3, 15.0, seed=11, chunk_size=1)
    r2 = run_repeated_greedy_vec(G, 0.2, 3, 15.0, seed=11, chunk_size=10_000)
    assert r1["trajectory"] == r2["trajectory"]
    assert r1["actions_history"] == r2["actions_history"]
