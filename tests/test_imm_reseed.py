import networkx as nx
import numpy as np
import pytest

from im_lab import graphs
from im_lab.actions import ACTION_COST, Action
from im_lab.baselines.imm import imm_select
from im_lab.baselines.imm_reseed import (
    VARIANTS,
    choose_actions_imm_reseed,
    run_imm_reseed,
)
from im_lab.simulator import true_params_from_graph


def _sbm(seed=3):
    G = graphs.stochastic_block_model_graph([15, 15], p_in=0.2, p_out=0.03, seed=seed)
    graphs.assign_true_parameters(G, p_plus_range=(0.08, 0.25), q_range=(0.05, 0.2), seed=seed)
    return G


def _assert_actions_valid(actions, state):
    for v, a in actions.items():
        if a == Action.CONVERT:
            assert not state[v], f"CONVERT on active node {v}"
        elif a == Action.MAINTAIN:
            assert state[v], f"MAINTAIN on inactive node {v}"


def _spend(actions):
    return sum(ACTION_COST[a] for a in actions.values())


@pytest.mark.parametrize("variant", VARIANTS)
def test_run_end_to_end_respects_budget_every_round(variant):
    G = _sbm(seed=3)
    budget = 23.0  # not a multiple of 5, so floor(B/5) rounding is exercised
    T = 5
    res = run_imm_reseed(G, true_beta=0.2, T=T, budget=budget, variant=variant,
                         epsilon=0.5, init_active=(0, 1), seed=4)

    assert len(res["trajectory"]) == T + 1
    assert len(res["actions_history"]) == T
    assert len(res["budget_usage_log"]) == T
    for t, actions in enumerate(res["actions_history"]):
        total = _spend(actions)
        assert total <= budget + 1e-9
        assert abs(total - res["budget_usage_log"][t]) < 1e-9
        _assert_actions_valid(actions, res["trajectory"][t])


def test_reseed_converts_at_most_floor_b_over_5_inactive_nodes():
    G = _sbm(seed=5)
    p_plus, _q = true_params_from_graph(G)
    nodes = list(G.nodes())
    state = {v: (i < 3) for i, v in enumerate(nodes)}  # 3 active, 27 inactive
    budget = 23.0
    actions, spend = choose_actions_imm_reseed(
        G, state, p_plus, budget, 0.5, np.random.default_rng(0), "reseed"
    )
    converts = [v for v, a in actions.items() if a == Action.CONVERT]
    assert len(converts) == int(budget // 5) == 4
    assert all(not state[v] for v in converts)
    assert all(actions[v] == Action.NONE for v in nodes if state[v])
    assert spend == 20.0 <= budget


def test_reseed_order_follows_imm_selection_order():
    G = _sbm(seed=6)
    p_plus, _q = true_params_from_graph(G)
    nodes = list(G.nodes())
    state = {v: (i < 2) for i, v in enumerate(nodes)}
    budget = 15.0
    m, n_active = 3, 2
    k_round = min(m + n_active, G.number_of_nodes())

    expected = [v for v in imm_select(G, p_plus, k=k_round, epsilon=0.5,
                                      rng=np.random.default_rng(42)) if not state[v]][:m]
    actions, _ = choose_actions_imm_reseed(
        G, state, p_plus, budget, 0.5, np.random.default_rng(42), "reseed"
    )
    converts = [v for v in nodes if actions[v] == Action.CONVERT]
    assert sorted(converts) == sorted(expected)
    assert len(converts) == m


def test_reseed_maintain_maintains_first_by_weighted_out_degree():
    G = _sbm(seed=7)
    p_plus, _q = true_params_from_graph(G)
    nodes = list(G.nodes())
    state = {v: (i in (0, 5, 9, 20)) for i, v in enumerate(nodes)}  # 4 active
    active = [v for v in nodes if state[v]]
    weight = {v: sum(p_plus[(v, w)] for w in G.successors(v)) for v in nodes}
    expected_order = sorted(active, key=lambda v: -weight[v])

    # Budget 12: maintain all 4 actives (cost 4), leaving 8 -> one CONVERT.
    actions, spend = choose_actions_imm_reseed(
        G, state, p_plus, 12.0, 0.5, np.random.default_rng(1), "reseed_maintain"
    )
    assert all(actions[v] == Action.MAINTAIN for v in active)
    assert sum(1 for v in nodes if actions[v] == Action.CONVERT) == 1
    assert spend == 9.0

    # Budget 3: only the 3 highest-weight actives can be maintained; nothing left to convert.
    actions, spend = choose_actions_imm_reseed(
        G, state, p_plus, 3.0, 0.5, np.random.default_rng(1), "reseed_maintain"
    )
    maintained = [v for v in nodes if actions[v] == Action.MAINTAIN]
    assert sorted(maintained) == sorted(expected_order[:3])
    assert not any(a == Action.CONVERT for a in actions.values())
    assert spend == 3.0


def test_reseed_maintain_budget_never_exceeded_for_many_budgets():
    G = _sbm(seed=8)
    p_plus, _q = true_params_from_graph(G)
    nodes = list(G.nodes())
    state = {v: (i % 3 == 0) for i, v in enumerate(nodes)}
    for budget in (0.0, 1.0, 4.0, 5.0, 7.0, 12.0, 30.0, 100.0):
        for variant in VARIANTS:
            actions, spend = choose_actions_imm_reseed(
                G, state, p_plus, budget, 0.5, np.random.default_rng(2), variant
            )
            assert spend <= budget + 1e-9
            assert _spend(actions) == spend
            _assert_actions_valid(actions, state)


def test_unknown_variant_raises():
    G = _sbm(seed=9)
    with pytest.raises(ValueError):
        run_imm_reseed(G, true_beta=0.1, T=2, budget=10.0, variant="nonsense", seed=0)


def test_small_graph_with_budget_covering_all_inactive_converts_everything_inactive():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2), (2, 0)])
    p_plus = {e: 0.5 for e in G.edges()}
    state = {0: True, 1: False, 2: False}
    actions, spend = choose_actions_imm_reseed(
        G, state, p_plus, 10.0, 0.5, np.random.default_rng(0), "reseed"
    )
    assert actions[1] == Action.CONVERT and actions[2] == Action.CONVERT
    assert actions[0] == Action.NONE
    assert spend == 10.0
