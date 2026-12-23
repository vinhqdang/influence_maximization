"""Tests for im_lab/baselines/repeated_greedy_recompute.py (RGR_S)."""

import networkx as nx
import numpy as np

from im_lab import graphs
from im_lab.actions import ACTION_COST, Action
from im_lab.baselines.repeated_greedy_recompute import (
    RecomputeVecGraph,
    run_repeated_greedy_recompute,
)
from im_lab.baselines.repeated_greedy_vec import _VecGraph
from im_lab.simulator import simulate_step, true_params_from_graph


def _small_random_graph(seed=1, n=12):
    G = graphs.erdos_renyi_graph(n, 0.3, num_groups=2, seed=seed)
    graphs.assign_true_parameters(G, p_plus_range=(0.2, 0.6), q_range=(0.1, 0.4), seed=seed)
    return G


def _state(nodes, period=3):
    return {v: (i % period == 0) for i, v in enumerate(nodes)}


def test_single_action_budget_selects_the_same_action_as_repeated_greedy_vec():
    # Budget 1: only a MAINTAIN (cost 1) is affordable, and after one selection nothing is left,
    # so both samplers can select at most one action in the round.
    G = _small_random_graph(seed=2, n=12)
    p_plus, q = true_params_from_graph(G)
    beta = 0.4
    nodes = list(G.nodes())
    state = _state(nodes)
    rg = _VecGraph(G, p_plus, q)
    rgr = RecomputeVecGraph(G, p_plus, q)
    n_nonempty = 0
    for seed in range(6):
        rng_a = np.random.default_rng(seed)
        rng_b = np.random.default_rng(seed)
        acts_rg, spend_rg = rg.choose_actions(state, beta, 1.0, rng_a, 2, 8)
        acts_rgr, spend_rgr, sel = rgr.choose_actions_recompute(state, beta, 1.0, rng_b, 2, 8)
        n_rg = sum(a != Action.NONE for a in acts_rg.values())
        n_rgr = sum(a != Action.NONE for a in acts_rgr.values())
        assert n_rg <= 1 and n_rgr <= 1
        assert n_rg == n_rgr == len(sel)
        assert acts_rg == acts_rgr
        assert spend_rg == spend_rgr
        # the same generator state is left behind: identical draws per round
        assert rng_a.random() == rng_b.random()
        n_nonempty += n_rgr
    assert n_nonempty > 0, "test graph gave no positive gain; the comparison would be vacuous"


def test_budget_is_never_exceeded():
    rng_master = np.random.default_rng(5)
    for trial in range(5):
        n = int(rng_master.integers(10, 20))
        G = graphs.erdos_renyi_graph(n, 0.25, num_groups=2, seed=trial)
        graphs.assign_true_parameters(G, seed=trial)
        beta = float(rng_master.uniform(0.0, 0.6))
        budget = float(rng_master.integers(1, 25))
        res = run_repeated_greedy_recompute(G, true_beta=beta, T=4, budget=budget, num_sims=4, seed=trial)
        assert len(res["budget_usage_log"]) == 4
        for spend in res["budget_usage_log"]:
            assert spend <= budget + 1e-9
        for actions in res["actions_history"]:
            cost = sum(ACTION_COST[a] for a in actions.values())
            assert cost <= budget + 1e-9
        # the selection log and the actions agree
        n_actions = [sum(a != Action.NONE for a in acts.values()) for acts in res["actions_history"]]
        assert n_actions == res["selections_per_round"]


def _brute_force_value(G, p_plus, q, beta, state, forced_nodes, R, rng):
    """Mean number of active nodes after two rounds of the REAL simulator: round 1 with the forced
    actions (CONVERT on inactive, MAINTAIN on active), round 2 with no action. Returns (mean, se)."""
    nodes = list(G.nodes())
    actions = {v: Action.NONE for v in nodes}
    for v in forced_nodes:
        actions[v] = Action.MAINTAIN if state[v] else Action.CONVERT
    counts = np.empty(R)
    for r in range(R):
        s1, _ = simulate_step(G, state, p_plus, q, beta, actions, rng)
        s2, _ = simulate_step(G, s1, p_plus, q, beta, {v: Action.NONE for v in nodes}, rng)
        counts[r] = sum(bool(s2[v]) for v in nodes)
    return float(counts.mean()), float(counts.std(ddof=1) / np.sqrt(R))


def test_recomputed_gain_matches_brute_force_monte_carlo():
    # tiny graph: 5 nodes, arcs with moderate probabilities, asymmetric backfire
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (4, 1), (2, 0)])
    rng_p = np.random.default_rng(11)
    p_plus = {e: float(rng_p.uniform(0.3, 0.7)) for e in G.edges()}
    q = {v: 0.2 for v in G.nodes()}
    beta = 0.5
    state = {0: True, 1: False, 2: False, 3: True, 4: False}
    beta_rg = RecomputeVecGraph(G, p_plus, q)
    x0 = beta_rg.state_vector(state)
    nodes = list(G.nodes())
    S_nodes = [1]          # already selected in this round: CONVERT node 1
    cand_nodes = [2, 4]    # candidates: CONVERT 2 (inactive) and CONVERT 4 (inactive)
    forced = np.zeros(beta_rg.n, dtype=bool)
    for v in S_nodes:
        forced[beta_rg.index[v]] = True
    cand = np.array([beta_rg.index[v] for v in cand_nodes], dtype=np.intp)

    S = 20000
    samples = beta_rg.draw_samples(np.random.default_rng(3), 2, S)
    base_val, gains = beta_rg.forced_gains(x0, forced, cand, beta, samples, 2)

    rng = np.random.default_rng(4)
    R = 20000
    f_s, se_s = _brute_force_value(G, p_plus, q, beta, state, S_nodes, R, rng)
    assert abs(base_val - f_s) < 5 * se_s + 1e-9, (base_val, f_s, se_s)
    for j, v in enumerate(cand_nodes):
        f_sv, se_sv = _brute_force_value(G, p_plus, q, beta, state, S_nodes + [v], R, rng)
        se_gain = np.hypot(se_s, se_sv)
        bf_gain = f_sv - f_s
        assert abs(gains[j] - bf_gain) < 5 * se_gain + 0.02, (v, gains[j], bf_gain, se_gain)


def test_first_selection_equals_top_ranked_affordable_candidate():
    G = _small_random_graph(seed=7, n=14)
    p_plus, q = true_params_from_graph(G)
    beta = 0.3
    nodes = list(G.nodes())
    state = _state(nodes, period=4)
    budget = 30.0
    rg = _VecGraph(G, p_plus, q)
    rgr = RecomputeVecGraph(G, p_plus, q)

    # RepeatedGreedyVec's own gains and ranking, same generator seed
    x0 = rg.state_vector(state)
    _base, gains_rg = rg.candidate_gains(x0, beta, 2, 8, np.random.default_rng(9))
    cost = np.where(x0, ACTION_COST[Action.MAINTAIN], ACTION_COST[Action.CONVERT]).astype(float)
    ratio = gains_rg / cost
    affordable = cost <= budget
    cand_ok = np.flatnonzero((ratio > 0) & affordable)
    assert cand_ok.size > 0
    top_rg = int(cand_ok[np.argmax(ratio[cand_ok])])

    _acts, _spend, sel = rgr.choose_actions_recompute(
        state, beta, budget, np.random.default_rng(9), 2, 8)
    assert sel, "RGR selected nothing although RG has a positive affordable candidate"
    assert sel[0][0] == top_rg
    assert np.isclose(sel[0][1], gains_rg[top_rg])


def test_empty_selection_reduces_to_candidate_gains():
    G = _small_random_graph(seed=3, n=10)
    p_plus, q = true_params_from_graph(G)
    rg = _VecGraph(G, p_plus, q)
    rgr = RecomputeVecGraph(G, p_plus, q)
    x0 = rg.state_vector(_state(list(G.nodes())))
    base_rg, gains_rg = rg.candidate_gains(x0, 0.5, 2, 6, np.random.default_rng(1))
    samples = rgr.draw_samples(np.random.default_rng(1), 2, 6)
    cand = np.arange(rgr.n)
    base_r, gains_r = rgr.forced_gains(x0, np.zeros(rgr.n, dtype=bool), cand, 0.5, samples, 2)
    assert base_r == base_rg
    assert np.array_equal(gains_r, gains_rg)
