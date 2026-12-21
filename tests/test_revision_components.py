"""Tests for the revision components: im_lab/simulator_misspec.py and im_lab/indep_arm.py.
These modules are additions; the existing modules are untouched."""

import networkx as nx
import numpy as np

from im_lab import graphs
from im_lab.actions import Action
from im_lab.indep_arm import IndepArmPolicy, run_indep_arm
from im_lab.simulator import simulate_step, true_params_from_graph
from im_lab.simulator_misspec import MisspecStepper, simulate_step_misspec


def _small_graph(seed=0):
    H = nx.gnp_random_graph(40, 0.15, seed=seed)
    G = graphs._to_digraph_both_directions(H)
    graphs.assign_true_parameters(G, p_plus_range=(0.1, 0.3), q_range=(0.05, 0.2), seed=seed)
    for v in G.nodes():
        G.nodes[v]["group"] = int(v % 2)
    return G


def _random_actions(G, state, rng):
    acts = {}
    for v in G.nodes():
        r = rng.random()
        if state[v]:
            acts[v] = Action.MAINTAIN if r < 0.2 else Action.NONE
        else:
            acts[v] = Action.CONVERT if r < 0.1 else Action.NONE
    return acts


def test_misspec_none_variant_matches_base_simulator_exactly():
    G = _small_graph(1)
    p, q = true_params_from_graph(G)
    beta = 0.4
    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(7)
    state_a = {v: (v < 5) for v in G.nodes()}
    state_b = dict(state_a)
    stepper = MisspecStepper(G, p, q, beta, variant="none", init_state=state_b)
    for _ in range(15):
        acts = _random_actions(G, state_a, np.random.default_rng(123))
        state_a, obs_a = simulate_step(G, state_a, p, q, beta, acts, rng_a)
        state_b, obs_b = stepper(state_b, acts, rng_b)
        assert state_a == state_b
        assert obs_a == obs_b


def test_lapse_variant_with_zero_recovery_equals_base():
    G = _small_graph(2)
    p, q = true_params_from_graph(G)
    q0 = {v: 0.0 for v in G.nodes()}
    beta = 0.3
    rng_a = np.random.default_rng(5)
    rng_b = np.random.default_rng(5)
    state = {v: (v < 4) for v in G.nodes()}
    stepper = MisspecStepper(G, p, q0, beta, variant="lapse", init_state=state)
    acts = {v: Action.NONE for v in G.nodes()}
    for _ in range(10):
        a, _ = simulate_step(G, state, p, q0, beta, acts, rng_a)
        b, _ = stepper(state, acts, rng_b)
        assert a == b
        state = a


def test_dose_variant_with_zero_beta_equals_base():
    G = _small_graph(3)
    p, q = true_params_from_graph(G)
    rng_a = np.random.default_rng(9)
    rng_b = np.random.default_rng(9)
    state = {v: (v < 6) for v in G.nodes()}
    acts = {v: Action.NONE for v in G.nodes()}
    a, oa = simulate_step(G, state, p, q, 0.0, acts, rng_a)
    b, ob, _ = simulate_step_misspec(G, state, p, q, 0.0, acts, rng_b, variant="dose")
    assert a == b and oa == ob


def test_durations_count_consecutive_active_rounds():
    G = _small_graph(4)
    p, q = true_params_from_graph(G)
    rng = np.random.default_rng(0)
    state = {v: False for v in G.nodes()}
    dur = {v: 0 for v in G.nodes()}
    acts = {v: Action.NONE for v in G.nodes()}
    # Force node 0 active, then keep it MAINTAINed for two rounds: duration must grow.
    state[0] = True
    dur[0] = 1
    for expected in (2, 3):
        acts[0] = Action.MAINTAIN
        state, _obs, dur = simulate_step_misspec(G, state, p, q, 0.3, acts, rng, variant="lapse",
                                                 durations=dur)
        assert state[0] and dur[0] == expected


def test_indep_arm_budget_respected_and_counts_only_none_rounds():
    G = _small_graph(5)
    pol = IndepArmPolicy(G, budget=20.0, alpha_fair=0.0)
    p, q = true_params_from_graph(G)
    rng = np.random.default_rng(11)
    state = {v: False for v in G.nodes()}
    total_none_obs = 0
    for _ in range(6):
        acts = pol.choose_actions(state)
        assert sum(5 if a == Action.CONVERT else (1 if a == Action.MAINTAIN else 0)
                   for a in acts.values()) <= 20.0 + 1e-9
        new_state, _obs = simulate_step(G, state, p, q, 0.2, acts, rng)
        before = pol.up_n.sum() + pol.dn_n.sum()
        pol.observe_transitions(state, acts, new_state)
        total_none_obs += (pol.up_n.sum() + pol.dn_n.sum()) - before
        pol.update_group_reach(new_state)
        state = new_state
    # Each NONE action contributes at most one transition observation per round.
    assert 0 < total_none_obs <= 6 * G.number_of_nodes()


def test_indep_arm_run_returns_full_trajectory():
    G = _small_graph(6)
    res = run_indep_arm(G, true_beta=0.2, T=5, budget=20.0, alpha_fair=0.0, seed=3)
    assert len(res["trajectory"]) == 6
    assert all(set(s.keys()) == set(G.nodes()) for s in res["trajectory"])
