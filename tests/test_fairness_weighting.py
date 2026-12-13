"""Tests for im_lab.fairness.group_welfare_weights (per-node marginal welfare weights)
and its wiring through MFBWIFair / run_mf_bwi_fair.

See im_lab/fairness.py's module docstring for the derivation being checked:
Rahmattalabi et al.'s per-node marginal is u_g^(alpha-1) (or 1/u_g), independent of
N_g; the group_egalitarian form divides it by N_g.
"""

from __future__ import annotations

import pytest

from im_lab import graphs
from im_lab.fairness import group_welfare_weights
from im_lab.mf_bwi_fair import MFBWIFair, run_mf_bwi_fair
from im_lab.simulator import count_active

ALPHAS = (0.0, -2.0, 0.5, 1.0)


def test_rahmattalabi_weights_match_per_node_marginal():
    """w_g = u_g^(alpha-1) for alpha != 0 and 1/u_g for alpha == 0."""
    group_sizes = {0: 20, 1: 60}
    u_g = {0: 0.3, 1: 0.8}
    for alpha in ALPHAS:
        w = group_welfare_weights(group_sizes, u_g, alpha, welfare="rahmattalabi")
        for g in group_sizes:
            expected = 1.0 / u_g[g] if alpha == 0.0 else u_g[g] ** (alpha - 1.0)
            assert w[g] == pytest.approx(expected, rel=1e-12)


def test_rahmattalabi_weights_do_not_depend_on_group_size():
    """Two groups with identical u_g but different N_g get identical weights."""
    group_sizes = {"a": 20, "b": 60}
    u_g = {"a": 0.5, "b": 0.5}
    for alpha in ALPHAS:
        w = group_welfare_weights(group_sizes, u_g, alpha, welfare="rahmattalabi")
        assert w["a"] == pytest.approx(w["b"], rel=1e-12)


def test_group_egalitarian_is_rahmattalabi_divided_by_group_size():
    group_sizes = {0: 20, 1: 40, 2: 60}
    u_g = {0: 0.3, 1: 0.7, 2: 0.9}
    for alpha in ALPHAS:
        w_r = group_welfare_weights(group_sizes, u_g, alpha, welfare="rahmattalabi")
        w_e = group_welfare_weights(group_sizes, u_g, alpha, welfare="group_egalitarian")
        for g, size in group_sizes.items():
            assert w_e[g] == pytest.approx(w_r[g] / size, rel=1e-12)


def test_weights_favour_worse_off_group():
    """The lower-reach group gets the higher marginal weight under both forms
    (here the ratio is large enough that the N_g division does not flip it)."""
    group_sizes = {"a": 20, "b": 60}
    u_g = {"a": 0.3, "b": 0.95}
    for welfare in ("rahmattalabi", "group_egalitarian"):
        w = group_welfare_weights(group_sizes, u_g, 0.0, welfare=welfare)
        assert w["a"] > w["b"]


def test_invalid_welfare_raises_value_error():
    with pytest.raises(ValueError):
        group_welfare_weights({0: 10}, {0: 0.5}, 0.0, welfare="population")


def test_policy_rejects_invalid_welfare():
    G = graphs.erdos_renyi_graph(10, 0.3, num_groups=2, seed=1)
    graphs.assign_true_parameters(G, seed=1)
    with pytest.raises(ValueError):
        MFBWIFair(G, budget=5.0, alpha_fair=0.0, welfare="nope")


def test_group_egalitarian_end_to_end_smoke_run():
    G = graphs.stochastic_block_model_graph([8, 16], p_in=0.3, p_out=0.03, seed=7)
    graphs.assign_true_parameters(G, seed=7)
    budget, T = 6.0, 5
    result = run_mf_bwi_fair(
        G, true_beta=0.1, T=T, budget=budget, alpha_fair=0.0, seed=7,
        welfare="group_egalitarian",
    )
    assert len(result["trajectory"]) == T + 1
    for spend in result["budget_usage_log"]:
        assert spend <= budget + 1e-9
    assert count_active(result["trajectory"][-1]) >= 0
