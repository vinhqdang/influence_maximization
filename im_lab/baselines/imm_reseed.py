"""Budget-matched IMM adaptations that act EVERY round under a per-round budget B,
so that they can be compared with repeated_greedy and MF-BWI-Fair on the same
footing (CONVERT costs 5, MAINTAIN costs 1; see actions.py). Both variants use
the TRUE p_plus, exactly like repeated_greedy.

Variants:

"reseed"
    Each round, rank the inactive nodes by IMM and CONVERT the top floor(B/5) of
    them. IMM (imm.imm_select) is a one-shot seed selector that ignores the
    current active set, so it is run on the full graph with

        k_round = min(floor(B/5) + n_active, n)

    and the first floor(B/5) selected nodes that are currently inactive are
    converted, in IMM's selection order. If fewer are found, what is found is
    converted. This is an APPROXIMATION of "IMM conditioned on the current active
    set": the selection is not recomputed on the residual graph, and the
    n_active slack in k_round only guarantees that enough inactive candidates
    appear in IMM's ranking. When k_round reaches n, every inactive node is
    within budget anyway, so all inactive nodes are converted in node order
    (IMM's order is then irrelevant).

"reseed_maintain"
    Each round, first MAINTAIN active nodes (cost 1 each) until the budget is
    exhausted or every active node is covered, in descending order of
    out-degree weighted by p_plus (sum of p_plus over out-edges). Then spend the
    remaining budget on floor(remaining / 5) CONVERTs of inactive nodes, chosen
    by the same IMM ranking as "reseed".

Both variants go through simulator.simulate_step for the environment transition
and check the per-round budget invariant.
"""

from __future__ import annotations

import math

import networkx as nx
import numpy as np

from ..actions import ACTION_COST, Action
from ..simulator import simulate_step, true_params_from_graph
from .imm import imm_select

VARIANTS = ("reseed", "reseed_maintain")

_CONVERT_COST = ACTION_COST[Action.CONVERT]
_MAINTAIN_COST = ACTION_COST[Action.MAINTAIN]


def _affordable_count(amount: float, unit_cost: float) -> int:
    """floor(amount / unit_cost), tolerant of float round-off in the budget."""
    return max(0, int(math.floor(amount / unit_cost + 1e-9)))


def _imm_inactive_order(G, p_plus, state, m, epsilon, rng, n_active) -> list:
    """Up to m currently inactive nodes, in IMM selection order (see module
    docstring for the k_round rule)."""
    if m <= 0:
        return []
    n = G.number_of_nodes()
    if m + n_active >= n:
        # Every inactive node fits within the budget, so the order is irrelevant.
        return [v for v in G.nodes() if not state[v]][:m]
    selected = imm_select(G, p_plus, k=m + n_active, epsilon=epsilon, rng=rng)
    picked = [v for v in selected if not state[v]]
    return picked[:m]


def _out_weight(G, p_plus) -> dict:
    return {v: sum(p_plus[(v, w)] for w in G.successors(v)) for v in G.nodes()}


def choose_actions_imm_reseed(G, state, p_plus, budget, epsilon, rng, variant, out_weight=None) -> tuple[dict, float]:
    """One round of action selection for the given variant.

    Returns (actions: dict[node, Action], total_spend: float). The spend never
    exceeds `budget`.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown imm_reseed variant {variant!r}; expected one of {VARIANTS}")

    nodes = list(G.nodes())
    actions = {v: Action.NONE for v in nodes}
    n_active = sum(1 for v in nodes if state[v])
    spend = 0.0

    remaining = float(budget)
    if variant == "reseed_maintain":
        if out_weight is None:
            out_weight = _out_weight(G, p_plus)
        active_nodes = [v for v in nodes if state[v]]
        # Stable sort: ties keep node order.
        active_nodes.sort(key=lambda v: -out_weight[v])
        n_maint = min(len(active_nodes), _affordable_count(remaining, _MAINTAIN_COST))
        for v in active_nodes[:n_maint]:
            actions[v] = Action.MAINTAIN
            remaining -= _MAINTAIN_COST
            spend += _MAINTAIN_COST

    m = _affordable_count(remaining, _CONVERT_COST)
    for v in _imm_inactive_order(G, p_plus, state, m, epsilon, rng, n_active):
        actions[v] = Action.CONVERT
        spend += _CONVERT_COST

    assert spend <= budget + 1e-9, "imm_reseed budget invariant violated"
    return actions, spend


def run_imm_reseed(
    G: nx.DiGraph,
    true_beta: float,
    T: int,
    budget: float,
    variant: str,
    epsilon: float = 0.5,
    init_active=(),
    seed=None,
) -> dict:
    """End-to-end run of an IMM-reseed variant over T rounds of the REAL
    simulator (simulator.simulate_step), using the TRUE parameters of G.
    Returns the same keys as repeated_greedy.run_repeated_greedy."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown imm_reseed variant {variant!r}; expected one of {VARIANTS}")

    rng = np.random.default_rng(seed)
    p_plus, q = true_params_from_graph(G)
    out_weight = _out_weight(G, p_plus) if variant == "reseed_maintain" else None

    active = set(init_active)
    state = {v: (v in active) for v in G.nodes()}

    trajectory = [state]
    actions_history = []
    budget_usage_log = []
    for _t in range(T):
        actions, spend = choose_actions_imm_reseed(
            G, state, p_plus, budget, epsilon, rng, variant, out_weight=out_weight
        )
        assert spend <= budget + 1e-9, "imm_reseed budget invariant violated"
        budget_usage_log.append(spend)
        new_state, _obs = simulate_step(G, state, p_plus, q, true_beta, actions, rng)
        trajectory.append(new_state)
        actions_history.append(actions)
        state = new_state

    return {
        "trajectory": trajectory,
        "actions_history": actions_history,
        "budget_usage_log": budget_usage_log,
    }
