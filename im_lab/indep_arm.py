"""Independent-arm index policy (Killian / Mate style), used as a network-blind baseline.

Every node is treated as an independent 2-state restless arm. It keeps its own
Beta(alpha0, beta0) posteriors over its NATURAL (no-action) transition
probabilities

    a_v = P(0 -> 1 | NONE),     b_v = P(1 -> 0 | NONE),

updated only from the node's own observed state transitions in rounds where the
node received the NONE action. No network structure, no positive/backfire trials
and no mean-field field are used: the arm's kernel is (a_v, b_v) itself.

Each round the policy computes the closed-form Lagrangian index of every arm
(im_lab/closed_form_index.node_indices) with the same welfare reward weights as
MFBWIFair (im_lab/fairness.group_welfare_weights, same alpha_fair / u_floor /
welfare form), the same gamma and action costs, and allocates the budget the same
way MFBWIFair does: budget-matching by descending index, then a greedy fill of any
leftover budget by descending index.

Nothing in the default code path of any existing module depends on this file.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from . import closed_form_index
from .actions import ACTION_COST, Action
from .fairness import group_welfare_weights
from .graphs import group_of_map, group_sizes as graph_group_sizes
from .simulator import simulate_step, true_params_from_graph


class IndepArmPolicy:
    """Stateful independent-arm index policy. Interface mirrors MFBWIFair where it
    matters for the shared loop: choose_actions(state), observe_transitions(...),
    update_group_reach(state)."""

    def __init__(
        self,
        G: nx.DiGraph,
        budget: float,
        alpha_fair: float,
        gamma: float = 0.9,
        u_floor: float = 1e-3,
        welfare: str = "rahmattalabi",
        alpha0: float = 1.0,
        beta0: float = 1.0,
    ):
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma!r}")
        self.G = G
        self.budget = float(budget)
        self.alpha_fair = alpha_fair
        self.gamma = gamma
        self.u_floor = u_floor
        self.welfare = welfare
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)

        self.nodes = list(G.nodes())
        self.n = len(self.nodes)
        self.group_of = group_of_map(G)
        self.group_sizes = graph_group_sizes(G)
        self.nodes_by_group: dict = {g: [] for g in self.group_sizes}
        for v in self.nodes:
            self.nodes_by_group[self.group_of[v]].append(v)

        # Sufficient statistics per node: 0->1 trials/successes (inactive, NONE)
        # and 1->0 trials/successes (active, NONE).
        self.up_n = np.zeros(self.n)
        self.up_succ = np.zeros(self.n)
        self.dn_n = np.zeros(self.n)
        self.dn_succ = np.zeros(self.n)

        self.group_u_avg: dict = {}
        self.group_round_count: dict = {g: 0 for g in self.group_sizes}
        self.budget_usage_log: list = []
        self.lambda_star_log: list = []

    # ------------------------------------------------------------- posteriors

    def transition_means(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior means (a_v, b_v) of the natural transition probabilities."""
        a = (self.alpha0 + self.up_succ) / (self.alpha0 + self.beta0 + self.up_n)
        b = (self.alpha0 + self.dn_succ) / (self.alpha0 + self.beta0 + self.dn_n)
        return a, b

    def observe_transitions(self, prev_state: dict, actions: dict, new_state: dict) -> None:
        """Update each node's own (a_v, b_v) posterior from its state transition in
        a round where it received NONE. Rounds with CONVERT/MAINTAIN are skipped."""
        for i, v in enumerate(self.nodes):
            if actions.get(v, Action.NONE) != Action.NONE:
                continue
            if prev_state[v]:
                self.dn_n[i] += 1.0
                self.dn_succ[i] += 0.0 if new_state[v] else 1.0
            else:
                self.up_n[i] += 1.0
                self.up_succ[i] += 1.0 if new_state[v] else 0.0

    # ------------------------------------------------------------ fairness

    def _group_active_fraction(self, state: dict) -> dict:
        frac = {}
        for g, nodes in self.nodes_by_group.items():
            frac[g] = 0.0 if not nodes else sum(1 for v in nodes if state[v]) / len(nodes)
        return frac

    def update_group_reach(self, state: dict) -> None:
        frac = self._group_active_fraction(state)
        for g in self.group_sizes:
            c = self.group_round_count.get(g, 0)
            avg = self.group_u_avg.get(g, frac[g])
            self.group_u_avg[g] = (avg * c + frac[g]) / (c + 1)
            self.group_round_count[g] = c + 1

    # ------------------------------------------------------------- policy

    def choose_actions(self, state: dict, rng=None) -> dict:
        a, b = self.transition_means()

        if not self.group_u_avg:
            self.group_u_avg = self._group_active_fraction(state)
            self.group_round_count = {g: 1 for g in self.group_sizes}
        w = group_welfare_weights(
            self.group_sizes, self.group_u_avg, self.alpha_fair, self.u_floor, welfare=self.welfare,
        )
        s_arr = np.array([1.0 if state[v] else 0.0 for v in self.nodes])
        w_arr = np.array([w[self.group_of[v]] for v in self.nodes])

        cost_convert = float(ACTION_COST[Action.CONVERT])
        cost_maintain = float(ACTION_COST[Action.MAINTAIN])
        lam_star, action_is_paid, cost_arr, _gap, cost_if_paid, index_arr = (
            closed_form_index.solve_lambda_closed_form(
                s_arr, a, b, w_arr, self.budget, self.gamma, cost_convert, cost_maintain,
                return_indices=True,
            )
        )
        action_is_paid = action_is_paid.copy()
        total_spend = float(cost_arr.sum())

        # Same leftover fill as MFBWIFair: descending closed-form index.
        leftover = self.budget - total_spend
        if leftover > 1e-9:
            not_paid_idx = np.where(~action_is_paid)[0]
            order = sorted(not_paid_idx.tolist(), key=lambda i: index_arr[i], reverse=True)
            for i in order:
                c = float(cost_if_paid[i])
                if c <= leftover + 1e-9:
                    action_is_paid[i] = True
                    total_spend += c
                    leftover -= c

        assert total_spend <= self.budget + 1e-9, "IndepArm budget invariant violated"
        actions: dict = {}
        for i, v in enumerate(self.nodes):
            paid = bool(action_is_paid[i])
            if s_arr[i] == 0.0:
                actions[v] = Action.CONVERT if paid else Action.NONE
            else:
                actions[v] = Action.MAINTAIN if paid else Action.NONE
        self.budget_usage_log.append(total_spend)
        self.lambda_star_log.append(float(lam_star))
        return actions


def run_indep_arm(
    G: nx.DiGraph,
    true_beta: float,
    T: int,
    budget: float,
    alpha_fair: float,
    init_active=(),
    seed=None,
    **policy_kwargs,
) -> dict:
    """End-to-end run of IndepArmPolicy against the real simulator (T rounds).
    Same loop structure as im_lab/mf_bwi_fair.run_mf_bwi_fair. Returns trajectory
    (T+1 states) and the policy object."""
    rng = np.random.default_rng(seed)
    p_plus_true, q_true = true_params_from_graph(G)
    policy = IndepArmPolicy(G, budget=budget, alpha_fair=alpha_fair, **policy_kwargs)
    active = set(init_active)
    state = {v: (v in active) for v in G.nodes()}
    trajectory = [state]
    for _t in range(T):
        actions = policy.choose_actions(state, rng)
        new_state, _obs = simulate_step(G, state, p_plus_true, q_true, true_beta, actions, rng)
        policy.observe_transitions(state, actions, new_state)
        policy.update_group_reach(new_state)
        trajectory.append(new_state)
        state = new_state
    return {"trajectory": trajectory, "policy": policy}
