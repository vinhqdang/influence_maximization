"""TwoStepPolicy: exact two-round objective and greedy first-round selection.

The policy evaluates the expected reward of two rounds exactly under the layered
transition rule of im_lab/simulator.py, with no mean-field closure of the in-neighbour
states. Per node v, over its in-neighbours u (x = activation probabilities):

    A_v(x) = prod_u (1 - pp_uv x_u)                 no positive trial succeeds
    J_v(x) = prod_u (1 - r_uv x_u),  r = pp + pm - pp pm
                                                    no positive AND no backfire trial succeeds
    phi_v(x) = 1 - A_v(x)                           an inactive node activates
    sig_v(x) = 1 - A_v(x) + (1 - q_v) J_v(x)        an active node stays active

Positive trials (pp) and backfire trials (pm) are independent per edge, and recovery
trials are per node, so the probability that an active node stays active is exactly
P(some positive success) + P(no positive success, no recovery, no backfire success),
which is sig_v above. The product J_v is the joint term; costate_policy.py uses
D_v A_v instead, which equals J_v only when beta = 0.

First round: a set Z of nodes receives an action (CONVERT if inactive, MAINTAIN if
active), which makes them active with probability 1. Every other node follows the
no-action law, so x1_v = 1 for v in Z, sig_v(s) if s_v = 1 and phi_v(s) otherwise.
Second round: no action, so x2_v = x1_v sig_v(x1) + (1 - x1_v) phi_v(x1). The objective is

    F(Z) = sum_v w_v x1_v + gamma sum_v omega_v x2_v.

Node activations at round 1 are independent given (s, Z), so the expectation of x2
depends only on the marginals x1 and F is multilinear in x1. The gain of adding v to Z
is therefore exactly g_v (1 - x1_v), where g_v = dF/dx1_v is evaluated at the current
x1 (the coefficient of x1_v does not depend on x1_v itself).

omega (terminal weights) is w for terminal="none" and max(index_gap fixed point, 0)
for terminal="index_gap", computed as in costate_policy.CostatePolicy.

CostateJointPolicy is CostatePolicy with the same J_v term in the costate forward map
and its gradients (S = 1 - A + (1 - q) J). It is a separate class so that
costate_policy.py stays unchanged.
"""

from __future__ import annotations

import numpy as np

from .actions import Action
from .closed_form_index import solve_lambda_closed_form
from .costate_policy import (
    _C_COST, _M_COST, TERMINAL_MODES, CostatePolicy, _commit_stage, _linear_maximisation,
    _stage_stop, index_gap,
)
from .fairness import group_welfare_weights
from .mf_bwi_fair import MFBWIFair, _field_probs

_EPS = 1e-12


def _joint_rate(pp, pm):
    """r_uv = pp + pm - pp pm: probability that a positive or a backfire trial succeeds."""
    return pp + pm - pp * pm


def _prod_in(ga, x, p):
    """Per destination node v: prod over in-edges (u -> v) of (1 - p_uv x_u)."""
    with np.errstate(divide="ignore"):
        logs = np.log1p(-np.clip(p * x[ga.src], 0.0, 1.0))
        return np.exp(np.bincount(ga.dst, weights=logs, minlength=ga.n))


def _phi_sig(ga, x, pp, r, qv):
    """(phi, sig, A, J) at the activation vector x (see module docstring)."""
    A = _prod_in(ga, x, pp)
    J = _prod_in(ga, x, r)
    phi = 1.0 - A
    sig = 1.0 - A + (1.0 - qv) * J
    return phi, sig, A, J


def first_round_probs(ga, s, Z, pp, pm, qv):
    """x1: probability that each node is active after round 1, for first-round set Z
    (boolean mask). Nodes in Z are forced active; others follow the no-action law from s."""
    s = np.asarray(s, dtype=float)
    r = _joint_rate(pp, pm)
    phi_s, sig_s, _, _ = _phi_sig(ga, s, pp, r, qv)
    natural = np.where(s > 0.5, sig_s, phi_s)
    return np.where(np.asarray(Z, dtype=bool), 1.0, natural)


def twostep_objective(ga, s, x1, pp, pm, qv, w, omega, gamma):
    """Exact two-round objective F = sum_v w_v x1_v + gamma sum_v omega_v x2_v.

    x1 is the round-1 activation vector (see first_round_probs). s, the observed state,
    is not needed once x1 is given and is accepted for signature symmetry.
    Returns (F, x2)."""
    x1 = np.asarray(x1, dtype=float)
    r = _joint_rate(pp, pm)
    phi, sig, _, _ = _phi_sig(ga, x1, pp, r, qv)
    x2 = x1 * sig + (1.0 - x1) * phi
    F = float(np.dot(w, x1) + gamma * np.dot(omega, x2))
    return F, x2


def twostep_grad(ga, s, x1, pp, pm, qv, w, omega, gamma):
    """g_v = dF/dx1_v at x1, vectorised over nodes and edges:

    g_v = w_v + gamma [ omega_v (sig_v - phi_v)(x1)
                        + sum_{j in out(v)} omega_j ( x1_j dsig_j/dx_v + (1 - x1_j) dphi_j/dx_v ) ]
    dphi_j/dx_v = pp_vj A_j / (1 - pp_vj x_v)
    dsig_j/dx_v = pp_vj A_j / (1 - pp_vj x_v) - (1 - q_j) r_vj J_j / (1 - r_vj x_v)
    """
    x1 = np.asarray(x1, dtype=float)
    n = ga.n
    src, dst = ga.src, ga.dst
    r = _joint_rate(pp, pm)
    phi, sig, A, J = _phi_sig(ga, x1, pp, r, qv)

    A_d = A[dst]
    J_d = J[dst]
    q_d = qv[dst]
    x_d = x1[dst]
    den1 = np.maximum(1.0 - pp * x1[src], _EPS)
    den2 = np.maximum(1.0 - r * x1[src], _EPS)
    dphi_e = pp * A_d / den1
    dsig_e = dphi_e - (1.0 - q_d) * r * J_d / den2
    contrib = omega[dst] * (x_d * dsig_e + (1.0 - x_d) * dphi_e)
    back = np.bincount(src, weights=contrib, minlength=n)
    return w + gamma * (omega * (sig - phi) + back)


def _gain_and_candidates(ga, s, selected, pp, pm, qv, w, omega, gamma):
    x1 = first_round_probs(ga, s, selected, pp, pm, qv)
    g = twostep_grad(ga, s, x1, pp, pm, qv, w, omega, gamma)
    return g * (1.0 - x1)


# ----------------------------------------------------------------- joint costate

def forward_joint(ga, s, C, M, pp, pm, qv):
    """costate_policy.forward with S = R + (1 - q) J (joint product) instead of D A.
    Returns (X, A, J) with A, J evaluated at the pre-action state x(t)."""
    H, n = C.shape
    r = _joint_rate(pp, pm)
    X = np.zeros((H + 1, n))
    A = np.zeros((H, n))
    J = np.zeros((H, n))
    X[0] = s
    for t in range(H):
        x = X[t]
        a = _prod_in(ga, x, pp)
        j = _prod_in(ga, x, r)
        A[t] = a
        J[t] = j
        R = 1.0 - a
        S = R + (1.0 - qv) * j
        c = C[t]
        m = M[t]
        X[t + 1] = x * (m + (1.0 - m) * S) + (1.0 - x) * (c + (1.0 - c) * R)
    return X, A, J


def objective_and_grads_joint(ga, X, A, J, C, M, pp, pm, qv, w, gamma_plan, w_terminal=None):
    """costate_policy.objective_and_grads for the joint forward map (see forward_joint).
    Returns (J_obj, gC, gM, lam) with the same meaning as the costate version."""
    H = C.shape[0]
    n = ga.n
    src, dst = ga.src, ga.dst
    r = _joint_rate(pp, pm)
    q_dst = qv[dst]
    w_T = w if w_terminal is None else np.asarray(w_terminal, dtype=float)

    obj = 0.0
    for t in range(1, H + 1):
        wt = w_T if t == H else w
        obj += gamma_plan ** (t - 1) * float(np.dot(wt, X[t]))

    lam = np.zeros((H + 1, n))
    lam[H] = gamma_plan ** (H - 1) * w_T
    for t in range(H - 1, 0, -1):
        x = X[t]
        a = A[t]
        j = J[t]
        c = C[t]
        m = M[t]
        R = 1.0 - a
        S = R + (1.0 - qv) * j
        diag = (m + (1.0 - m) * S) - (c + (1.0 - c) * R)

        a_dst = a[dst]
        j_dst = j[dst]
        dA = -pp * a_dst / np.maximum(1.0 - pp * x[src], _EPS)
        dJ = -r * j_dst / np.maximum(1.0 - r * x[src], _EPS)
        dS = -dA + (1.0 - q_dst) * dJ
        dR = -dA
        x_dst = x[dst]
        dxdu = x_dst * (1.0 - m[dst]) * dS + (1.0 - x_dst) * (1.0 - c[dst]) * dR
        back = np.bincount(src, weights=lam[t + 1][dst] * dxdu, minlength=n)
        lam[t] = gamma_plan ** (t - 1) * w + diag * lam[t + 1] + back

    gC = np.zeros((H, n))
    gM = np.zeros((H, n))
    for t in range(H):
        a = A[t]
        j = J[t]
        S = (1.0 - a) + (1.0 - qv) * j
        gC[t] = lam[t + 1] * (1.0 - X[t]) * a
        gM[t] = lam[t + 1] * X[t] * (1.0 - S)
    return obj, gC, gM, lam


# ----------------------------------------------------------------- policies

class TwoStepPolicy(MFBWIFair):
    """Greedy on the exact two-round objective (see module docstring).

    terminal: "index_gap" (omega = max(index-gap fixed point, 0), as CostatePolicy) or
    "none" (omega = w). recompute_every = k: after each recomputation of the gains, the
    k best feasible candidates are taken in ratio order (skipping ones that no longer
    fit); k = 1 recomputes after every addition.
    """

    def __init__(self, G, budget, alpha_fair, terminal: str = "index_gap",
                 recompute_every: int = 1, **kwargs):
        super().__init__(G, budget=budget, alpha_fair=alpha_fair, **kwargs)
        if terminal not in TERMINAL_MODES:
            raise ValueError(f"terminal must be one of {TERMINAL_MODES}, got {terminal!r}")
        if int(recompute_every) < 1:
            raise ValueError(f"recompute_every must be >= 1, got {recompute_every!r}")
        self.terminal = terminal
        self.recompute_every = int(recompute_every)

    def _weights(self, state: dict) -> np.ndarray:
        """Per-node welfare weights w, exactly as CostatePolicy.choose_actions computes them."""
        if not self.group_u_avg:
            self.group_u_avg = self._group_active_fraction(state)
            self.group_round_count = {g: 1 for g in self.group_sizes}
        w = group_welfare_weights(
            self.group_sizes, self.group_u_avg, self.alpha_fair, self.u_floor,
            welfare=self.welfare,
        )
        return np.array([w[self.group_of[v]] for v in self.nodes])

    def _omega(self, ga, s, w_arr, pp, pm, qv) -> np.ndarray:
        if self.terminal == "none":
            return w_arr.copy()
        p01_s, p10_s = _field_probs(ga, s, pp, pm, qv)
        lam_t = solve_lambda_closed_form(
            s, p01_s, p10_s, w_arr, self.budget, self.gamma, _C_COST, _M_COST,
            return_indices=True,
        )[0]
        D_gap = index_gap(w_arr, p01_s, p10_s, lam_t, self.gamma, _C_COST, _M_COST)
        return np.maximum(D_gap, 0.0)

    def choose_actions(self, state: dict, rng: np.random.Generator = None) -> dict:
        ga = self._ga
        p_plus_hat, p_minus_hat, q_hat = self.posterior_means()
        pp = ga.edge_vec(p_plus_hat)
        pm = ga.edge_vec(p_minus_hat)
        qv = ga.node_vec(q_hat)
        s = ga.node_vec(state)
        w_arr = self._weights(state)
        omega = self._omega(ga, s, w_arr, pp, pm, qv)

        is_active = s > 0.5
        cost = np.where(is_active, _M_COST, _C_COST)
        selected = np.zeros(ga.n, dtype=bool)
        spend = 0.0
        while True:
            gain = _gain_and_candidates(ga, s, selected, pp, pm, qv, w_arr, omega, self.gamma)
            remaining = self.budget - spend
            cand = np.nonzero((~selected) & (gain > 0.0) & (cost <= remaining + 1e-9))[0]
            if cand.size == 0:
                break
            order = cand[np.argsort(-(gain[cand] / cost[cand]), kind="stable")]
            taken = 0
            for i in order.tolist():
                if taken >= self.recompute_every:
                    break
                if spend + cost[i] <= self.budget + 1e-9:
                    selected[i] = True
                    spend += float(cost[i])
                    taken += 1

        assert spend <= self.budget + 1e-9, "TwoStepPolicy budget invariant violated"

        actions: dict = {}
        spend_by_group = {g: 0.0 for g in self.group_sizes}
        for i, v in enumerate(self.nodes):
            if selected[i]:
                actions[v] = Action.MAINTAIN if is_active[i] else Action.CONVERT
                spend_by_group[self.group_of[v]] += float(cost[i])
            else:
                actions[v] = Action.NONE

        self.budget_usage_log.append(float(spend))
        self.group_spend_log.append(spend_by_group)
        self.lambda_star_log.append(0.0)
        return actions


class CostateJointPolicy(CostatePolicy):
    """CostatePolicy with the joint product J_v in the forward map and its gradients.

    choose_actions is a copy of CostatePolicy.choose_actions that calls forward_joint and
    objective_and_grads_joint; everything else (Frank-Wolfe, index-gap terminal, staged
    commit, logs) is identical.
    """

    def choose_actions(self, state: dict, rng: np.random.Generator = None) -> dict:
        ga = self._ga
        p_plus_hat, p_minus_hat, q_hat = self.posterior_means()
        pp = ga.edge_vec(p_plus_hat)
        pm = ga.edge_vec(p_minus_hat)
        qv = ga.node_vec(q_hat)
        s = ga.node_vec(state)

        if not self.group_u_avg:
            self.group_u_avg = self._group_active_fraction(state)
            self.group_round_count = {g: 1 for g in self.group_sizes}
        w = group_welfare_weights(
            self.group_sizes, self.group_u_avg, self.alpha_fair, self.u_floor,
            welfare=self.welfare,
        )
        w_arr = np.array([w[self.group_of[v]] for v in self.nodes])

        w_terminal = None
        if self.terminal == "index_gap":
            p01_s, p10_s = _field_probs(ga, s, pp, pm, qv)
            lam_t = solve_lambda_closed_form(
                s, p01_s, p10_s, w_arr, self.budget, self.gamma, _C_COST, _M_COST,
                return_indices=True,
            )[0]
            D_gap = index_gap(w_arr, p01_s, p10_s, lam_t, self.gamma, _C_COST, _M_COST)
            w_terminal = self.terminal_scale * np.maximum(D_gap, 0.0)

        H, n = self.horizon, ga.n
        C = np.zeros((H, n))
        M = np.zeros((H, n))
        for k in range(self.sweeps):
            X, A, J = forward_joint(ga, s, C, M, pp, pm, qv)
            _, gC, gM, _lam = objective_and_grads_joint(
                ga, X, A, J, C, M, pp, pm, qv, w_arr, self.gamma_plan, w_terminal
            )
            Cbar = np.zeros((H, n))
            Mbar = np.zeros((H, n))
            steps = range(H) if self.future_control else (0,)
            for t in steps:
                Cbar[t], Mbar[t] = _linear_maximisation(gC[t], gM[t], X[t], self.budget)
            step = 2.0 / (k + 2)
            C = (1.0 - step) * C + step * Cbar
            M = (1.0 - step) * M + step * Mbar

        is_active = s > 0.5
        cost0 = np.where(is_active, _M_COST, _C_COST)
        selected = np.zeros(n, dtype=bool)
        spend = 0.0
        B = self.commit_batches
        for j in range(1, B + 1):
            X, A, J = forward_joint(ga, s, C, M, pp, pm, qv)
            _, gC, gM, _lam = objective_and_grads_joint(
                ga, X, A, J, C, M, pp, pm, qv, w_arr, self.gamma_plan, w_terminal
            )
            ratio = np.where(is_active, gM[0] / _M_COST, gC[0] / _C_COST)
            cand = np.nonzero((~selected) & (ratio > 0.0))[0]
            order = cand[np.argsort(-ratio[cand], kind="stable")]
            stage_new = np.zeros(n, dtype=bool)
            spend = _commit_stage(order, cost0, stage_new, spend, self.budget,
                                  stop_at=_stage_stop(self.budget, j, B))
            selected |= stage_new
            C[0, stage_new & ~is_active] = 1.0
            M[0, stage_new & is_active] = 1.0

        assert spend <= self.budget + 1e-9, "CostateJointPolicy budget invariant violated"

        actions: dict = {}
        spend_by_group = {g: 0.0 for g in self.group_sizes}
        for i, v in enumerate(self.nodes):
            if selected[i]:
                actions[v] = Action.MAINTAIN if is_active[i] else Action.CONVERT
                spend_by_group[self.group_of[v]] += float(cost0[i])
            else:
                actions[v] = Action.NONE

        self.budget_usage_log.append(float(spend))
        self.group_spend_log.append(spend_by_group)
        self.lambda_star_log.append(0.0)
        return actions
