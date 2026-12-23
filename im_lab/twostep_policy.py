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

from typing import NamedTuple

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

TS_TERMINAL_MODES = TERMINAL_MODES + ("finite",)
FINITE_MAX_APPLICATIONS = 60
LOCAL_SEARCH_ROUNDS = 3


def finite_omega(w, a, b, lam, gamma, c_C, c_M, R):
    """Terminal weights for terminal="finite": omega = max(Tmap^min(R, 60)(0), 0), elementwise,
    with the index-gap map

        Tmap(z) = w + max(g (1-b) z, g z - lam c_M) - max(g a z, g z - lam c_C),   g = gamma,

    where a = p01, b = p10 and lam are the per-node kernels and budget price at the observed
    state, exactly as in index_gap(). Tmap(0) = w, so R = 1 gives w and R = 0 gives 0. Tmap is
    a contraction with modulus gamma, so |Tmap^R(0) - D| <= gamma^R max|D| for the index-gap
    fixed point D; the cap at 60 applications is therefore a bound of 0.9^60 ~ 0.002 relative
    to the fixed point when gamma = 0.9.
    """
    w = np.asarray(w, dtype=float)
    g = float(gamma)
    z = np.zeros_like(w)
    for _ in range(min(int(R), FINITE_MAX_APPLICATIONS)):
        z = w + np.maximum(g * (1.0 - b) * z, g * z - lam * c_M) - np.maximum(g * a * z, g * z - lam * c_C)
    return np.maximum(z, 0.0)


SELECT_MODES = ("ratio", "gain", "best2", "best3")
SELECT_TIE = 1e-12
_SELECT_CANDIDATES = {
    "ratio": ("ratio",),
    "gain": ("gain",),
    "best2": ("ratio", "gain"),
    "best3": ("ratio", "gain", "convert"),
}


def _order(cand, gain, cost, mode):
    """Candidate order for one greedy step. "gain": largest gain first; otherwise gain/cost.
    The sort is stable on the ascending node indices in cand, so ties go to the lowest index."""
    if mode == "gain":
        return cand[np.argsort(-gain[cand], kind="stable")]
    return cand[np.argsort(-(gain[cand] / cost[cand]), kind="stable")]


# ----------------------------------------------------------------- incremental greedy

class _Adjacency(NamedTuple):
    out_ptr: np.ndarray   # CSR by source: out-edges of u are out_eid[out_ptr[u]:out_ptr[u+1]]
    out_eid: np.ndarray
    in_ptr: np.ndarray    # CSR by destination: in-edges of v are in_eid[in_ptr[v]:in_ptr[v+1]]
    in_eid: np.ndarray


def _adjacency(ga) -> _Adjacency:
    """CSR layouts of the edge arrays, built once per policy object. Within each node the edges
    keep their original order (stable sort), so a per-node np.bincount adds the same terms in the
    same order as the full bincount in twostep_grad."""
    n = ga.n
    out_eid = np.argsort(ga.src, kind="stable").astype(np.intp)
    in_eid = np.argsort(ga.dst, kind="stable").astype(np.intp)
    out_ptr = np.zeros(n + 1, dtype=np.intp)
    np.cumsum(np.bincount(ga.src, minlength=n), out=out_ptr[1:])
    in_ptr = np.zeros(n + 1, dtype=np.intp)
    np.cumsum(np.bincount(ga.dst, minlength=n), out=in_ptr[1:])
    return _Adjacency(out_ptr, out_eid, in_ptr, in_eid)


def _ranges(ptr, nodes):
    """Positions in a CSR layout of all entries of nodes (node by node), and for each position the
    local index (0..len(nodes)-1) of the node it belongs to."""
    starts = ptr[nodes]
    lens = ptr[nodes + 1] - starts
    local = np.repeat(np.arange(nodes.size, dtype=np.intp), lens)
    offs = np.arange(int(lens.sum()), dtype=np.intp) - np.repeat(np.cumsum(lens) - lens, lens)
    return starts[local] + offs, local


def _node_prod_in(adj, ga, v, x, p):
    """prod over in-edges (u -> v) of (1 - p_uv x_u), from scratch with the same operations as
    _prod_in (a per-node sum of logs in edge order)."""
    e = adj.in_eid[adj.in_ptr[v]:adj.in_ptr[v + 1]]
    with np.errstate(divide="ignore"):
        logs = np.log1p(-np.clip(p[e] * x[ga.src[e]], 0.0, 1.0))
    return float(np.exp(np.bincount(np.zeros(e.size, dtype=np.intp), weights=logs, minlength=1)[0]))


def _grad_nodes(adj, ga, U, x1, A, J, pp, r, qv, w, omega, gamma):
    """twostep_grad restricted to the nodes U (an index array), from the current A, J and x1.
    Same expressions as twostep_grad, with the out-edge sums taken per node in edge order."""
    xU = x1[U]
    A_U = A[U]
    J_U = J[U]
    phi = 1.0 - A_U
    sig = 1.0 - A_U + (1.0 - qv[U]) * J_U
    pos, local = _ranges(adj.out_ptr, U)
    e = adj.out_eid[pos]
    j = ga.dst[e]
    x_src = xU[local]
    den1 = np.maximum(1.0 - pp[e] * x_src, _EPS)
    den2 = np.maximum(1.0 - r[e] * x_src, _EPS)
    dphi_e = pp[e] * A[j] / den1
    dsig_e = dphi_e - (1.0 - qv[j]) * r[e] * J[j] / den2
    x_d = x1[j]
    contrib = omega[j] * (x_d * dsig_e + (1.0 - x_d) * dphi_e)
    back = np.bincount(local, weights=contrib, minlength=U.size)
    return w[U] + gamma * (omega[U] * (sig - phi) + back)


def _incremental_greedy(adj, ga, s, selected, spend, budget, cost, allowed, mode,
                        pp, pm, qv, w1, omega, gamma):
    """Greedy fill with recompute_every = 1 and incrementally maintained gains.

    Same selection rule as TwoStepPolicy._fill with recompute_every=1: among the nodes not selected,
    with positive gain, allowed, and cost within the remaining budget, the largest gain/cost (mode
    "ratio") or gain (mode "gain"), lowest index on ties.

    After selecting v (x1_v goes from xi to 1), A_j and J_j of the out-neighbours j of v are
    multiplied by (1 - p_vj)/(1 - p_vj xi) (and the r analogue); a product is recomputed from scratch
    when a numerator or denominator is below 1e-12. Only the gains of U = in(v) ∪ out(v) ∪
    in(out(v)) minus v can change, and they are recomputed exactly. Candidates whose cost exceeds the
    remaining budget are masked when the remaining budget drops below each cost value.

    Returns (selected, spend, g, x1): g is the maintained gradient and x1 the final round-1 vector.
    """
    selected = np.array(selected, dtype=bool, copy=True)
    r = _joint_rate(pp, pm)
    x1 = first_round_probs(ga, s, selected, pp, pm, qv)
    g = twostep_grad(ga, s, x1, pp, pm, qv, w1, omega, gamma)
    A = _prod_in(ga, x1, pp)
    J = _prod_in(ga, x1, r)
    gain = g * (1.0 - x1)
    ratio = mode != "gain"

    base_ok = ~selected
    if allowed is not None:
        base_ok = base_ok & np.asarray(allowed, dtype=bool)
    cost_ok = cost <= (budget - spend) + 1e-9
    key = gain / cost if ratio else gain.copy()
    score = np.where(base_ok & cost_ok & (gain > 0.0), key, -np.inf)

    pending = sorted({float(c) for c in cost.tolist()}, reverse=True)
    level_nodes = {c: np.nonzero(cost == c)[0] for c in pending}

    def mask_costs(remaining):
        while pending and pending[0] > remaining + 1e-9:
            c = pending.pop(0)
            idx = level_nodes[c]
            cost_ok[idx] = False
            score[idx] = -np.inf

    mask_costs(budget - spend)
    while True:
        best = int(np.argmax(score))
        if score[best] == -np.inf:
            break
        if spend + float(cost[best]) > budget + 1e-9:
            score[best] = -np.inf
            continue
        selected[best] = True
        spend += float(cost[best])
        xi = float(x1[best])
        x1[best] = 1.0
        base_ok[best] = False
        score[best] = -np.inf

        oe = adj.out_eid[_ranges(adj.out_ptr, np.array([best], dtype=np.intp))[0]]
        js = ga.dst[oe]
        if js.size:
            pe = pp[oe]
            re_ = r[oe]
            numA, denA = 1.0 - pe, 1.0 - pe * xi
            numJ, denJ = 1.0 - re_, 1.0 - re_ * xi
            okA = (numA >= _EPS) & (denA >= _EPS)
            okJ = (numJ >= _EPS) & (denJ >= _EPS)
            A[js[okA]] *= numA[okA] / denA[okA]
            J[js[okJ]] *= numJ[okJ] / denJ[okJ]
            for j in js[~okA].tolist():
                A[j] = _node_prod_in(adj, ga, j, x1, pp)
            for j in js[~okJ].tolist():
                J[j] = _node_prod_in(adj, ga, j, x1, r)

        in_v = ga.src[adj.in_eid[_ranges(adj.in_ptr, np.array([best], dtype=np.intp))[0]]]
        in_j = ga.src[adj.in_eid[_ranges(adj.in_ptr, js)[0]]]
        U = np.unique(np.concatenate([in_v, js, in_j]))
        U = U[U != best]
        if U.size:
            gU = _grad_nodes(adj, ga, U, x1, A, J, pp, r, qv, w1, omega, gamma)
            g[U] = gU
            gainU = gU * (1.0 - x1[U])
            gain[U] = gainU
            keyU = gainU / cost[U] if ratio else gainU
            score[U] = np.where(base_ok[U] & cost_ok[U] & (gainU > 0.0), keyU, -np.inf)
        mask_costs(budget - spend)
    return selected, spend, g, x1


class TwoStepPolicy(MFBWIFair):
    """Greedy on the exact two-round objective (see module docstring).

    terminal:
      "index_gap"  omega = max(index-gap fixed point, 0), as CostatePolicy;
      "none"       omega = w;
      "finite"     omega = max(Tmap^R(0), 0) with R = total_rounds - 1 - k for the decision with
                   0-based call index k, Tmap^R capped at FINITE_MAX_APPLICATIONS applications
                   (see finite_omega). Needs total_rounds. See the convention below.
    select (candidate rule for the first-round set; every decision appends the name of the
    winning candidate to select_log):
      "ratio"  greedy on gain / cost (default, the original rule);
      "gain"   greedy on gain: among nodes not in Z with positive gain whose cost fits the
               remaining budget, the largest gain (ties: lowest index);
      "best2"  "ratio" and "gain" greedy from the empty set; the set with the larger exact F
               wins, ties go to "ratio";
      "best3"  best2 plus "convert", the ratio greedy restricted to inactive nodes until no
               CONVERT fits, then the unrestricted ratio greedy on the remaining budget. The
               best of the three by F wins; ties go to the earlier of ratio, gain, convert.
    recompute_every = k: after each recomputation of the gains, the k best feasible candidates
    are taken in ratio order (skipping ones that no longer fit); k = 1 recomputes after every
    addition. recompute_every=None: one gradient evaluation at the empty set, then candidates
    are taken in ratio order of those initial gains, skipping those that do not fit. The same
    rule applies inside every greedy of select.
    local_search=True: after each greedy set is complete, up to LOCAL_SEARCH_ROUNDS times remove
    the selected node with the smallest (removal loss)/cost, refill greedily in the same mode,
    and keep the new set only if F increases by more than 1e-12. Applies to every candidate.

    Counting convention for terminal="finite" (one fixed convention, independent of any
    evaluation harness). The policy is called N = total_rounds times, with call index
    k = 0, ..., N-1. The decision with call index k uses round-1 weight w (its round-1 state is
    always counted) and terminal weight omega = max(Tmap^R(0), 0) with R = N - 1 - k later
    rounds, so R = N-1 at the first call and R = 0 at the last. Calls with k >= N spend nothing.
    """

    def __init__(self, G, budget, alpha_fair, terminal: str = "index_gap",
                 recompute_every=1, total_rounds=None, local_search: bool = False,
                 select: str = "ratio", incremental: bool = False, **kwargs):
        super().__init__(G, budget=budget, alpha_fair=alpha_fair, **kwargs)
        if terminal not in TS_TERMINAL_MODES:
            raise ValueError(f"terminal must be one of {TS_TERMINAL_MODES}, got {terminal!r}")
        if recompute_every is not None and int(recompute_every) < 1:
            raise ValueError(f"recompute_every must be None or >= 1, got {recompute_every!r}")
        if terminal == "finite":
            if total_rounds is None or int(total_rounds) < 1:
                raise ValueError("terminal='finite' needs total_rounds >= 1")
        if select not in SELECT_MODES:
            raise ValueError(f"select must be one of {SELECT_MODES}, got {select!r}")
        self.terminal = terminal
        self.recompute_every = None if recompute_every is None else int(recompute_every)
        self.total_rounds = None if total_rounds is None else int(total_rounds)
        self.local_search = bool(local_search)
        self.select = select
        self.incremental = bool(incremental)
        # CSR layouts are built once per policy object (only the incremental path uses them)
        self._adj = _adjacency(self._ga) if self.incremental else None
        self.select_log = []
        self._decision_index = 0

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

    def _omega_finite(self, ga, s, w_arr, pp, pm, qv, R) -> np.ndarray:
        p01_s, p10_s = _field_probs(ga, s, pp, pm, qv)
        lam_t = solve_lambda_closed_form(
            s, p01_s, p10_s, w_arr, self.budget, self.gamma, _C_COST, _M_COST,
            return_indices=True,
        )[0]
        return finite_omega(w_arr, p01_s, p10_s, lam_t, self.gamma, _C_COST, _M_COST, R)

    def _fill(self, ga, s, selected, spend, pp, pm, qv, w1, omega, cost, mode="ratio", allowed=None):
        """Greedy fill from (selected, spend) under the first-round weights w1 and omega.
        mode "ratio" orders candidates by gain/cost, "gain" by gain. allowed: optional boolean
        mask; only nodes with allowed True can be added."""
        if self.incremental and self.recompute_every == 1:
            selected, spend, _g, _x1 = _incremental_greedy(
                self._adj, ga, s, selected, spend, self.budget, cost, allowed, mode,
                pp, pm, qv, w1, omega, self.gamma)
            return selected, spend
        selected = selected.copy()
        if self.recompute_every is None:
            gain = _gain_and_candidates(ga, s, selected, pp, pm, qv, w1, omega, self.gamma)
            ok = (~selected) & (gain > 0.0) & (cost <= self.budget - spend + 1e-9)
            if allowed is not None:
                ok = ok & allowed
            cand = np.nonzero(ok)[0]
            order = _order(cand, gain, cost, mode)
            for i in order.tolist():
                if spend + cost[i] <= self.budget + 1e-9:
                    selected[i] = True
                    spend += float(cost[i])
            return selected, spend
        while True:
            gain = _gain_and_candidates(ga, s, selected, pp, pm, qv, w1, omega, self.gamma)
            remaining = self.budget - spend
            ok = (~selected) & (gain > 0.0) & (cost <= remaining + 1e-9)
            if allowed is not None:
                ok = ok & allowed
            cand = np.nonzero(ok)[0]
            if cand.size == 0:
                break
            order = _order(cand, gain, cost, mode)
            taken = 0
            for i in order.tolist():
                if taken >= self.recompute_every:
                    break
                if spend + cost[i] <= self.budget + 1e-9:
                    selected[i] = True
                    spend += float(cost[i])
                    taken += 1
        return selected, spend

    def _objective(self, ga, s, selected, pp, pm, qv, w1, omega):
        x1 = first_round_probs(ga, s, selected, pp, pm, qv)
        F, _x2 = twostep_objective(ga, s, x1, pp, pm, qv, w1, omega, self.gamma)
        return F

    def _local_search(self, ga, s, selected, spend, pp, pm, qv, w1, omega, cost, mode="ratio"):
        F_cur = self._objective(ga, s, selected, pp, pm, qv, w1, omega)
        for _ in range(LOCAL_SEARCH_ROUNDS):
            idx = np.nonzero(selected)[0]
            if idx.size == 0:
                break
            best_v, best_ratio = None, np.inf
            for v in idx.tolist():
                Zm = selected.copy()
                Zm[v] = False
                x1m = first_round_probs(ga, s, Zm, pp, pm, qv)
                gm = twostep_grad(ga, s, x1m, pp, pm, qv, w1, omega, self.gamma)
                loss = gm[v] * (1.0 - x1m[v])          # F(Z) - F(Z \ v) for v in Z
                ratio = loss / cost[v]
                if ratio < best_ratio:
                    best_v, best_ratio = v, ratio
            Zc = selected.copy()
            Zc[best_v] = False
            Zn, spend_n = self._fill(ga, s, Zc, spend - float(cost[best_v]), pp, pm, qv, w1, omega,
                                     cost, mode)
            F_new = self._objective(ga, s, Zn, pp, pm, qv, w1, omega)
            if F_new > F_cur + 1e-12:
                selected, spend, F_cur = Zn, spend_n, F_new
            else:
                break
        return selected, spend

    def _run_greedy(self, ga, s, is_active, cost, pp, pm, qv, w1, omega, mode="ratio", allowed=None):
        selected, spend = self._fill(ga, s, np.zeros(ga.n, dtype=bool), 0.0, pp, pm, qv, w1, omega,
                                     cost, mode, allowed)
        if self.local_search:
            selected, spend = self._local_search(ga, s, selected, spend, pp, pm, qv, w1, omega,
                                                 cost, mode)
        return selected, spend

    def _convert_first(self, ga, s, is_active, cost, pp, pm, qv, w1, omega):
        """Ratio greedy over inactive nodes only (CONVERT) until none fits, then the unrestricted
        ratio greedy on the remaining budget."""
        selected, spend = self._fill(ga, s, np.zeros(ga.n, dtype=bool), 0.0, pp, pm, qv, w1, omega,
                                     cost, "ratio", allowed=~is_active)
        selected, spend = self._fill(ga, s, selected, spend, pp, pm, qv, w1, omega, cost, "ratio")
        if self.local_search:
            selected, spend = self._local_search(ga, s, selected, spend, pp, pm, qv, w1, omega,
                                                 cost, "ratio")
        return selected, spend

    def _candidates(self, ga, s, is_active, cost, pp, pm, qv, w1, omega):
        """[(name, selected, spend)] for the candidate rules of self.select, in tie-break order."""
        out = []
        for name in _SELECT_CANDIDATES[self.select]:
            if name == "convert":
                sel, spend = self._convert_first(ga, s, is_active, cost, pp, pm, qv, w1, omega)
            else:
                sel, spend = self._run_greedy(ga, s, is_active, cost, pp, pm, qv, w1, omega,
                                              mode=name)
            out.append((name, sel, spend))
        return out

    def _pick(self, cands, ga, s, pp, pm, qv, w1, omega):
        """The candidate with the largest exact F; a later candidate must beat the current best
        by more than SELECT_TIE, so ties keep the earlier one. A single candidate is returned
        without evaluating F."""
        if len(cands) == 1:
            return cands[0]
        best, best_F = None, -np.inf
        for cand in cands:
            F = self._objective(ga, s, cand[1], pp, pm, qv, w1, omega)
            if best is None or F > best_F + SELECT_TIE:
                best, best_F = cand, F
        return best

    def choose_actions(self, state: dict, rng: np.random.Generator = None) -> dict:
        ga = self._ga
        p_plus_hat, p_minus_hat, q_hat = self.posterior_means()
        pp = ga.edge_vec(p_plus_hat)
        pm = ga.edge_vec(p_minus_hat)
        qv = ga.node_vec(q_hat)
        s = ga.node_vec(state)
        w_arr = self._weights(state)
        k = self._decision_index
        self._decision_index += 1

        is_active = s > 0.5
        cost = np.where(is_active, _M_COST, _C_COST)
        n = ga.n
        if self.terminal == "finite":
            N = self.total_rounds
            if k >= N:
                # calls beyond the N counted decisions spend nothing
                omega = np.zeros(n)
                w1 = np.zeros(n)
                cands = [("idle", np.zeros(n, dtype=bool), 0.0)]
            else:
                R = N - k - 1
                omega = self._omega_finite(ga, s, w_arr, pp, pm, qv, R)
                w1 = w_arr
                cands = self._candidates(ga, s, is_active, cost, pp, pm, qv, w1, omega)
        else:
            omega = self._omega(ga, s, w_arr, pp, pm, qv)
            w1 = w_arr
            cands = self._candidates(ga, s, is_active, cost, pp, pm, qv, w1, omega)
        name, selected, spend = self._pick(cands, ga, s, pp, pm, qv, w1, omega)
        self.select_log.append(name)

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
