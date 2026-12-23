"""Classes and helpers for the frozen policy "e2" and its variants (final battery).

Everything the battery needs is defined here and imported by run_e2_battery.py.
Nothing in im_lab/ or the existing experiment drivers is changed.

Frozen policy e2 (see experiments/results_revision/e2_battery/README.md):
    TwoStepPolicy(terminal="finite", total_rounds=N, select="best2", recompute_every=1)
    with EBDegreeSharedBetaMixin learning (class E2DB), where N is the number of decisions of
    the run (cfg.T + 1 in the controller harness, the horizon T in the exact DP).

Variants (names used in the CSVs):
    e2          E2DB, logs the planned static deficit and the gain-win fraction (log_static=True)
    e2_true     E2True (true parameters, learn="none")
    e2_static   E2DB with recompute_every=None and select="ratio"
    e2_eb       E2EB  (EBPoolingMixin: global pooling, separate p_minus)
    e2_beta11   E2Beta11 (plain Beta(1,1) per-item posterior means)
    ci_db       CostateDB (CostatePolicy with CS_KW + EBDegreeSharedBetaMixin)
    mfs_db      MFSDB (MFBWIFair spillover=1.0 + EBDegreeSharedBetaMixin)
    mf_db       MFDB  (MFBWIFair spillover=0.0 + EBDegreeSharedBetaMixin)
    rg16_est_db repeated greedy with DegBetaEstimator (mirror of eb_common.EBBetaEstimator)

Planned static deficit (logged by E2Base when log_static=True). At every decision, with the
same estimates, first-round weights w1 and terminal weights omega as the chosen set:
    deficit = (F(chosen set) - F(static-ranking set)) / F(chosen set),
where the static-ranking set is the set e2_static would choose in that state (one ratio greedy
with recompute_every=None). That greedy costs one extra gradient evaluation; its time is
accumulated in static_time and subtracted from the runtime of the run.
"""

from __future__ import annotations

import os
import sys
import time

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from im_lab.bayes import BetaBernoulliTracker  # noqa: E402
from im_lab.costate_policy import _C_COST, _M_COST, CostatePolicy  # noqa: E402
from im_lab.eb_pooling import EBDegreeSharedBetaMixin, EBPoolingMixin  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402
from im_lab.twostep_policy import TwoStepPolicy  # noqa: E402
from eb_common import CostateEB, EBBetaEstimator, MFSEB  # noqa: E402,F401  (re-exported)
from run_costate_validation import CS_KW, CostateTrue  # noqa: E402,F401  (frozen CS_KW)


def e2_kwargs(total_rounds: int) -> dict:
    """The frozen e2 planner configuration."""
    return dict(terminal="finite", total_rounds=int(total_rounds), select="best2", recompute_every=1)


def e2_static_kwargs(total_rounds: int) -> dict:
    """e2_static: no interaction between actions (one static ratio greedy)."""
    return dict(terminal="finite", total_rounds=int(total_rounds), select="ratio", recompute_every=None)


class E2Base(TwoStepPolicy):
    """TwoStepPolicy that can log the planned static deficit at every decision."""

    def __init__(self, *args, log_static: bool = False, **kwargs):
        self.log_static = bool(log_static)
        self.static_deficit_log: list = []
        self.static_same_set_log: list = []
        self.static_time = 0.0
        super().__init__(*args, **kwargs)

    def _pick(self, cands, ga, s, pp, pm, qv, w1, omega):
        best = super()._pick(cands, ga, s, pp, pm, qv, w1, omega)
        if not self.log_static:
            return best
        t0 = time.perf_counter()
        is_active = s > 0.5
        cost = np.where(is_active, _M_COST, _C_COST)
        saved = self.recompute_every
        self.recompute_every = None
        try:
            sel_static, _spend = self._run_greedy(ga, s, is_active, cost, pp, pm, qv, w1, omega,
                                                  mode="ratio")
        finally:
            self.recompute_every = saved
        F_static = self._objective(ga, s, sel_static, pp, pm, qv, w1, omega)
        F_chosen = self._objective(ga, s, best[1], pp, pm, qv, w1, omega)
        deficit = (F_chosen - F_static) / F_chosen if F_chosen > 0 else float("nan")
        self.static_deficit_log.append(float(deficit))
        self.static_same_set_log.append(bool(np.array_equal(sel_static, best[1])))
        self.static_time += time.perf_counter() - t0
        return best


class E2DB(EBDegreeSharedBetaMixin, E2Base):
    """e2 (and e2_static, via kwargs): EB pooling by in-degree bin, shared beta."""


class E2EB(EBPoolingMixin, E2Base):
    """e2_eb: global EB pooling (EBPoolingMixin), separate p_minus."""


class E2Beta11(E2Base):
    """e2_beta11: plain Beta(1,1) per-item posterior means (MFBWIFair's default tracker)."""


class E2True(E2Base):
    """e2_true: the same planner with posterior means pinned to the true parameters."""

    def __init__(self, G, p_true: dict, q_true: dict, true_beta: float, **kwargs):
        super().__init__(G, **kwargs)
        self._pp = dict(p_true)
        self._pm = {e: float(true_beta) * p for e, p in p_true.items()}
        self._q = dict(q_true)

    def posterior_means(self):
        return dict(self._pp), dict(self._pm), dict(self._q)


class PinnedE2(E2Base):
    """Planner alone (timing only): posterior means pinned to given dictionaries."""

    def __init__(self, G, pinned: tuple, **kwargs):
        super().__init__(G, **kwargs)
        self._pinned = pinned

    def posterior_means(self):
        pp, pm, qh = self._pinned
        return dict(pp), dict(pm), dict(qh)


class CostateDB(EBDegreeSharedBetaMixin, CostatePolicy):
    """ci_db: CostatePolicy (frozen CS_KW) with EB pooling by degree and shared beta."""


class MFSDB(EBDegreeSharedBetaMixin, MFBWIFair):
    """mfs_db: MF-BWI-Fair with spillover 1.0 and EB pooling by degree and shared beta."""


class MFDB(EBDegreeSharedBetaMixin, MFBWIFair):
    """mf_db: plain MF-BWI-Fair (spillover 0.0, as the stored mf_bwi_fair runs) with the same learning."""


class PinnedMF(MFBWIFair):
    """MF-BWI-Fair planner alone (timing only): posterior means pinned to given dictionaries."""

    def __init__(self, G, pinned: tuple, **kwargs):
        super().__init__(G, **kwargs)
        self._pinned = pinned

    def posterior_means(self):
        pp, pm, qh = self._pinned
        return dict(pp), dict(pm), dict(qh)


class DegBetaEstimator(EBDegreeSharedBetaMixin):
    """Estimator for repeated greedy (rg16_est_db). Same interface as revision_common.BetaEstimator
    and eb_common.EBBetaEstimator: observe(obs), params() -> (pp, pm, qh, beta_hat). The pooling is
    that of EBDegreeSharedBetaMixin (p_plus by in-degree bin, shared beta, q global); beta_hat is the
    shared beta of that rule, read from beta_log (EBBetaEstimator instead uses sum(pm)/sum(pp))."""

    def __init__(self, G):
        self.G = G
        self.tracker = BetaBernoulliTracker(alpha0=1.0, beta0=1.0)
        super().__init__()

    def observe(self, obs: list) -> None:
        for o in obs:
            key = ("q", o["v"]) if o["param"] == "q" else (o["param"], o["u"], o["v"])
            self.tracker.update(key, o["success"])

    def params(self):
        pp, pm, qh = self.posterior_means()
        return pp, pm, qh, self.beta_log[-1]
