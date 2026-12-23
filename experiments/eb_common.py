"""Empirical-Bayes variants used by experiments/run_costate_validation.py.

- EBBetaEstimator: same interface as revision_common.BetaEstimator (observe(obs),
  params() -> (pp, pm, qh, beta_hat)), but each parameter type is pooled with
  im_lab.eb_pooling.eb_pooled_means instead of taking the per-item Beta posterior mean.
  Every params() call appends the chosen (mu, kappa) per type to self.eb_log.
- CostateEB: CostatePolicy with EB-pooled posterior means.
- MFSEB: MFBWIFair with EB-pooled posterior means.
"""

from __future__ import annotations

import os
import sys

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EXP_DIR)
for _p in (EXP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import revision_common as RC  # noqa: E402
from im_lab.bayes import BetaBernoulliTracker  # noqa: E402
from im_lab.costate_policy import CostatePolicy  # noqa: E402
from im_lab.eb_pooling import EBPoolingMixin, eb_pooled_means  # noqa: E402
from im_lab.mf_bwi_fair import MFBWIFair  # noqa: E402


class EBBetaEstimator:
    """Beta(1,1)-tracked trial counts, pooled per parameter type by empirical Bayes."""

    def __init__(self, G, alpha0: float = 1.0, beta0: float = 1.0):
        self.G = G
        self.tracker = BetaBernoulliTracker(alpha0=alpha0, beta0=beta0)
        self.eb_log: list = []

    def observe(self, obs: list) -> None:
        for o in obs:
            key = ("q", o["v"]) if o["param"] == "q" else (o["param"], o["u"], o["v"])
            self.tracker.update(key, o["success"])

    def _pooled(self, keys):
        tr = self.tracker
        succ = np.empty(len(keys))
        fail = np.empty(len(keys))
        for i, k in enumerate(keys):
            tr._ensure(k)
            succ[i] = tr._alpha[k] - tr.alpha0
            fail[i] = tr._beta[k] - tr.beta0
        means, mu, kappa = eb_pooled_means(succ, succ + fail)
        return {k: float(m) for k, m in zip(keys, means)}, mu, kappa

    def params(self):
        edges = list(self.G.edges())
        nodes = list(self.G.nodes())
        pp, mu_pp, k_pp = self._pooled([("p_plus", u, v) for u, v in edges])
        pm, mu_pm, k_pm = self._pooled([("p_minus", u, v) for u, v in edges])
        qh, mu_q, k_q = self._pooled([("q", v) for v in nodes])
        self.eb_log.append({
            "p_plus": {"mu": mu_pp, "kappa": k_pp},
            "p_minus": {"mu": mu_pm, "kappa": k_pm},
            "q": {"mu": mu_q, "kappa": k_q},
        })
        pp_d = {(u, v): pp[("p_plus", u, v)] for u, v in edges}
        pm_d = {(u, v): pm[("p_minus", u, v)] for u, v in edges}
        qh_d = {v: qh[("q", v)] for v in nodes}
        beta_hat = RC.clip(sum(pm_d.values()) / sum(pp_d.values()))
        return pp_d, pm_d, qh_d, beta_hat


class CostateEB(EBPoolingMixin, CostatePolicy):
    """CostatePolicy whose posterior means are EB-pooled."""


class MFSEB(EBPoolingMixin, MFBWIFair):
    """MFBWIFair whose posterior means are EB-pooled."""
