"""Empirical-Bayes pooling of per-item Bernoulli rates (beta-binomial shrinkage).

Each item i (an edge or a node) has a success count succ_i out of n_i trials. The pooled
estimate shrinks the raw rate toward a common mean mu with a common concentration kappa:

    mu      = (sum succ + 1) / (sum n + 2)                      (pooled rate, Beta(1,1) prior)
    kappa   = argmax over a grid of the beta-binomial marginal log-likelihood
    mean_i  = (succ_i + kappa * mu) / (n_i + kappa)             (posterior mean under Beta(kappa mu, kappa (1-mu)))

kappa is large when the items share one rate (pooling is strong) and small when the
rates are widely spread (pooling is weak). Items with n_i = 0 get mu.
"""

from __future__ import annotations

import math

import numpy as np

try:  # scipy is optional for this module
    from scipy.special import gammaln as _gammaln
except ImportError:  # pragma: no cover - exercised only without scipy
    _lgamma_vec = np.frompyfunc(math.lgamma, 1, 1)

    def _gammaln(x):
        return _lgamma_vec(np.asarray(x, dtype=float)).astype(float)

KAPPA_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
DEFAULT_KAPPA = 10.0


def _marginal_loglik(succ, n, mu, kappa):
    """Beta-binomial marginal log-likelihood summed over items (arrays already restricted
    to n > 0)."""
    a = kappa * mu
    b = kappa * (1.0 - mu)
    fail = n - succ
    ll = (
        _gammaln(succ + a) + _gammaln(fail + b) - _gammaln(n + kappa)
        - _gammaln(a) - _gammaln(b) + _gammaln(kappa)
    )
    return float(np.sum(ll))


def eb_pooled_means(succ, n, kappa_grid=KAPPA_GRID):
    """Empirical-Bayes pooled means.

    succ, n: per-item success counts and trial counts (prior pseudo-counts removed).
    Returns (means, mu, kappa): means is an array with the same length as succ.
    """
    succ = np.asarray(succ, dtype=float).ravel()
    n = np.asarray(n, dtype=float).ravel()
    if succ.shape != n.shape:
        raise ValueError("succ and n must have the same shape")
    if np.any(succ < 0) or np.any(n < 0) or np.any(succ > n):
        raise ValueError("need 0 <= succ <= n")
    mu = (succ.sum() + 1.0) / (n.sum() + 2.0)

    obs = n > 0
    if np.any(obs):
        s_o, n_o = succ[obs], n[obs]
        scores = [_marginal_loglik(s_o, n_o, mu, float(k)) for k in kappa_grid]
        kappa = float(kappa_grid[int(np.argmax(scores))])
    else:
        kappa = DEFAULT_KAPPA

    means = (succ + kappa * mu) / (n + kappa)
    return means, float(mu), kappa


class EBPoolingMixin:
    """Mixin for MFBWIFair-style policies: posterior_means() returns empirical-Bayes
    pooled means of the Beta-Bernoulli tracker instead of the per-item posterior means.

    Counts are read from the tracker as (alpha - alpha0, beta - beta0) per key, pooled
    separately for p_plus (per edge), p_minus (per edge) and q (per node). The chosen
    (mu, kappa) per parameter type is appended to self.eb_log once per call (one entry
    per planning round).
    """

    def __init__(self, *args, **kwargs):
        self.eb_log = []
        super().__init__(*args, **kwargs)

    def _pooled(self, keys):
        tr = self.tracker
        a0, b0 = tr.alpha0, tr.beta0
        succ = np.array([tr._alpha[k] - a0 for k in keys], dtype=float)
        fail = np.array([tr._beta[k] - b0 for k in keys], dtype=float)
        means, mu, kappa = eb_pooled_means(succ, succ + fail)
        return {k: float(m) for k, m in zip(keys, means)}, mu, kappa

    def posterior_means(self):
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
        p_plus_hat = {(u, v): pp[("p_plus", u, v)] for u, v in edges}
        p_minus_hat = {(u, v): pm[("p_minus", u, v)] for u, v in edges}
        q_hat = {v: qh[("q", v)] for v in nodes}
        return p_plus_hat, p_minus_hat, q_hat


# ----------------------------------------------------------------- learning variants
#
# The mixins below change only how p_plus, p_minus and q are estimated; EBPoolingMixin
# above is unchanged. Counts come from the Beta-Bernoulli tracker (alpha - alpha0 successes,
# (alpha - alpha0) + (beta - beta0) trials per key), exactly as EBPoolingMixin reads them.

DEGREE_MIN_TRIALS = 50


def degree_bin(d: int) -> int:
    """floor(log2(d)) for in-degree d >= 1 (0 for d < 1, which cannot carry an edge)."""
    return int(math.floor(math.log2(d))) if d >= 1 else 0


def _tracker_counts(tracker, keys):
    """(successes, trials) arrays for the given tracker keys (no prior pseudo-counts)."""
    a0, b0 = tracker.alpha0, tracker.beta0
    succ = np.empty(len(keys))
    trials = np.empty(len(keys))
    for i, k in enumerate(keys):
        tracker._ensure(k)
        s = tracker._alpha[k] - a0
        f = tracker._beta[k] - b0
        succ[i] = s
        trials[i] = s + f
    return succ, trials


def pooled_by_group(succ, n, groups, min_trials=DEGREE_MIN_TRIALS):
    """EB-pool items separately within each group label, except that every group whose total
    number of trials is below min_trials is merged into one common pool.

    groups: integer label per item. Returns (means array, info list) where info has one
    dict per pool: {"pool", "items", "trials", "mu", "kappa"} (pool = -1 for the merged pool).
    """
    succ = np.asarray(succ, dtype=float)
    n = np.asarray(n, dtype=float)
    groups = np.asarray(groups, dtype=int)
    labels = np.unique(groups)
    totals = {int(g): float(n[groups == g].sum()) for g in labels}
    small = {g for g, t in totals.items() if t < min_trials}
    pool_of = np.array([-1 if int(g) in small else int(g) for g in groups], dtype=int)
    means = np.empty(succ.shape[0])
    info = []
    for p in np.unique(pool_of):
        idx = pool_of == p
        m, mu, kappa = eb_pooled_means(succ[idx], n[idx])
        means[idx] = m
        info.append({"pool": int(p), "items": int(idx.sum()), "trials": float(n[idx].sum()),
                     "mu": mu, "kappa": kappa})
    return means, info


def shared_beta(total_backfire_successes, expected_at_beta_one):
    """beta_hat = clip((S_minus + 0.5) / (E_1 + 1), 0, 1), where S_minus is the number of
    observed backfire successes and E_1 = sum_e n_minus(e) * p_plus_hat(e) is the expected
    number of backfire successes at beta = 1 under the pooled positive rates."""
    return float(min(max((total_backfire_successes + 0.5) / (expected_at_beta_one + 1.0), 0.0), 1.0))


class _EBVariantBase(EBPoolingMixin):
    """Shared plumbing for the learning variants: edge and node keys, log, p_minus rule."""

    def __init__(self, *args, **kwargs):
        self.beta_log = []
        super().__init__(*args, **kwargs)

    def _estimates(self, degree: bool, shared: bool):
        edges = list(self.G.edges())
        nodes = list(self.G.nodes())
        pp_keys = [("p_plus", u, v) for u, v in edges]
        pm_keys = [("p_minus", u, v) for u, v in edges]
        q_keys = [("q", v) for v in nodes]
        bins = np.array([degree_bin(self.G.in_degree(v)) for _u, v in edges], dtype=int)

        succ_p, n_p = _tracker_counts(self.tracker, pp_keys)
        q_succ, q_n = _tracker_counts(self.tracker, q_keys)
        q_means, q_mu, q_kappa = eb_pooled_means(q_succ, q_n)
        if degree:
            pp_means, pp_info = pooled_by_group(succ_p, n_p, bins)
        else:
            pp_means, mu_p, kappa_p = eb_pooled_means(succ_p, n_p)
            pp_info = [{"pool": -2, "items": len(edges), "trials": float(n_p.sum()),
                        "mu": mu_p, "kappa": kappa_p}]
        log = {"p_plus": pp_info, "q": {"mu": q_mu, "kappa": q_kappa}}

        if shared:
            succ_m, n_m = _tracker_counts(self.tracker, pm_keys)
            beta_hat = shared_beta(float(succ_m.sum()), float((n_m * pp_means).sum()))
            pm_means = beta_hat * pp_means
            self.beta_log.append(beta_hat)
            log["p_minus"] = {"beta": beta_hat}
        else:
            succ_m, n_m = _tracker_counts(self.tracker, pm_keys)
            if degree:
                pm_means, pm_info = pooled_by_group(succ_m, n_m, bins)
            else:
                pm_means, mu_m, kappa_m = eb_pooled_means(succ_m, n_m)
                pm_info = [{"pool": -2, "items": len(edges), "trials": float(n_m.sum()),
                            "mu": mu_m, "kappa": kappa_m}]
            log["p_minus"] = pm_info

        self.eb_log.append(log)
        p_plus_hat = {e: float(m) for e, m in zip(edges, pp_means)}
        p_minus_hat = {e: float(m) for e, m in zip(edges, pm_means)}
        q_hat = {v: float(m) for v, m in zip(nodes, q_means)}
        return p_plus_hat, p_minus_hat, q_hat


class EBSharedBetaMixin(_EBVariantBase):
    """p_plus and q pooled as in EBPoolingMixin; p_minus_hat = beta_hat * p_plus_hat with one
    shared beta_hat = shared_beta(...) over all edges (see that function). beta_hat is
    appended to self.beta_log once per posterior_means call."""

    def posterior_means(self):
        return self._estimates(degree=False, shared=True)


class EBDegreeMixin(_EBVariantBase):
    """As EBPoolingMixin, but p_plus and p_minus items are split by the in-degree d of the
    edge's target (bin floor(log2 d)); each bin is EB-pooled on its own, and bins with fewer
    than DEGREE_MIN_TRIALS trials (per parameter type) are pooled together. q is pooled
    globally. self.eb_log holds, per call, the list of pools for p_plus and p_minus."""

    def posterior_means(self):
        return self._estimates(degree=True, shared=False)


class EBDegreeSharedBetaMixin(_EBVariantBase):
    """p_plus pooled by in-degree bins as in EBDegreeMixin; p_minus = beta_hat * p_plus_hat with
    the shared beta_hat of EBSharedBetaMixin; q pooled globally."""

    def posterior_means(self):
        return self._estimates(degree=True, shared=True)
