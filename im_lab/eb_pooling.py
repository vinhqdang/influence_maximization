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
