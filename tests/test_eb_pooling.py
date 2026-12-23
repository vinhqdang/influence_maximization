import numpy as np

from im_lab import graphs
from im_lab.eb_pooling import EBPoolingMixin, eb_pooled_means
from im_lab.mf_bwi_fair import MFBWIFair


def test_means_lie_between_raw_rate_and_pooled_mean():
    rng = np.random.default_rng(0)
    n = rng.integers(0, 40, 200).astype(float)
    succ = np.array([rng.binomial(int(k), 0.2) for k in n], dtype=float)
    means, mu, kappa = eb_pooled_means(succ, n)
    assert kappa in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
    obs = n > 0
    raw = np.where(obs, succ / np.maximum(n, 1), mu)
    lo = np.minimum(raw, mu) - 1e-12
    hi = np.maximum(raw, mu) + 1e-12
    assert np.all(means >= lo) and np.all(means <= hi)
    # items with no trials are exactly the pooled mean
    np.testing.assert_allclose(means[~obs], mu)


def test_identical_rates_select_large_kappa():
    rng = np.random.default_rng(1)
    n = np.full(400, 50.0)
    succ = rng.binomial(50, 0.3, 400).astype(float)
    _means, _mu, kappa = eb_pooled_means(succ, n)
    assert kappa >= 100


def test_spread_rates_select_small_kappa():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.9, 400)
    n = np.full(400, 50.0)
    succ = rng.binomial(50, p).astype(float)
    _means, _mu, kappa = eb_pooled_means(succ, n)
    assert kappa <= 10


def test_zero_observations_give_half():
    means, mu, kappa = eb_pooled_means(np.zeros(5), np.zeros(5))
    assert mu == (0 + 1) / (0 + 2)
    np.testing.assert_allclose(means, 0.5)
    assert kappa == 10.0


def test_mixin_posterior_means_and_log():
    G = graphs.erdos_renyi_graph(30, 0.15, num_groups=2, seed=3)
    graphs.assign_true_parameters(G, seed=3)

    class Pol(EBPoolingMixin, MFBWIFair):
        pass

    pol = Pol(G, budget=10.0, alpha_fair=0.0)
    for u, v in list(G.edges())[:20]:
        for _ in range(5):
            pol.observe([{"param": "p_plus", "u": u, "v": v, "success": True}])
    pp, pm, qh = pol.posterior_means()
    assert set(pp) == set(G.edges()) and set(pm) == set(G.edges()) and set(qh) == set(G.nodes())
    assert len(pol.eb_log) == 1
    assert set(pol.eb_log[0]) == {"p_plus", "p_minus", "q"}
    for entry in pol.eb_log[0].values():
        assert 0.0 < entry["mu"] < 1.0 and entry["kappa"] > 0
