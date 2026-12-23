"""Bounded-backfire proposition: monotone submodularity under (1 - q_j) rho_(1) rho_(2) <= 1, and its tightness."""
import numpy as np

GAMMA = 0.9


def F(Z, s, P, b, q, w, om):
    R = P + b * P - b * P * P

    def parts(x):
        return 1 - np.prod(1 - P * x[:, None], 0), np.prod(1 - R * x[:, None], 0)

    f, J = parts(s)
    x = np.where(Z, 1.0, np.where(s > 0, f + (1 - q) * J, f))
    f, J = parts(x)
    return w @ x + GAMMA * om @ (f + x * (1 - q) * J)


def extremes(s, P, b, q, w, om):
    n = len(s)
    v = [F(np.array([(m >> i) & 1 for i in range(n)], bool), s, P, b, q, w, om) for m in range(2 ** n)]
    gain = min(v[m | 1 << i] - v[m] for m in range(2 ** n) for i in range(n) if not m >> i & 1)
    second = max(v[m | 1 << i | 1 << j] - v[m | 1 << i] - v[m | 1 << j] + v[m]
                 for m in range(2 ** n) for i in range(n) for j in range(i) if not m >> i & 1 and not m >> j & 1)
    return gain, second


def threshold(P, b):
    r = np.sort(np.where(P > 0, 1 + b * (1 - P), 1.0), axis=0)
    return 1 - 1 / (r[-1] * r[-2]), 1 - 1 / r[-1] ** 2


def test_monotone_submodular_at_threshold():
    rng = np.random.default_rng(11)
    looser = 0
    for _ in range(400):
        n = 5
        P = rng.uniform(0, 1, (n, n)) * (rng.random((n, n)) < 0.6)
        np.fill_diagonal(P, 0)
        b = rng.uniform(0, 1)
        q, q_sq = threshold(P, b)
        looser += np.any(q < q_sq - 1e-6)
        s = (rng.random(n) < 0.5) * 1.0
        gain, second = extremes(s, P, b, q, rng.uniform(0, 1, n), rng.uniform(0, 3, n))
        assert gain >= -1e-12 and second <= 1e-12
    assert looser > 300      # the condition is weaker than the one with the squared maximum


def test_tight_for_two_in_neighbours():
    P = np.zeros((3, 3))
    P[0, 2], P[1, 2] = 0.1, 0.6
    b = 0.5
    q_star = threshold(P, b)[0][2]
    for scale, sign in ((1.001, -1), (0.999, 1)):
        _, second = extremes(np.array([0, 0, 1.0]), P, b, np.array([0.1, 0.1, scale * q_star]), np.ones(3), np.ones(3))
        assert (second > 1e-9) == (sign > 0)
