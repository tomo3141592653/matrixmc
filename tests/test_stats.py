import numpy as np

from matrixmc import estimate


def two_states(rng, n=4000, m=16, leave=1 / 20000, back=1 / 1000):
    """Noise around 1 with rare, long visits to a state around 0."""
    out, state = np.empty((n, m)), rng.random(m) < leave / (leave + back)
    for t in range(n):
        u = rng.random(m)
        state = np.where(state, u > back, u < leave)
        out[t] = ~state + 0.3 * rng.standard_normal(m)
    return out, 1 - leave / (leave + back)


def test_error_covers_rare_transitions():
    rng = np.random.default_rng(1)
    pulls = []
    for _ in range(40):
        x, exact = two_states(rng)
        e = estimate(x)
        pulls.append((e.value - exact) / e.error)
    assert np.mean(np.abs(pulls) < 3) >= 0.8


def test_scatter_is_not_used_for_chains_that_agree():
    x = np.random.default_rng(2).standard_normal((2000, 16))
    e = estimate(x)
    assert abs(e.tau - 0.5) < 0.1
    assert abs(e.error * 32000**0.5 - 1) < 0.1
