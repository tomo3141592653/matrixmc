"""Error bars that account for autocorrelation."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    """Mean, standard error and integrated autocorrelation time (in recorded steps; 0.5 = none)."""

    value: float
    error: float
    tau: float
    n: int

    @property
    def n_eff(self):
        return self.n / (2 * self.tau)

    def pull(self, exact):
        """(value - exact) / error."""
        d = self.value - exact
        return d / self.error if self.error else math.copysign(math.inf, d) if d else 0.0

    def __str__(self):
        if not (self.error > 0 and math.isfinite(self.error)):
            return f"{self.value:.6g} (no error estimate)"
        d = 1 - math.floor(math.log10(self.error))
        d -= round(self.error * 10.0**d) >= 100  # 0.0996 is 0.10, not 0.100
        d = max(0, d)
        return f"{self.value:.{d}f}({self.error * 10.0**d:.0f})"

    __repr__ = __str__


def _gamma(x, c):
    n, m = x.shape
    if n < 4:
        raise ValueError("need at least 4 recorded steps")
    d = x - x.mean()
    size = 2 ** math.ceil(math.log2(2 * n))
    f = np.fft.rfft(d, size, axis=0)
    gamma = np.fft.irfft(f * f.conj(), size, axis=0)[:n].sum(1) / (m * (n - np.arange(n)))
    if gamma[0] <= 1e-30 * max(1.0, x.mean() ** 2):
        return Estimate(float(x.mean()), 0.0, 0.5, n * m)
    tau = 0.5 + np.cumsum(gamma[1:]) / gamma[0]
    ok = np.arange(1, n) >= c * np.maximum(tau, 0.5)
    w = int(np.argmax(ok)) if ok.any() else n - 2
    t = max(float(tau[w]), 0.5)
    # correct the bias from subtracting the measured mean
    var = gamma[0] * (1 + (2 * w + 3) / (n * m))
    return Estimate(float(x.mean()), math.sqrt(2 * t * var / (n * m)), t, n * m)


def chains_disagree(x, e):
    """Whether the means of the chains scatter more than the error of ``e`` allows (chi^2, five sigma)."""
    m = x.shape[1]
    return m > 1 and e.error > 0 and ((x.mean(0) - e.value) ** 2).sum() / (m * e.error**2) > m - 1 + 5 * (2 * (m - 1)) ** 0.5


def estimate(data, c=5.0) -> Estimate:
    """Mean and error of a time series of shape ``(steps,)`` or ``(steps, chains)``.

    Gamma method (Wolff, hep-lat/0306017) with the window W >= c tau (Madras and Sokal). It misses rare
    transitions between long-lived states. If the chains disagree, the error is therefore taken from the scatter
    of their means, and tau is the value that corresponds to it.
    The error comes out too small if the series is shorter than about 50 tau.
    """
    x = np.asarray(data, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    e = _gamma(x, c)
    if chains_disagree(x, e):
        error = float(x.mean(0).std(ddof=1)) / math.sqrt(x.shape[1])
        e = Estimate(e.value, error, e.tau * (error / e.error) ** 2, e.n)
    return e


def jackknife(f, *data, blocks=20) -> Estimate:
    """Error of ``f(mean of data1, mean of data2, ...)`` by a blocked jackknife over time."""
    xs = [np.asarray(d, dtype=float).reshape(len(d), -1).mean(1) for d in data]
    n = len(xs[0]) // blocks * blocks
    if n == 0:
        raise ValueError(f"need at least {blocks} recorded steps")
    bs = [x[:n].reshape(blocks, -1).mean(1) for x in xs]
    full = f(*[b.mean() for b in bs])
    jk = np.array([f(*[(b.sum() - b[i]) / (blocks - 1) for b in bs]) for i in range(blocks)])
    return Estimate(float(full), float(np.sqrt((blocks - 1) * jk.var())), float("nan"), n)
