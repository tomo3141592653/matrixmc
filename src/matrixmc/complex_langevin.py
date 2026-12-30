"""Complex Langevin simulation of matrix models whose action is complex.

Hermitian matrices become general complex matrices, unitary ones elements of GL(N, C) or SL(N, C). The method can
converge to a wrong answer. The known criterion is that large drifts are exponentially rare (arXiv:1606.07627), so the
size of the drift is recorded and :meth:`LangevinSamples.problems` tests its tail.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ._linalg import NumpyBackend, dag, eye_like, norm2, random_hermitian, trace, traceless
from .models import Hermitian, Unitary, YangMills
from .stats import Estimate, estimate


class ComplexModel:
    """Base class. Subclasses set ``N`` and ``fields`` and implement ``drift`` and ``observables``.

    ``drift(state)`` returns the force, defined as in :class:`~matrixmc.Model` by dS = Tr(F dX) or, for U -> exp(i eps p) U,
    by dS = eps Tr(F p). It must be a holomorphic function: no conjugate and no U^+, only the inverse of U.
    """

    N: int
    fields: dict

    def drift(self, state) -> dict:
        raise NotImplementedError

    def observables(self, state) -> dict:
        """Holomorphic functions of the fields, each of shape ``(chains,)``."""
        raise NotImplementedError

    def exact(self) -> dict:
        return {}


class ComplexYangMills(ComplexModel):
    """Yang-Mills matrix model with complex couplings, with or without fermions.

        S = N Tr( -1/4 sum_ab coupling_ab [Xa,Xb]^2 + 1/2 sum_a mass2_a Xa^2 + (2i myers/3) eps_abc Xa Xb Xc ) - log Pf M

    ``coupling`` is a number or a symmetric D x D matrix, ``mass2`` a number or one per matrix. With ``fermions=True``
    (D = 4, 6, 10) M is the operator of :class:`~matrixmc.fermions.PointFermion`, and the Pfaffian keeps its phase; the
    cost grows like N^6. ``fermion_mass`` may be a number, multiplying -i gamma_1 gamma_2 gamma_3 (D = 10).
    """

    def __init__(self, N, D, coupling=1.0, mass2=0.0, myers=0.0, fermions=False, fermion_mass=0.0):
        if N < 2 or D < 2:
            raise ValueError("N and D must be at least 2")
        c = np.broadcast_to(np.asarray(coupling, dtype=complex), (D, D)).copy()
        if abs(c - c.T).max() > 0:
            raise ValueError("coupling must be a number or a symmetric D x D matrix")
        if myers and D < 3:
            raise ValueError("the Myers (cubic) term needs D >= 3")
        self.N, self.D, self.coupling, self.myers = N, D, c, complex(myers)
        self.mass2 = np.broadcast_to(np.asarray(mass2, dtype=complex), (D,)).copy()
        off = c[~np.eye(D, dtype=bool)]
        if (self.mass2.real < -1e-12 * abs(self.mass2)).any() or (off.real < -1e-12 * abs(off)).any():
            raise ValueError("mass2 and coupling need a real part >= 0, otherwise the integral diverges")
        if not (fermions or self.mass2.any() or myers) and off.all() and YangMills(N, D).tail <= 2:
            raise ValueError(f"<Tr X^2> is infinite for N={N}, D={D} without masses, which complex Langevin cannot show")
        self.fermion = None
        if fermions:
            from .fermions import PointFermion

            self.fermion = PointFermion(D, fermion_mass)
        elif fermion_mass:
            raise ValueError("fermion_mass needs fermions=True")
        self.fields = {"X": Hermitian((D,), traceless=True, scale=N**-0.5)}

    def _parts(self, X):
        P = X[:, :, None] @ X[:, None]
        C = P - P.swapaxes(1, 2)  # C[a, b] = [Xa, Xb]
        W = self.coupling[..., None, None] * C
        F4 = (W @ X[:, None] - X[:, None] @ W).sum(2)  # - sum_b c_ab [Xb, [Xa, Xb]]
        F2 = self.mass2[:, None, None] * X
        F3 = 0 * X
        if self.myers:
            for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                F3[:, a] = 2j * self.myers * C[:, b, c]
        return F4, F3, F2

    def drift(self, state):
        X = state["X"]
        F = self.N * sum(self._parts(X))
        if self.fermion:
            F = F - self._pfaffian_force(X)[0]
        return {"X": F}

    def _pfaffian_force(self, X):
        """F with d log Pf M = Tr(F dX), holomorphic in X, and d log Pf M / d log(fermion mass)."""
        op, C, N, n = self.fermion, len(X), self.N, self.fermion.n
        one = np.broadcast_to(np.eye(N, dtype=complex), (C, 1, N, N))
        W = np.linalg.inv(op.dense(X[:, None], one)).reshape(C, n, N * N, n, N * N).transpose(0, 2, 4, 1, 3)
        B = (W.reshape(C, N**4, n * n) @ op.gamma.swapaxes(1, 2).reshape(self.D, n * n).T).reshape(C, N, N, N, N, self.D)
        F = (np.einsum("cklila->caki", B) - np.einsum("cklkja->cajl", B)) / 2
        m = 0.0
        if op.mass:  # the trace part of M is the unit matrix and drops out because G3 is traceless
            m = op.mass / 2 * np.einsum("ckkxy,yx->c", W.reshape(C, N * N, N * N, n, n), op.G3)
        return F, m

    def observables(self, state):
        X, N = state["X"], self.N
        F4, F3, F2 = self._parts(X)
        dot = lambda F: (X * F.swapaxes(-1, -2)).sum((-1, -2, -3))
        S4, S3, S2 = dot(F4) / 4, dot(F3) / 3, dot(F2) / 2
        out = {"action": (S4 + S3 + S2) / N, "trX2": (X * X.swapaxes(-1, -2)).sum((-1, -2, -3)) / N}
        F = self.N * (F4 + F3 + F2)
        if self.fermion:
            G, m = self._pfaffian_force(X)
            F = F - G
            if self.fermion.mass:
                out["fermion_mass"] = -m / N**2  # the derivative of the action with respect to log(mass), over N^2
        out["virial"] = dot(F) / (self.D * (N**2 - 1))
        for a in range(self.D) if np.ptp(self.mass2) or np.ptp(self.coupling[~np.eye(self.D, dtype=bool)]) else ():
            out[f"trX2_{a + 1}"] = (X[:, a] * X[:, a].swapaxes(-1, -2)).sum((-1, -2)) / N
        return out

    def exact(self):
        return {"virial": 1.0}


class LorentzianYangMills(ComplexYangMills):
    """Yang-Mills matrix model with one timelike matrix, weight exp(iS). The first matrix is the time A0.

        S = N Tr( 1/2 [A0,Ai]^2 - 1/4 [Ai,Aj]^2 + gamma/2 ( e^{i eps} A0^2 - e^{-i eps} Ai^2 ) )

    ``gamma`` > 0 is a Lorentz-invariant mass and 0 < ``eps`` < pi a rotation that makes the integral converge; the model is the
    limit eps -> 0, then gamma -> 0. D = 10 is the bosonic part of the Lorentzian IKKT (type IIB) model. ``exact()`` knows
    <tr X^2> for N = 2 where the weight does not oscillate too strongly, for example gamma = 4, eps = 0.8.
    """

    def __init__(self, N, D=10, gamma=1.0, eps=0.1):
        if not (gamma > 0 and 0 < eps < math.pi):
            raise ValueError("the integral converges for gamma > 0 and 0 < eps < pi")
        c = np.full((D, D), -1j)
        c[0, :] = c[:, 0] = 1j
        m = np.full(D, 1j * gamma * np.exp(-1j * eps))
        m[0] = -1j * gamma * np.exp(1j * eps)
        super().__init__(N, D, coupling=c, mass2=m)
        self.gamma, self.eps = gamma, eps

    def exact(self):
        out = super().exact()
        if self.N == 2 and self.D >= 4:
            from .exact import yang_mills_su2_complex

            try:
                t, x = yang_mills_su2_complex(self.D, 1j, -1j, self.mass2[0], self.mass2[1])
            except ValueError:  # not converged: no comparison
                return out
            out |= {"trX2": t + x, "trX2_1": t} | {f"trX2_{i}": x / (self.D - 1) for i in range(2, self.D + 1)}
        return out


class ComplexPolarizedIKKT(ComplexYangMills):
    """:class:`~matrixmc.PolarizedIKKT` with the phase of the Pfaffian, for :func:`langevin`."""

    def __init__(self, N, omega):
        w = omega / N**0.25
        self.omega = omega
        super().__init__(N, 10, mass2=[3 * w**2 / 32] * 3 + [w**2 / 32] * 7, myers=w / 2, fermions=True, fermion_mass=w / 4)

    def observables(self, state):
        out = super().observables(state)
        F4, F3, F2 = self._parts(state["X"])
        dot = lambda F: (state["X"] * F.swapaxes(-1, -2)).sum((-1, -2, -3))
        out["dlogZ"] = -(self.N * (dot(F2) + dot(F3) / 3) + self.N**2 * out["fermion_mass"]) / self.omega
        return out

    def exact(self):
        out = super().exact()
        if self.N in (2, 3):
            from .exact import polarized_ikkt

            out["dlogZ"] = polarized_ikkt(self.N, self.omega)
        return out


class ComplexGrossWitten(ComplexModel):
    """One unitary matrix, S = -(N/2) ( b1 Tr U + b2 Tr U^-1 ), real only for b2 = conj(b1). U(N).

    b1 = b2 = 2/lam is :class:`~matrixmc.GrossWitten`.
    """

    def __init__(self, N, b1, b2):
        self.N, self.b1, self.b2 = N, complex(b1), complex(b2)
        self.fields = {"U": Unitary((), scale=(N * max(abs(self.b1 * self.b2) ** 0.5, 1.0)) ** -0.5)}

    def drift(self, state):
        U = state["U"]
        return {"U": -0.5j * self.N * (self.b1 * U - self.b2 * np.linalg.inv(U))}

    def observables(self, state):
        U = state["U"]
        return {"trU": trace(U) / self.N, "trUinv": trace(np.linalg.inv(U)) / self.N, "trU2": trace(U @ U) / self.N}

    def exact(self):
        from .exact import gross_witten_complex

        try:
            return gross_witten_complex(self.N, self.b1, self.b2)
        except ValueError:  # rounding errors: no comparison
            return {}


def _expi(h):
    """exp(i h) for any complex h (Taylor series with scaling and squaring)."""
    size = float(norm2(h).max()) ** 0.5
    if not math.isfinite(size):
        return np.full_like(h, np.nan)
    k = max(0, math.ceil(math.log2(size)) + 1) if size > 0.5 else 0
    x = 1j * h / 2**k
    out = e = eye_like(h)
    for j in range(14, 0, -1):
        out = e + x @ out / j
    for _ in range(k):
        out = out @ out
    return out


@dataclass(frozen=True)
class ComplexEstimate:
    real: Estimate
    imag: Estimate

    @property
    def value(self):
        return complex(self.real.value, self.imag.value)

    def __str__(self):
        return f"{self.real} {'+' if self.imag.value >= 0 else '-'} {str(self.imag).lstrip('-')} i"

    __repr__ = __str__


@dataclass
class LangevinSamples:
    """Result of :func:`langevin`. ``s["trX2"]`` is a :class:`ComplexEstimate`; ``s.data`` holds the series."""

    model: ComplexModel
    data: dict  # name -> complex array (records, chains)
    drift: np.ndarray  # largest drift since the previous record, (records, chains), in units of its typical size
    norm: np.ndarray  # distance from Hermitian or unitary matrices, (records, chains)
    step: float
    interval: float
    mean_step: float
    state: dict = field(repr=False)
    rng_state: object = field(repr=False, default=None)

    def __getitem__(self, name):
        x = self.data[name]
        return ComplexEstimate(estimate(x.real), estimate(x.imag))

    def __iter__(self):
        return iter(self.data)

    def drift_tail(self, fraction=0.05):
        """(p, s): the largest ``fraction`` of the drifts fits a power law u^-p; s > 0 if an exponential fits better.

        s is the difference of the log-likelihoods in units of its standard deviation (Vuong's test).
        """
        u = np.sort(self.drift.ravel())
        k = max(20, int(fraction * len(u)))
        if len(u) < 2 * k:
            return math.nan, math.nan
        u, u0 = u[-k:], u[-k - 1]
        log = np.log(u / u0)
        p, rate = 1 / log.mean(), 1 / (u - u0).mean()
        d = (np.log(rate) - rate * (u - u0)) - (np.log(p / u0) - (p + 1) * log)
        return float(p), float(d.sum() / (d.std() * k**0.5 + 1e-300))

    def problems(self):
        out = []
        p, s = self.drift_tail()
        if math.isnan(p):
            out.append("too few records to test the tail of the drift; the result may be wrong")
        elif s < -1 or p < 4:
            out.append(f"large drifts fall off like a power, u^-{p:.1f}: the result cannot be trusted")
        elif s < 1:
            out.append("the tail of the drift does not decide between a power and an exponential; a longer run may")
        if "virial" in self.data:
            e = self["virial"]
            if any(q.error > 0 and abs(q.pull(v)) > 5 for q, v in ((e.real, 1.0), (e.imag, 0.0))):
                out.append(f"the virial theorem is violated, {e} instead of 1: the result cannot be trusted")
        half = len(self.norm) // 2
        a, b = self.norm[:half].mean(), self.norm[half:].mean()
        if b > 1.5 * a + 1e-6:
            out.append("the distance from Hermitian or unitary matrices is still growing")
        short = [k for k in self.data if len(self.data[k]) < 50 * max(self[k].real.tau, self[k].imag.tau)]
        if short:
            out.append(f"series shorter than 50 autocorrelation times, errors may be too small: {', '.join(short)}")
        return out

    def summary(self):
        exact = self.model.exact()
        lines = [f"{'':10}{'mean':>30}{'exact':>26}{'pull (re, im)':>16}"]
        for k in self.data:
            e, row = self[k], ""
            if k in exact:
                z = complex(exact[k])
                pull = [f"{q.pull(v):.1f}" if q.error > 0 else "-" for q, v in ((e.real, z.real), (e.imag, z.imag))]
                row = f"{z.real:14.6g} {'+' if z.imag >= 0 else '-'} {abs(z.imag):.6g} i".rjust(26) + ", ".join(pull).rjust(16)
            lines.append(f"{k:10}{str(e):>30}{row}")
        n, m = self.drift.shape
        lines.append(f"{m} chains, Langevin time {n * self.interval:g} each, mean step {self.mean_step:.2g}, "
                     f"distance from real fields {self.norm.mean():.3g}")
        return "\n".join(lines + ["! " + p for p in self.problems()])

    __str__ = summary


def _imaginary_norm(model, state):
    out = 0.0
    for k, f in model.fields.items():
        A = state[k]
        n = norm2(A - dag(A)) if isinstance(f, Hermitian) else norm2(A) + norm2(np.linalg.inv(A)) - 2 * model.N
        out = out + n.reshape(len(n), -1).mean(1) / model.N
    return out


def _cool(model, state, steps):
    """Gauge cooling: complexified SU(N) rotations A -> g A g^-1 that bring the fields closer to real ones."""
    for _ in range(steps):
        H, size = 0.0, 0.0
        for k, f in model.fields.items():
            A = state[k].reshape(len(state[k]), -1, model.N, model.N)
            H = H + (A @ dag(A) - dag(A) @ A).sum(1)
            size = size + norm2(A).sum(1)
            if isinstance(f, Unitary):
                B = np.linalg.inv(A)
                H, size = H + (B @ dag(B) - dag(B) @ B).sum(1), size + norm2(B).sum(1)
        # descent: d/dalpha |g A g^-1|^2 = -2 Tr H^2 at g = exp(-alpha H); second derivative at most about 8 |H|^2 |A|^2
        g = _expi(1j * H * (0.25 / np.maximum(size, 1e-300))[:, None, None])
        gi = np.linalg.inv(g)
        for k in model.fields:
            one = (slice(None),) + (None,) * (state[k].ndim - 3)
            state[k] = g[one] @ state[k] @ gi[one]
    return state


def langevin(model: ComplexModel, time=100.0, chains=8, warmup=None, *, step=0.01, interval=0.1, cooling=1, max_change=0.1,
             seed=None, start=None):
    """Complex Langevin run. Records the observables ``time / interval`` times in each chain.

    Time is measured in units in which a typical matrix element forgets its value after a time of order one.
    ``step`` is the largest step; it is reduced, for each chain separately, where the drift would change the fields by more
    than ``max_change``. The integrator is of second order, but compare two values of ``step``. ``cooling`` is the number of
    gauge cooling steps after each step. ``warmup`` (default time/4) is dropped. ``start`` is a previous result or a state
    with a chain axis in front; without it a run starts from small random Hermitian or from unit matrices.
    """
    records = int(round(time / interval))
    if records < 4:
        raise ValueError("time must be at least 4 intervals")
    if any(getattr(f, "N", None) not in (None, model.N) for f in model.fields.values()):
        raise ValueError("langevin needs matrices that all have the size N of the model")
    xp, N = NumpyBackend(seed), model.N
    if isinstance(start, LangevinSamples):
        if seed is None:
            xp.set_state(start.rng_state)
        start, warmup = start.state, 0.0 if warmup is None else warmup
    warmup = time / 4 if warmup is None else warmup
    if start is not None:
        state = {k: np.array(start[k], dtype=complex) for k in model.fields}
        chains = len(next(iter(state.values())))
    else:
        state = {}
        for k, f in model.fields.items():
            shape = (chains, *f.shape)
            state[k] = f.scale * random_hermitian(xp, shape, N, f.traceless) if isinstance(f, Hermitian) \
                else np.broadcast_to(np.eye(N, dtype=complex), (*shape, N, N)).copy()
    free = {k: getattr(f, "traceless", False) or getattr(f, "special", False) for k, f in model.fields.items()}
    axes = {k: (slice(None),) + (None,) * (len(f.shape) + 2) for k, f in model.fields.items()}

    def drift(st):
        F = model.drift(st)
        return {k: traceless(v) if free[k] else v for k, v in F.items()}

    def move(st, F, noise, dt):
        out = {}
        for k, f in model.fields.items():
            h = -(dt[axes[k]] * f.scale**2) * F[k] + (2 * dt[axes[k]]) ** 0.5 * f.scale * noise[k]
            out[k] = st[k] + h if isinstance(f, Hermitian) else _expi(h) @ st[k]
        return out

    data, drifts, norms, steps = {}, [], [], 0
    for r in range(-int(round(warmup / interval)), records):
        left, largest, tries = np.full(chains, float(interval)), np.zeros(chains), 0
        while (left > 1e-12).any():
            tries += 1
            if tries > 1000 * max(1, interval / step):
                raise RuntimeError("the drift stays so large that the steps have become tiny; the process probably diverges")
            F = drift(state)
            u = np.max([f.scale / N * norm2(F[k]).reshape(chains, -1).max(1) ** 0.5 for k, f in model.fields.items()], axis=0)
            if not np.isfinite(u).all():
                raise RuntimeError("a chain ran away to infinity; use a smaller step or max_change, or more cooling")
            largest = np.where(left > 1e-12, np.maximum(largest, u), largest)
            dt = np.minimum(np.minimum(step, max_change / np.maximum(u, 1e-300)), left)
            noise = {k: random_hermitian(xp, (chains, *f.shape), N, free[k]) for k, f in model.fields.items()}
            G = drift(move(state, F, noise, dt))
            mean = {}
            for k, f in model.fields.items():
                mean[k] = (F[k] + G[k]) / 2
                if isinstance(f, Unitary):  # curvature of the group (Batrouni et al., Phys. Rev. D 32, 2736)
                    mean[k] = mean[k] * (1 + dt[axes[k]] * f.scale**2 * N / 3)
            state = move(state, mean, noise, dt)
            if cooling:
                state = _cool(model, state, cooling)
            left = left - dt
            steps += r >= 0
        if r < 0:
            continue
        for k, v in model.observables(state).items():
            data.setdefault(k, []).append(v)
        drifts.append(largest)
        norms.append(_imaginary_norm(model, state))
    return LangevinSamples(model, {k: np.array(v) for k, v in data.items()}, np.array(drifts), np.array(norms), step, interval,
                           records * interval / max(steps, 1), state, xp.get_state())
