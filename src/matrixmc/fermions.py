"""Adjoint fermions of dimensionally reduced super Yang-Mills theory on a time lattice.

In the continuum the operator is  M = D_t + i gamma_a [X_a, .]  acting on 2(D-1) real spinor components, for
D = 2, 3, 5, 9 matrices. On the lattice D_t becomes a forward difference on one half of the spinor and a
backward difference on the other half:

    M = (D_+ + D_-)/2 + A (D_+ - D_-)/2 + i a gamma_a [X_a, .],      A = i gamma_{D-1} gamma_D,

which removes the doublers and keeps M antisymmetric as a bilinear form. The matrices X_{D-1} and X_D are treated
differently from the others at finite lattice spacing. The Pfaffian has absolute value |det M|^(1/2).
"""
from __future__ import annotations

import functools

import numpy as np

from ._linalg import dag, herm, is_torch, roll, traceless
from .rational import multishift_cg, rational_power

_PAULI = [np.array(m, dtype=complex) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]], [[1, 0], [0, 1]])]

# imaginary antisymmetric anticommuting matrices, D - 2 of them of size D - 1, as products of Pauli matrices (4 = unit)
_SMALL = {2: [], 3: [(2,)], 5: [(2, 4), (1, 2), (3, 2)],
          9: [(2, 2, 2), (2, 4, 1), (2, 4, 3), (1, 2, 4), (3, 2, 4), (4, 1, 2), (4, 3, 2)]}

DIFFERENCE = {"simple": (-1.0, 1.0, 0.0), "forward2": (-1.5, 2.0, -0.5)}  # D_+ f = c0 f(t) + c1 f(t+a) + c2 f(t+2a)


def gamma_matrices(D):
    """D Hermitian anticommuting matrices of size 2(D-1); i gamma_{D-1} gamma_D is diagonal."""
    if D not in _SMALL:
        raise ValueError("supersymmetric models exist for D = 2, 3, 5 and 9 matrices")
    small = [functools.reduce(np.kron, [_PAULI[i - 1] for i in p]) for p in _SMALL[D]]
    one = np.eye(D - 1)
    return np.array([np.kron(_PAULI[2], g) for g in small] + [np.kron(_PAULI[0], one), np.kron(_PAULI[1], one)])


class AdjointFermion:
    """The operator M and its derivatives. Fields have shape ``(..., sites, 2(D-1), N, N)``."""

    def __init__(self, D, sites, a, kinetic="simple", antiperiodic=True):
        self.D, self.sites, self.a = D, sites, a
        self.gamma = gamma_matrices(D)
        self.A = np.diag(1j * self.gamma[D - 2] @ self.gamma[D - 1]).real.copy()
        self.c = DIFFERENCE[kinetic]
        self.sign = np.ones(sites)
        if antiperiodic:
            self.sign[-1] = -1.0  # for the link from the last site to the first
        self._cache = {}

    def _const(self, name, ref):
        """A constant array on the device of ``ref``."""
        value = getattr(self, name)
        if not is_torch(ref):
            return value
        key = (name, ref.device)
        if key not in self._cache:
            import torch

            self._cache[key] = torch.as_tensor(value, device=ref.device)
        return self._cache[key]

    def bind(self, X, U):
        """Precompute what depends on X (..., sites, D, N, N) and U (..., sites, N, N)."""
        g = self._const("gamma", X)
        n, N = 2 * (self.D - 1), X.shape[-1]
        # sum_a gamma_a (x) X_a as one matrix of size nN
        G = (X[..., :, None, :, None, :] * g[:, :, None, :, None]).sum(-5)
        G = G.reshape(*X.shape[:-3], n * N, n * N)
        V = U[..., None, :, :]
        return {"G": G, "V": V, "Vd": dag(V)}

    def fwd(self, f, b):
        s = self._const("sign", f)[:, None, None, None]
        return s * (b["V"] @ roll(f, -1, -4) @ b["Vd"])

    def bwd(self, f, b):
        s = self._const("sign", f)[:, None, None, None]
        return roll(s * (b["Vd"] @ f @ b["V"]), 1, -4)

    def _yukawa(self, f, b, sign):
        # i a gamma_a [X_a, f]; sign = -1 for the adjoint (the term is anti-Hermitian)
        *lead, n, N, _ = f.shape
        left = (b["G"] @ f.reshape(*lead, n * N, N)).reshape(f.shape)
        # f X with spinor contraction: transpose colour so that the same product can be used
        ft = f.swapaxes(-1, -2)
        right = (b["GT"] @ ft.reshape(*lead, n * N, N)).reshape(f.shape).swapaxes(-1, -2)
        return (sign * 1j * self.a) * (left - right)

    def prepare(self, X, U):
        b = self.bind(X, U)
        g = self._const("gamma", X)
        n, N = 2 * (self.D - 1), X.shape[-1]
        GT = (X.swapaxes(-1, -2)[..., :, None, :, None, :] * g[:, :, None, :, None]).sum(-5)
        b["GT"] = GT.reshape(*X.shape[:-3], n * N, n * N)
        return b

    def _hop(self, f, b, dagger):
        c0, c1, c2 = self.c
        A = self._const("A", f)[:, None, None]
        F, B = self.fwd(f, b), self.bwd(f, b)
        P = c1 * F + c0 * f  # D_+ f
        Q = -c1 * B - c0 * f  # D_- f = -(D_+)^dagger f
        if c2:
            P = P + c2 * self.fwd(F, b)
            Q = Q - c2 * self.bwd(B, b)
        if dagger:
            P, Q = -Q, -P
        return ((1 + A) * P + (1 - A) * Q) / 2

    def apply(self, f, b):
        return self._hop(f, b, False) + self._yukawa(f, b, 1)

    def apply_dagger(self, f, b):
        return self._hop(f, b, True) + self._yukawa(f, b, -1)

    def force(self, left, right, b):
        """F_X, F_U with d Re<left, M right> = sum Tr(F_X dX) + sum Tr(F_U p) for U -> exp(i p) U.

        Axes in front of the site axis are kept; sum over them where needed.
        """
        g = self._const("gamma", right)
        *lead, n, N, _ = right.shape
        # Re Tr( l^+ i a gamma [dX, r] ) = Re Tr dX i a (r l^+ - l^+ r) gamma
        gl = (g.reshape(self.D, n, n) @ left.reshape(*lead, 1, n, N * N)).reshape(*lead, self.D, n, N, N)
        r = right[..., None, :, :, :]
        FX = herm(1j * self.a * (r @ dag(gl) - dag(gl) @ r).sum(-3))
        c0, c1, c2 = self.c
        A = self._const("A", right)[:, None, None]
        lp, lm = (1 + A) / 2 * left, (1 - A) / 2 * left
        # D_+ = c0 + c1 F + c2 F F and D_- = -c0 - c1 F^+ - c2 F^+ F^+, with F the forward transport
        G = self._dF(c1 * lp, right, b) - self._dF(c1 * right, lm, b)
        if c2:
            G = G + self._dF(c2 * lp, self.fwd(right, b), b) + self._dF(c2 * self.bwd(lp, b), right, b)
            G = G - self._dF(c2 * right, self.fwd(lm, b), b) - self._dF(c2 * self.bwd(right, b), lm, b)
        return FX, G

    def _dF(self, left, right, b):
        Y = self.fwd(right, b)
        L = dag(left)
        return herm(1j * (Y @ L - L @ Y)).sum(-3)

    def dense(self, X, U):
        """M as a matrix of size sites * 2(D-1) * N^2, shape ``(chains, size, size)`` (NumPy)."""
        n, N = 2 * (self.D - 1), X.shape[-1]
        size = self.sites * n * N * N
        e = np.eye(size, dtype=complex).reshape(1, size, self.sites, n, N, N)
        e = np.broadcast_to(e, (len(X), *e.shape[1:]))
        b = self.prepare(X[:, None], U[:, None])
        return self.apply(e, b).reshape(len(X), size, size).swapaxes(1, 2)

    def log_det(self, X, U):
        """log |det M|, the phase of det M, and the forces of log |det M| (dense; for small systems)."""
        M = self.dense(X, U)
        phase, logdet = np.linalg.slogdet(M)
        n, N = 2 * (self.D - 1), X.shape[-1]
        size = M.shape[-1]
        # Re Tr(M^-1 dM) = sum_j Re < (M^-1)^+ e_j, dM e_j >
        left = dag(np.linalg.inv(M)).swapaxes(1, 2).reshape(len(X), size, self.sites, n, N, N)
        right = np.broadcast_to(np.eye(size, dtype=complex).reshape(1, size, self.sites, n, N, N), left.shape)
        FX, FU = self.force(left, right, self.prepare(X[:, None], U[:, None]))
        return logdet, phase, FX.sum(1), FU.sum(1)


class PseudoFermion:
    """|det M|^(1/2) = det(M^+ M)^(1/4) as a Gaussian integral over bosonic fields phi, for the rational HMC.

    The weight is exp(-phi^+ K^(-1/4) phi) with K = M^+ M. The powers of K are rational functions on
    [bound / condition, bound], where ``bound`` follows the largest eigenvalue. ``check`` holds the largest
    deviation of phi^+ K^(-1/4) phi from its value in the heat bath: it grows when an eigenvalue leaves the interval.
    """

    def __init__(self, op, condition=1e5, tol=1e-7, cg_tol=1e-9, force_tol=1e-6):
        self.op, self.condition, self.tol = op, condition, tol
        self.cg_tol, self.force_tol = cg_tol, force_tol
        self.phi, self.bound, self.check, self.iterations = None, None, 0.0, 0

    def _K(self, b):
        return lambda v: self.op.apply_dagger(self.op.apply(v, b), b)

    def _largest(self, K, v):
        for _ in range(12):
            v = v / float(_norm2(v).max()) ** 0.5
            v = K(v)
        w = K(v)
        return float((abs(_inner(v, w)) / _norm2(v)).max())

    def _power(self, K, p, v, tol):
        c0, c, b, _ = rational_power(p, self.condition, self.tol)
        x, n = multishift_cg(K, v, b * self.bound, tol)
        self.iterations += n
        c = c * self.bound ** (p + 1)
        return c0 * self.bound**p * v, c, x

    def refresh(self, X, U, backend):
        op, N = self.op, X.shape[-1]
        shape = (X.shape[0], op.sites, 2 * (op.D - 1), N, N)
        noise = lambda: traceless((backend.normal(shape) + 1j * backend.normal(shape)) / 2**0.5)
        K = self._K(op.prepare(X, U))
        eta = noise()
        # Power iteration underestimates; the margin also covers the change along a trajectory. Powers of two make
        # the approximation the same function before and after a trajectory, up to rare changes between trajectories.
        self.bound = 2.0 ** np.ceil(np.log2(1.5 * self._largest(K, eta)))
        v, c, x = self._power(K, 0.125, eta, self.cg_tol)
        self.phi = v + _combine(c, x)
        v, c, x = self._power(K, -0.25, self.phi, self.cg_tol)
        S, S0 = _inner(self.phi, v + _combine(c, x)), _norm2(eta)
        self.check = max(self.check, float((abs(S - S0) / S0).max()))

    def action_and_force(self, X, U, force=True):
        b = self.op.prepare(X, U)
        v, c, x = self._power(self._K(b), -0.25, self.phi, self.cg_tol if not force else min(self.cg_tol, self.force_tol))
        S = _inner(self.phi, v + _combine(c, x))
        # dS = -sum_k c_k 2 Re < M x_k, dM x_k >
        w = c if not is_torch(x) else x.real.new_tensor(c)
        b1 = {k: a[:, None] for k, a in b.items()}
        left = -2 * w[:, None, None, None, None] * self.op.apply(x, b1)
        FX, FU = self.op.force(left, x, b1)
        return S, FX.sum(1), FU.sum(1)


def _norm2(v):
    return (v.real**2 + v.imag**2).reshape(v.shape[0], -1).sum(1)


def _inner(a, b):
    return (a.real * b.real + a.imag * b.imag).reshape(a.shape[0], -1).sum(1)


def _combine(c, x):
    w = c if not is_torch(x) else x.real.new_tensor(c)
    return (w[:, None, None, None, None] * x).sum(1)
