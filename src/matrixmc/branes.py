"""D-brane positions from non-commuting matrices: the maximally diagonal gauge.

Hotta-Nishimura-Tsuchiya (hep-th/9811220); Azeyanagi-Hanada-Hirata-Shimada (arXiv:0901.4073).
"""
from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _top_vector(a00, a01, a02, a11, a12, a22):
    """Unit eigenvector of the largest eigenvalue of a symmetric 3x3 matrix."""
    q = (a00 + a11 + a22) / 3
    p2 = ((a00 - q) ** 2 + (a11 - q) ** 2 + (a22 - q) ** 2 + 2 * (a01**2 + a02**2 + a12**2)) / 6
    if p2 > 0:
        p = np.sqrt(p2)
        b00, b11, b22 = (a00 - q) / p, (a11 - q) / p, (a22 - q) / p
        b01, b02, b12 = a01 / p, a02 / p, a12 / p
        det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
        t = 2 * np.cos(np.arccos(min(1.0, max(-1.0, det / 2))) / 3)
        b00, b11, b22 = b00 - t, b11 - t, b22 - t
        # any cross product of two rows of B - t is the eigenvector; take the longest
        x = (b01 * b12 - b02 * b11, b02 * b01 - b00 * b12, b00 * b11 - b01 * b01)
        y = (b01 * b22 - b02 * b12, b02 * b02 - b00 * b22, b00 * b12 - b01 * b02)
        z = (b11 * b22 - b12 * b12, b12 * b02 - b01 * b22, b01 * b12 - b11 * b02)
        nx = x[0] ** 2 + x[1] ** 2 + x[2] ** 2
        ny = y[0] ** 2 + y[1] ** 2 + y[2] ** 2
        nz = z[0] ** 2 + z[1] ** 2 + z[2] ** 2
        v, n = x, nx
        if ny > n:
            v, n = y, ny
        if nz > n:
            v, n = z, nz
        if n > 1e-12:
            n = np.sqrt(n)
            return v[0] / n, v[1] / n, v[2] / n
    w = np.linalg.eigh(np.array([[a00, a01, a02], [a01, a11, a12], [a02, a12, a22]]))[1][:, 2]
    return w[0], w[1], w[2]


@nb.njit(cache=True)
def _sweeps(A, V, tol, max_sweeps):
    # Jacobi rotations: each one maximises sum_m (A_ii^2 + A_jj^2) in the (i,j) plane exactly.
    # Stops when a full sweep gains less than tol of the total.
    D, N, _ = A.shape
    for sweep in range(max_sweeps):
        gain = total = 0.0
        for i in range(N - 1):
            for j in range(i + 1, N):
                g00 = g01 = g02 = g11 = g12 = g22 = 0.0
                for m in range(D):
                    h0 = A[m, i, i].real - A[m, j, j].real
                    h1, h2 = 2 * A[m, i, j].real, 2 * A[m, i, j].imag
                    g00 += h0 * h0
                    g01 += h0 * h1
                    g02 += h0 * h2
                    g11 += h1 * h1
                    g12 += h1 * h2
                    g22 += h2 * h2
                v0, v1, v2 = _top_vector(g00, g01, g02, g11, g12, g22)
                if v0 < 0:
                    v0, v1, v2 = -v0, -v1, -v2
                if v0 >= 1:
                    continue
                c = np.sqrt((v0 + 1) / 2)
                s = (v1 - 1j * v2) / (2 * c)
                top = (v0 * v0 * g00 + v1 * v1 * g11 + v2 * v2 * g22
                       + 2 * (v0 * v1 * g01 + v0 * v2 * g02 + v1 * v2 * g12))
                gain += max(0.0, top - g00) / 2
                sc = np.conj(s)
                for m in range(D):
                    for k in range(N):
                        a, b = A[m, k, i], A[m, k, j]
                        A[m, k, i], A[m, k, j] = c * a + s * b, c * b - sc * a
                    for k in range(N):
                        a, b = A[m, i, k], A[m, j, k]
                        A[m, i, k], A[m, j, k] = c * a + sc * b, c * b - s * a
                for k in range(N):
                    a, b = V[k, i], V[k, j]
                    V[k, i], V[k, j] = c * a + s * b, c * b - sc * a
        for m in range(D):
            for k in range(N):
                total += A[m, k, k].real ** 2
        if gain <= tol * total:
            return sweep + 1
    return -1


@dataclass
class Branes:
    """Matrices in the maximally diagonal gauge."""

    X: np.ndarray  # (configs, D, N, N)
    V: np.ndarray  # X = V^+ X_original V
    spread: np.ndarray  # relative spread of the maximum over the restarts (0: all agree; NaN for one start)

    @property
    def positions(self):
        """Brane positions, shape ``(configs, N, D)``."""
        return np.einsum("cmii->cim", self.X).real

    def radii(self):
        return np.linalg.norm(self.positions, axis=-1).ravel()

    def pairs(self):
        """Distance d of every pair and z = sqrt(N) X_ij in the D-1 directions transverse to it.

        Returns ``d`` of shape (pairs,) and complex ``z`` of shape (pairs, D-1).
        """
        C, D, N, _ = self.X.shape
        i, j = np.triu_indices(N, 1)
        p = self.positions
        r = (p[:, i] - p[:, j]).reshape(-1, D)
        off = np.sqrt(N) * self.X[:, :, i, j].swapaxes(1, 2).reshape(-1, D)
        d = np.linalg.norm(r, axis=1)
        # orthonormal basis perpendicular to r (Householder reflection taking r/d to an axis)
        n = r / d[:, None]
        u = n.copy()
        sgn = np.where(n[:, 0] >= 0, 1.0, -1.0)
        u[:, 0] += sgn
        u /= np.linalg.norm(u, axis=1)[:, None]
        z = off - 2 * u * (u * off).sum(1)[:, None]
        return d, z[:, 1:]


def maximally_diagonalize(X, restarts=2, tol=1e-9, max_sweeps=2000, seed=0) -> Branes:
    """Rotate each configuration to maximise sum_a sum_i (Xa_ii)^2.

    ``X`` has shape ``(configs, D, N, N)`` or ``(D, N, N)``. The search starts from the given gauge
    and from ``restarts - 1`` random ones; the best maximum is kept and ``Branes.spread`` tells how well they agreed.
    Each search stops when a sweep over all pairs increases the sum by less than ``tol`` of its value.
    """
    X = np.asarray(X, dtype=complex)
    if X.ndim == 3:
        X = X[None]
    if X.ndim != 4:
        raise ValueError("X must have shape (configs, D, N, N); for a time lattice pass one time slice")
    rng = np.random.default_rng(seed)
    C, D, N, _ = X.shape
    outX, outV, spread = np.empty_like(X), np.empty((C, N, N), complex), np.zeros(C)
    for c in range(C):
        vals, best = [], -np.inf
        for r in range(max(1, restarts)):
            q = np.eye(N, dtype=complex)
            if r:
                q = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))[0]
            A = np.ascontiguousarray(q.conj().T @ X[c] @ q)
            V = np.ascontiguousarray(q)
            if _sweeps(A, V, tol, max_sweeps) < 0:
                raise RuntimeError(f"no convergence in {max_sweeps} sweeps (configuration {c}); raise max_sweeps or tol")
            v = (np.einsum("mii->mi", A).real ** 2).sum()
            vals.append(v)
            if v > best:
                best, outX[c], outV[c] = v, A, V
        spread[c] = np.nan if len(vals) == 1 else (max(vals) - min(vals)) / max(vals) if max(vals) > 0 else 0.0
    return Branes(outX, outV, spread)


def radial_density(r, D, bins):
    """rho(r) normalised so that its integral over R^D is one. Returns bin centres and rho."""
    from scipy.special import gamma

    h, e = np.histogram(r, bins)
    shell = np.pi ** (D / 2) / gamma(D / 2 + 1) * np.diff(e**D)
    return (e[1:] + e[:-1]) / 2, h / len(r) / shell
