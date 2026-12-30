"""Scalar field theory on the fuzzy onion: concentric fuzzy spheres of sizes 1, 2, ..., M (arXiv:2309.00576)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal

from ._linalg import is_torch, norm2, trace
from .models import Hermitian, Model


def polarization_tensors(N):
    """The matrices T_lm with Tr T T^+ = 1, [L_i, [L_i, T_lm]] = l (l + 1) T_lm and [L_3, T_lm] = m T_lm for m >= 0.

    T_lm has entries (i, i + m) only. Returns a list over m = 0, ..., N - 1 of orthogonal matrices of size N - m with these entries
    in the rows l = m, ..., N - 1. The signs follow from T_ll > 0 and the lowering operator, T_lm ~ -[L_-, T_l,m+1], for every N,
    which makes tensors of different N comparable.
    """
    j = (N - 1) / 2
    s = j - np.arange(N)  # eigenvalues of L_3
    up = np.sqrt(np.maximum(j * (j + 1) - s[1:] * (s[1:] + 1), 0))  # <i|L_+|i+1>
    out = [None] * N
    for m in reversed(range(N)):
        # [L_i,[L_i,T]] = 2 j(j+1) T - 2 L_i T L_i on the diagonal m
        d = 2 * j * (j + 1) - 2 * s[: N - m] * s[m:]
        e = -up[: N - m - 1] * up[m:]
        v = eigh_tridiagonal(d, e)[1].T if N - m > 1 else np.ones((1, 1))
        v[0] *= np.sign(v[0].sum())
        if m < N - 1:
            low = np.zeros((N - m - 1, N - m))  # -[L_-, T]
            low[:, 1:] -= out[m + 1] * up[: N - m - 1]
            low[:, :-1] += out[m + 1] * up[m:]
            v[1:] *= np.sign((low * v[1:]).sum(1, keepdims=True))
        out[m] = v
    return out


class FuzzyOnion(Model):
    """A Hermitian scalar field on a ball made of M concentric fuzzy spheres (arXiv:2309.00576).

    The layer at radius r = N spacing is an N x N matrix, N = 1, ..., M, called ``X1``, ..., ``XM``. With Psi the block-diagonal matrix of all,

        S = 4 pi spacing^2 Tr r ( a Psi K Psi + b Psi^2 + c Psi^4 ),    K = [L_i, [L_i, .]] / r^2 - d^2/dr^2 - (2/r) d/dr.

    K is minus the Laplace operator. The radial derivatives compare neighbouring layers through the coefficients of the same Y_lm,
    and the field vanishes outside the ball. The quadratic part must be positive if c = 0.

    Observables: ``action``, divided by the number of variables; ``virial``, exactly 1; ``phi2``, the average of Psi^2 over the ball;
    ``phi``, |average of Psi| over the ball; ``phi_outer`` = |Tr X_M|/M. Both are large in the uniformly ordered phase.
    """

    def __init__(self, M, a=1.0, b=0.0, c=0.0, spacing=1.0):
        if M < 1 or not (a > 0 and c >= 0 and spacing > 0 and np.isfinite([a, b, c, spacing]).all()):
            raise ValueError("M, a and spacing must be positive, c must not be negative, and all must be finite")
        self.N, self.M, self.a, self.b, self.c, self.spacing = M, M, float(a), float(b), float(c), float(spacing)
        n = np.arange(1, M + 1)
        self.dof = int((n**2).sum())
        self.weight = 4 * np.pi * self.spacing**3 * n  # S = sum_N weight_N Tr(...)
        # the largest eigenvalue of the kinetic term of a layer is about (4 + 1) a / spacing^2
        stiff = 2 * self.weight * (5 * self.a / self.spacing**2 + abs(b))
        self.fields = {f"X{k}": Hermitian((), scale=1 / stiff[k - 1] ** 0.5, N=int(k)) for k in n}
        # quadratic form for the entries (i, i + m) of all layers, in a row from the layer m + 1 to M
        tensors = [polarization_tensors(int(k)) for k in n]
        self.kernels = [self._kernel(m, tensors) for m in range(M)]
        self.lowest = min(np.linalg.eigvalsh(Q)[0] for Q in self.kernels)
        if self.c == 0 and self.lowest <= 0:
            raise ValueError("the integral diverges: the quadratic part of the action is not positive and c = 0")
        self._cache = {}

    def _kernel(self, m, tensors):
        n = np.arange(m + 1, self.M + 1)
        T = [tensors[k - 1][m] for k in n]
        start = np.concatenate([[0], np.cumsum(n - m)])
        Q = np.zeros((start[-1],) * 2)
        # Y_lm = (N / 4 pi)^(1/2) T_lm, so that c_lm = (4 pi / N)^(1/2) Tr(T_lm^+ X)
        w = np.sqrt(4 * np.pi / n)
        for i, k in enumerate(n):
            l = np.arange(m, k)
            # the measure 4 pi r^2 spacing / (4 pi) times K, acting on the coefficients c
            diag = self.a * self.spacing * (2.0 * k**2 + l * (l + 1)) + self.b * self.spacing**3 * k**2
            Q[start[i]:start[i + 1], start[i]:start[i + 1]] = w[i] ** 2 * (T[i].T * diag) @ T[i]
            if i + 1 < len(n):  # -N (N+1) c^(N) c^(N+1), for the l that both layers have
                q = -self.a * self.spacing * k * (k + 1) * w[i] * w[i + 1] * T[i].T @ T[i + 1][: k - m]
                Q[start[i]:start[i + 1], start[i + 1]:start[i + 2]] = q
                Q[start[i + 1]:start[i + 2], start[i]:start[i + 1]] = q.T
        return Q

    def _on_device(self, m, ref):
        if not is_torch(ref):
            return self.kernels[m]
        if (m, ref.device) not in self._cache:
            self._cache[m, ref.device] = ref.new_tensor(self.kernels[m])
        return self._cache[m, ref.device]

    def _quadratic(self, X):
        """The quadratic part of the action and its derivative, a list of matrices with dS = sum Tr(F dX)."""
        S, F = 0.0, [0 * x for x in X]
        for m in range(self.M):
            v = [x.diagonal(m, -2, -1) if is_torch(x) else np.diagonal(x, m, -2, -1) for x in X[m:]]
            if is_torch(X[0]):
                import torch

                v = torch.cat(v, -1)
            else:
                v = np.concatenate(v, -1)
            Q = self._on_device(m, v.real)
            u = v.real @ Q + 1j * (v.imag @ Q)
            S = S + (1 if m == 0 else 2) * (u.real * v.real + u.imag * v.imag).sum(-1)
            at = 0
            for k in range(m + 1, self.M + 1):
                i = np.arange(k - m)
                part = 2 * u[:, at:at + k - m]
                F[k - 1][:, i, i + m] = part
                if m:
                    F[k - 1][:, i + m, i] = part.conj()
                at += k - m
        return S, F

    def _parts(self, state):
        X = [state[k] for k in self.fields]
        S2, F = self._quadratic(X)
        S4 = 0.0
        if self.c:
            for i, x in enumerate(X):
                y = x @ x
                S4 = S4 + self.c * self.weight[i] * norm2(y)
                F[i] = F[i] + 4 * self.c * self.weight[i] * (y @ x)
        return S2, S4, F

    def action_and_force(self, state):
        S2, S4, F = self._parts(state)
        return S2 + S4, dict(zip(self.fields, F))

    def observables(self, state):
        X = [state[k] for k in self.fields]
        S2, S4, _ = self._parts(state)
        n = np.arange(1, self.M + 1)
        volume = float((n**2).sum())
        return {
            "action": (S2 + S4) / self.dof,
            "virial": (2 * S2 + 4 * S4) / self.dof,
            "phi2": sum(k * norm2(x) for k, x in zip(n.tolist(), X)) / volume,
            "phi": abs(sum(k * trace(x).real for k, x in zip(n.tolist(), X))) / volume,
            "phi_outer": abs(trace(X[-1]).real) / self.M,
        }

    def exact(self):
        out = {"virial": 1.0}
        if self.c == 0:
            out["action"] = 0.5
            total = 0.0
            for m, Q in enumerate(self.kernels):  # <v v^+> = Q^-1 / 2, twice for the diagonals +m and -m
                size = np.concatenate([np.full(k - m, k) for k in range(m + 1, self.M + 1)])
                total += (1 if m == 0 else 2) * (size * np.diagonal(np.linalg.inv(Q))).sum() / 2
            out["phi2"] = float(total / sum(k**2 for k in range(1, self.M + 1)))
        return out
