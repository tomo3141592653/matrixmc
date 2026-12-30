"""Lattice gauge theory with any number of directions reduced to a single site (partial Eguchi-Kawai reduction)."""
from __future__ import annotations

import numpy as np

from ._linalg import dag, is_torch, trace
from .models import Model, Unitary


class LatticeGauge(Model):
    """SU(N) lattice gauge theory on a periodic lattice of ``shape`` sites, optionally twisted.

        S = -sum_x sum_{a<b} N/lam_ab 2 Re( z_ab Tr U_a(x) U_b(x+a) U_a(x+b)^+ U_b(x)^+ ),   z_ab = exp(2 pi i twist_ab / N)

    A direction of length 1 is reduced: ``shape=(1, 1, 1, 1)`` is the model of :class:`EguchiKawai`, ``(8, 8, 1, 1)`` keeps
    two directions, and ``(8, 8, 8, 4)`` is the usual Wilson action, with lam = 2 N^2 / beta.

    ``lam`` is the lattice 't Hooft coupling, one number or a symmetric D x D matrix with one value for each plane (for
    different lattice spacings in different directions). ``twist`` is an integer or an antisymmetric integer matrix;
    the factor z_ab stands at every plaquette of the plane.

    Observables: ``plaquette``, the average of Re(z Tr P)/N over all planes; ``plaquette_ab`` for each plane if they are not all
    equivalent; ``loop_a``, the average of |Tr W|/N over the closed straight lines W in direction a = 1, ..., D. It is of order
    1/N as long as the center symmetry is not broken, which reduction needs.
    """

    def __init__(self, N, shape, lam, twist=0):
        from .models import EguchiKawai

        given = np.atleast_1d(shape)
        shape = tuple(int(L) for L in given)
        if len(shape) < 2 or min(shape) < 1 or (given != shape).any():
            raise ValueError("shape must contain the integer lengths of at least two directions, each at least 1")
        D = len(shape)
        lam = np.asarray(lam, dtype=float)
        if lam.ndim == 0:
            lam = np.full((D, D), float(lam))
        plane = np.triu_indices(D, 1)
        if lam.shape != (D, D) or not np.allclose(lam[plane], lam.T[plane]) or not (lam[plane] > 0).all():
            raise ValueError("lam must be a positive number or a symmetric D x D matrix of positive numbers")
        self.twist = EguchiKawai(N, D, 1.0, twist).twist
        self.N, self.D, self.shape, self.lam = N, D, shape, lam
        self.z = np.exp(2j * np.pi * self.twist / N)
        self.planes = list(zip(*(p.tolist() for p in plane)))
        # with a twist, more than three directions are not equivalent even if all planes have the same twist
        self.alike = (D < 4 or not self.twist.any()) and len({(lam[p], frozenset((shape[p[0]], shape[p[1]])), abs(self.twist[p])) for p in self.planes}) == 1
        self.fields = {"U": Unitary((*shape, D), special=True, scale=(lam[plane].min() / N / (D - 1)) ** 0.5 / 2)}

    def _shift(self, A, a, n):
        """A(x + n a) for an array of matrices of shape (chains, *shape, N, N)."""
        if self.shape[a] == 1:
            return A
        return A.roll(-n, 1 + a) if is_torch(A) else np.roll(A, -n, 1 + a)

    def _plaquettes(self, U):
        for a, b in self.planes:
            Ua, Ub = U[..., a, :, :], U[..., b, :, :]
            yield a, b, self.z[a, b] * (Ua @ self._shift(Ub, a, 1) @ dag(Ub @ self._shift(Ua, b, 1)))

    def action_and_force(self, state):
        U = state["U"]
        S, F = 0.0, 0 * U
        for a, b, P in self._plaquettes(U):
            k = self.N / self.lam[a, b]
            S = S - 2 * k * trace(P).real.reshape(len(U), -1).sum(1)
            Ua, Ub = U[..., a, :, :], U[..., b, :, :]
            # d Tr P = i eps Tr p A, with A the loop opened at the varied link; P appears in the forces of four links
            A = P - self._shift(dag(Ub) @ P @ Ub, b, -1)
            B = self._shift(dag(Ua) @ P @ Ua, a, -1) - P
            F[..., a, :, :] += -1j * k * (A - dag(A))
            F[..., b, :, :] += -1j * k * (B - dag(B))
        return S, {"U": F}

    def loops(self, U, a):
        """The products W of the links along the closed straight lines in direction a = 0, ..., D - 1, one for each point of
        the lattice without this direction: shape ``(chains, *others, N, N)``."""
        V = U[..., a, :, :]
        V = V.movedim(1 + a, 0) if is_torch(V) else np.moveaxis(V, 1 + a, 0)
        W = V[0]
        for v in V[1:]:
            W = W @ v
        return W

    def observables(self, state):
        U, N = state["U"], self.N
        mean = lambda v: v.reshape(len(U), -1).mean(1)
        planes = {f"plaquette_{a + 1}{b + 1}": mean(trace(P).real) / N for a, b, P in self._plaquettes(U)}
        out = {"plaquette": sum(planes.values()) / len(planes)}
        if not self.alike:
            out |= planes
        return out | {f"loop_{a + 1}": mean(abs(trace(self.loops(U, a)))) / N for a in range(self.D)}

    def exact(self):
        if self.N == self.D == 2:
            from .exact import lattice_gauge_su2

            return {"plaquette": lattice_gauge_su2(self.lam[0, 1], self.shape[0] * self.shape[1], int(self.twist[0, 1]) % 2)}
        return {}
