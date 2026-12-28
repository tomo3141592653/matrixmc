"""Low-lying gauge-invariant states of small matrix quantum mechanics, from the Hamiltonian in a truncated Fock space.

The basis holds all states with at most ``cutoff`` oscillator quanta in total. This cutoff commutes with SU(N) and SO(D), and
the matrix elements are exact inside it, so that without fermions every energy is an upper bound that falls as the cutoff grows.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np


def structure_constants(N):
    """Hermitian traceless generators with Tr(t_a t_b) = delta_ab, and f with [t_a, t_b] = i f_abc t_c."""
    t = []
    for i, j in itertools.combinations(range(N), 2):
        for z in (1, -1j):
            m = np.zeros((N, N), complex)
            m[i, j], m[j, i] = z, np.conj(z)
            t.append(m / math.sqrt(2))
    for k in range(1, N):
        d = np.zeros(N)
        d[:k], d[k] = 1, -k
        t.append(np.diag(d / math.sqrt(k * (k + 1))).astype(complex))
    t = np.array(t)
    c = np.einsum("aij,bjk,cki->abc", t, t, t)
    return t, ((c - c.transpose(1, 0, 2)) / 1j).real


class _Fock:
    """States of K bosonic modes with at most n quanta, times 2^F fermion states. Operators map between cutoffs exactly."""

    def __init__(self, K, F, top):
        self.K, self.F, self.top = K, F, top
        size = math.comb(top + K, K) << F
        if size > 3_000_000:
            best = max((c for c in range(top - 2) if math.comb(c + 2 + K, K) << F <= 3_000_000), default=0)
            raise ValueError(f"the basis is too large; the largest possible cutoff for this model is {best}")
        states = np.zeros((1, K), dtype=np.int16)
        shells = [states]
        for _ in range(top):  # add one quantum at or after the last occupied mode, so that every state appears once
            last = np.where(shells[-1] > 0, np.arange(K), 0).max(1)
            new = []
            for k in range(K):
                s = shells[-1][last <= k].copy()
                s[:, k] += 1
                new.append(s)
            shells.append(np.concatenate(new))
        self.states = np.concatenate(shells)
        self.count = np.cumsum([len(s) for s in shells])
        self.weight = np.array([(top + 1) ** i for i in range(K)], dtype=object if K * math.log2(top + 1) > 62 else np.int64)
        keys = (self.states * self.weight).sum(1)
        self.order = np.argsort(keys)
        self.keys = keys[self.order]

    def dim(self, n):
        return int(self.count[n]) << self.F

    def _with_fermions(self, m):
        from scipy.sparse import identity, kron

        return kron(m, identity(1 << self.F), format="csr") if self.F else m

    def lower(self, k, n):
        """Annihilation operator of boson k from cutoff n to cutoff n (nothing is cut off)."""
        from scipy.sparse import csr_matrix

        s = self.states[: self.count[n]]
        col = np.nonzero(s[:, k])[0]
        to = s[col].copy()
        to[:, k] -= 1
        row = self.order[np.searchsorted(self.keys, (to * self.weight).sum(1))]
        return self._with_fermions(csr_matrix((np.sqrt(s[col, k].astype(float)), (row, col)), shape=(self.count[n],) * 2))

    def x(self, k, n, omega):
        """Position operator from cutoff n to cutoff n + 1."""
        from scipy.sparse import csr_matrix

        a = self.lower(k, n + 1)
        down = a[:, : self.dim(n)]
        up = csr_matrix(a.T)[:, : self.dim(n)]
        return (down + up) / math.sqrt(2 * omega)

    def fermion(self, k, n):
        """Annihilation operator of fermion k (Jordan-Wigner)."""
        from scipy.sparse import csr_matrix, identity, kron

        m = np.eye(1)
        for j in range(self.F):
            m = np.kron(m, np.diag([1.0, -1.0]) if j < k else np.array([[0.0, 1.0], [0.0, 0.0]]) if j == k else np.eye(2))
        return kron(identity(self.count[n]), csr_matrix(m), format="csr")


@dataclass
class States:
    """Result of :func:`lowest_states`, lowest energy first."""

    energy: np.ndarray  # E, not divided by N^2
    trX2: np.ndarray  # <sum_a Tr X_a^2> / N in the normalisation of GaugedQM
    casimir: np.ndarray  # expectation value of the squared gauge generators; zero for singlets
    cutoff: int
    size: int

    def thermal_energy(self, T):
        """Canonical average of E over the computed states: only right while higher states do not matter."""
        if not T > 0:
            raise ValueError("the temperature T must be positive")
        w = np.exp(-(self.energy - self.energy[0]) / T)
        return float((w * self.energy).sum() / w.sum())


def _lowest(A, k, rng):
    """The k lowest eigenvalues with their multiplicities. One Lanczos run can miss copies of a degenerate eigenvalue, so the
    vectors found are shifted up and the search is repeated until nothing new appears below the k-th value."""
    from scipy.sparse.linalg import LinearOperator, eigsh

    dim = A.shape[0]
    if dim <= 400:
        e, v = np.linalg.eigh(A.toarray())
        return e[:k], v[:, :k]
    run = lambda op, k: eigsh(op, k=k, which="SA", v0=rng.normal(size=dim), tol=1e-10, ncv=max(40, 4 * k))
    e, v = run(A, k)
    order = np.argsort(e)
    e, v = e[order], v[:, order]
    while True:
        shift = 2 * (e[-1] - e[0]) + abs(e).max() + 1
        up = LinearOperator(A.shape, matvec=lambda x: A @ x + shift * (v @ (v.conj().T @ x)), dtype=A.dtype)
        new, w = run(up, min(k, 3))
        below = new < e[k - 1] - 1e-8 * (1 + abs(e[k - 1]))
        if not below.any():
            return e[:k], v[:, :k]
        v = np.linalg.qr(np.concatenate([v, w[:, below]], 1))[0]
        e, u = np.linalg.eigh(v.conj().T @ (A @ v))
        v = v @ u


def lowest_states(N, D, mass2=0.0, myers=0.0, *, cutoff=10, levels=4, fermions=False, omega=None, seed=0) -> States:
    """Lowest gauge-invariant states of H = Tr( 1/2 P^2 + 1/2 mass2_a X^2 - 1/4N [X,X]^2 + ... ), the model :class:`GaugedQM`.

    Meant for N = 2 with D = 2 or 3 and N = 3 with D = 2. ``cutoff`` limits the number of oscillator quanta; compare two values.
    ``omega`` is the frequency of the basis (default: a rough guess of the best one).

    ``fermions=True`` (D = 2, mass2 = mu^2 > 0) is the supersymmetric model with two supercharges called minimal BMN (Eq. 6.3 of
    hep-th/0601063 as written in arXiv:2108.02942): a complex fermion of energy 3 mu / 2 with a Yukawa coupling. Its zero-point
    energy is subtracted, so that the lowest energy is zero.
    """
    from scipy.sparse import csr_matrix, diags

    m2 = np.broadcast_to(np.asarray(mass2, dtype=float), (D,)).copy()
    if N < 2 or D < 1 or cutoff < 1 or levels < 1:
        raise ValueError("needs N >= 2, D >= 1, cutoff >= 1 and levels >= 1")
    if not np.isfinite(m2).all():
        raise ValueError("mass2 must be finite")
    if (m2 < 0).any() and D > 1:
        raise ValueError("mass2 < 0 makes the energy unbounded below along commuting matrices")
    if omega is not None and not omega > 0:
        raise ValueError("omega must be positive")
    if myers and D < 3:
        raise ValueError("the Myers term needs D >= 3")
    if fermions and (D != 2 or np.ptp(m2) or not m2[0] > 0):
        raise ValueError("fermions are implemented for D = 2 with equal masses, mass2 > 0")
    if D == 1 and not m2[0] > 0:
        raise ValueError("one matrix without a potential is not confined")
    _, f = structure_constants(N)
    n = N**2 - 1
    if omega is None:  # mean-field frequency: w^2 = m^2 + (D-1) c / w for the quartic term
        w = 1.0
        for _ in range(50):
            w = math.sqrt(max(m2.mean(), 0) + (D - 1) / w)
        omega = w
    space = _Fock(D * n, n if fermions else 0, cutoff + 2)
    dim = space.dim(cutoff)
    if levels >= dim - 1:
        raise ValueError("the basis is too small for this many levels; raise the cutoff")
    mode = lambda a, c: a * n + c
    x1 = [space.x(k, cutoff, omega) for k in range(D * n)]
    x2 = [space.x(k, cutoff + 1, omega) for k in range(D * n)]
    # p^2/2 = omega (n + 1/2) - omega^2 x^2 / 2
    quanta = np.repeat(space.states[: space.count[cutoff]].sum(1), 1 << space.F)
    X2 = [sum(x1[mode(a, c)].T @ x1[mode(a, c)] for c in range(n)) for a in range(D)]
    H = diags(omega * (quanta + D * n / 2)) + sum((m2[a] - omega**2) / 2 * X2[a] for a in range(D))
    for a, b in itertools.combinations(range(D), 2):
        for c in range(n):  # -1/2 Tr [Xa, Xb]^2 = 1/2 sum_c (f_cde Xa_d Xb_e)^2
            B = 0
            for d, e in zip(*np.nonzero(f[c])):
                B = B + f[c, d, e] * (x2[mode(a, d)] @ x1[mode(b, e)])
            H = H + (B.T @ B) / (2 * N)
    if myers:
        for c, d, e in zip(*np.nonzero(f)):  # x1[k].T brings states with one quantum more than the cutoff back inside
            up = x2[mode(1, d)] @ x1[mode(2, e)]
            H = H - 2 * myers / math.sqrt(N) * f[c, d, e] * (x1[mode(0, c)].T @ up[: x1[0].shape[0]])
    low = [space.lower(k, cutoff) for k in range(D * n)]
    xi = [space.fermion(k, cutoff) for k in range(n)] if fermions else []
    if fermions:
        mu = math.sqrt(m2[0])
        H = H - n * mu * diags(np.ones(dim)) + 1.5 * mu * sum(q.T @ q for q in xi)
        Y = 0
        for c, d, e in zip(*np.nonzero(f)):  # (g/2) Tr xi [-X1 - i X2, xi], plus its conjugate
            z = -(x1[mode(0, d)][:dim] + 1j * x1[mode(1, d)][:dim])
            Y = Y + 0.5 / math.sqrt(N) * 1j * f[c, d, e] * (xi[c] @ xi[e] @ z)
        H = H + Y + Y.conj().T
    G2 = 0
    for c in range(n):
        G = 0
        for d, e in zip(*np.nonzero(f[c])):
            G = G - 1j * f[c, d, e] * sum(low[mode(a, d)].T @ low[mode(a, e)] for a in range(D))
            if fermions:
                G = G - 1j * f[c, d, e] * (xi[d].T @ xi[e])
        G2 = G2 + G.conj().T @ G
    if not fermions:
        G2 = csr_matrix(G2.real)
    H, G2 = csr_matrix(H), csr_matrix(G2)
    # non-singlets are pushed up by at least 4 * push; for singlets the extra term is exactly zero
    push = 3 * omega * max(1.0, levels / 4)
    e, v = _lowest(csr_matrix(H + push * G2), levels, np.random.default_rng(seed))
    mean = lambda A: np.einsum("ik,ik->k", v.conj(), A @ v).real
    casimir = mean(G2)
    keep = casimir < 1e-6
    if not keep.all():
        raise ValueError(f"only {keep.sum()} of the {levels} levels are gauge invariant; raise the cutoff or ask for fewer levels")
    return States(mean(H)[keep], mean(sum(X2))[keep] / N**2, casimir[keep], cutoff, dim)

