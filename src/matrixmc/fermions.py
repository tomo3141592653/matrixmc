"""Adjoint fermions of dimensionally reduced super Yang-Mills theory on a time lattice.

In the continuum the operator is  M = D_t + gamma_a [X_a, .]  acting on 2(D-1) real spinor components, for
D = 2, 3, 5, 9 matrices. On the lattice D_t becomes a forward difference on one half of the spinor and a
backward difference on the other half:

    M = (D_+ + D_-)/2 + A (D_+ - D_-)/2 + a gamma_a [X_a, .],      A = i gamma_{D-1} gamma_D,

which removes the doublers and keeps M antisymmetric as a bilinear form. The matrices X_{D-1} and X_D are treated
differently from the others at finite lattice spacing. A mass m adds  -a m i gamma_1 gamma_2 gamma_3  (D = 9; the BMN
model has m = 3 mu / 4). The Pfaffian has absolute value |det M|^(1/2).
"""
from __future__ import annotations

import functools

import numpy as np

from ._linalg import dag, herm, is_torch, local, roll, total, traceless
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

    def __init__(self, D, sites, a, kinetic="simple", antiperiodic=True, mass=0.0):
        self.D, self.sites, self.a, self.mass = D, sites, a, mass
        self.n = 2 * (D - 1)  # spinor components
        self.gamma = gamma_matrices(D)
        if mass and D != 9:
            raise ValueError("the fermion mass needs D = 9")
        self.G3 = -1j * self.gamma[0] @ self.gamma[1] @ self.gamma[2] if D == 9 else None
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
        key = (name, ref.device, ref.dtype)
        if key not in self._cache:
            import torch

            self._cache[key] = torch.as_tensor(value, device=ref.device, dtype=ref.dtype if np.iscomplexobj(value) else ref.real.dtype)
        return self._cache[key]

    def fwd(self, f, b):
        s = local(self._const("sign", f), 0)[:, None, None, None]
        return s * (b["V"] @ roll(f, -1, -4) @ b["Vd"])

    def bwd(self, f, b):
        s = local(self._const("sign", f), 0)[:, None, None, None]
        return roll(s * (b["Vd"] @ f @ b["V"]), 1, -4)

    def _yukawa(self, f, b):
        # a (gamma_a [X_a, f] + mass term), a Hermitian operator; prepare puts the mass into G
        *lead, n, N, _ = f.shape
        left = (b["G"] @ f.reshape(*lead, n * N, N)).reshape(f.shape)
        # f X with spinor contraction: transpose colour so that the same product can be used
        ft = f.swapaxes(-1, -2)
        right = (b["GT"] @ ft.reshape(*lead, n * N, N)).reshape(f.shape).swapaxes(-1, -2)
        return self.a * (left - right)

    def prepare(self, X, U):
        """What ``apply`` needs to know about X (..., sites, D, N, N) and U (..., sites, N, N)."""
        g = self._const("gamma", X)
        n, N = self.n, X.shape[-1]

        def block(Y):  # sum_a gamma_a (x) Y_a as one matrix of size nN
            flat = g.reshape(self.D, n * n).swapaxes(0, 1) @ Y.reshape(*Y.shape[:-2], N * N)
            return flat.reshape(*Y.shape[:-3], n, n, N, N).swapaxes(-3, -2).reshape(*Y.shape[:-3], n * N, n * N)

        V, G = U[..., None, :, :], block(X)
        if self.mass:
            i = np.arange(N)
            G = G.reshape(*X.shape[:-3], n, N, n, N)
            G[..., :, i, :, i] += self.mass * self._const("G3", X)
            G = G.reshape(*X.shape[:-3], n * N, n * N)
        return {"G": G, "GT": block(X.swapaxes(-1, -2)), "V": V, "Vd": dag(V)}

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
        return self._hop(f, b, False) + self._yukawa(f, b)

    def apply_dagger(self, f, b):
        return self._hop(f, b, True) + self._yukawa(f, b)

    def force(self, left, right, b):
        """F_X, F_U with d Re<left, M right> = sum Tr(F_X dX) + sum Tr(F_U p) for U -> exp(i p) U.

        Axes in front of the site axis are kept; sum over them where needed.
        """
        g = self._const("gamma", right)
        *lead, n, N, _ = right.shape
        # Re Tr( l^+ a gamma [dX, r] ) = Re Tr dX a gamma_xy ( r_y l_x^+ - l_x^+ r_y )
        gg = g.reshape(self.D, n * n)

        def contract(P):  # sum_xy gamma_xy P[y i, x j]
            P = P.reshape(*lead, n, N, n, N).swapaxes(-3, -2).swapaxes(-4, -3)
            return (gg @ P.reshape(*lead, n * n, N * N)).reshape(*lead, self.D, N, N)

        l, r = left.reshape(*lead, n * N, N), right.reshape(*lead, n * N, N)
        lt, rt = left.swapaxes(-1, -2).reshape(*lead, n * N, N), right.swapaxes(-1, -2).reshape(*lead, n * N, N)
        FX = herm(self.a * (contract(r @ dag(l)) - contract(rt @ dag(lt)).swapaxes(-1, -2)))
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
        n, N = self.n, X.shape[-1]
        size = self.sites * n * N * N
        e = np.eye(size, dtype=complex).reshape(1, size, self.sites, n, N, N)
        e = np.broadcast_to(e, (len(X), *e.shape[1:]))
        b = self.prepare(X[:, None], U[:, None])
        return self.apply(e, b).reshape(len(X), size, size).swapaxes(1, 2)

    def log_det(self, X, U):
        """log |det M|, the phase of det M, and the forces of log |det M| (dense; for small systems)."""
        M = self.dense(X, U)
        phase, logdet = np.linalg.slogdet(M)
        n, N = self.n, X.shape[-1]
        size = M.shape[-1]
        # Re Tr(M^-1 dM) = sum_j Re < (M^-1)^+ e_j, dM e_j >
        bad = ~np.isfinite(logdet)
        M, logdet = np.where(bad[:, None, None], np.eye(size), M), np.where(bad, np.nan, logdet)
        left = dag(np.linalg.inv(M)).swapaxes(1, 2).reshape(len(X), size, self.sites, n, N, N)
        right = np.broadcast_to(np.eye(size, dtype=complex).reshape(1, size, self.sites, n, N, N), left.shape)
        FX, FU = self.force(left, right, self.prepare(X[:, None], U[:, None]))
        return logdet, phase, FX.sum(1), FU.sum(1)

    def mass_term(self, X, U):
        """The derivative of -1/2 log |det M| with respect to log(mass) (dense)."""
        M = self.dense(X, U)
        n, N, size = self.n, X.shape[-1], M.shape[-1]
        e = np.eye(size, dtype=complex).reshape(size, self.sites, n, N, N)
        dM = self.mass_vertex(e).reshape(size, size).T
        return -np.trace(np.linalg.solve(M, np.broadcast_to(dM, M.shape)), axis1=1, axis2=2).real / 2

    def mass_vertex(self, f):
        """The derivative of M f with respect to log(mass), without the trace of f, which decouples."""
        f = traceless(f)
        *lead, n, N, _ = f.shape
        return self.a * self.mass * (self._const("G3", f) @ f.reshape(*lead, n, N * N)).reshape(f.shape)


class PointFermion(AdjointFermion):
    """Fermions of super Yang-Mills theory reduced to a point, with D = 3, 4, 6 or 10 matrices X.

    M = gamma_a [X_a, .] + i [X_D, .] - i m gamma_1 gamma_2 gamma_3,  a = 1, ..., D - 1, on 2(D - 2) spinor components.
    X has shape ``(..., 1, D, N, N)``; the site axis and U are there only to share code with :class:`AdjointFermion`.
    """

    def __init__(self, D, mass=0.0):
        if D not in (3, 4, 6, 10):
            raise ValueError("supersymmetric models exist for D = 3, 4, 6 and 10 matrices")
        super().__init__(D - 1, 1, 1.0, mass=mass)
        self.D = D
        self.gamma = np.concatenate([self.gamma, 1j * np.eye(self.n)[None]])
        self.adjoint = np.array([1.0] * (D - 1) + [-1.0])  # gamma_a^+ = +- gamma_a

    def prepare(self, X, U):
        s = self._const("adjoint", X)[:, None, None]
        b, c = super().prepare(X, U), super().prepare(s * X, U)
        return {"G": b["G"], "GT": b["GT"], "Gd": c["G"], "GTd": c["GT"]}

    def apply(self, f, b):
        return self._yukawa(f, b)

    def apply_dagger(self, f, b):
        return self._yukawa(f, {"G": b["Gd"], "GT": b["GTd"]})

    def _dF(self, left, right, b):
        return 0 * right[..., 0, :, :]

    def fwd(self, f, b):
        return f

    bwd = fwd

    def dense(self, X, U):
        """M on traceless matrices, and one on the traces, where M would vanish."""
        size = self.n * X.shape[-1] ** 2
        e = np.eye(size, dtype=complex).reshape(1, size, 1, self.n, *X.shape[-2:])
        e = np.broadcast_to(e, (len(X), *e.shape[1:]))
        t = traceless(e)
        return (self.apply(t, self.prepare(X[:, None], U[:, None])) + e - t).reshape(len(X), size, size).swapaxes(1, 2)

    def log_det(self, X, U):
        M = self.dense(X, U)
        phase, logdet = np.linalg.slogdet(M)
        C, n, N = len(X), self.n, X.shape[-1]
        bad = ~np.isfinite(logdet)  # an overflowed trajectory: rejected because its action is not a number
        M, logdet = np.where(bad[:, None, None], np.eye(M.shape[-1]), M), np.where(bad, np.nan, logdet)
        W = np.linalg.inv(M).reshape(C, n, N * N, n, N * N).transpose(0, 2, 4, 1, 3).reshape(C, N**4, n * n)
        B = (W @ self.gamma.swapaxes(1, 2).reshape(self.D, n * n).T).reshape(C, N, N, N, N, self.D)
        F = np.einsum("cklila->caki", B) - np.einsum("cklkja->cajl", B)
        return logdet, phase, herm(F)[:, None], 0 * U


class WilsonFermion(AdjointFermion):
    """Wilson fermions in the adjoint representation on one lattice site with links U_1, ..., U_D (D = 2, 3, 4):

        M f = f - kappa sum_a [ (1 - gamma_a) U_a f U_a^+ + (1 + gamma_a) U_a^+ f U_a ]

    for traceless f. ``flavors`` Dirac flavors (1/2 for one Majorana flavor) have the weight |det M|^flavors. It is split
    evenly over ``sites`` pseudofermion fields, none with a power of M^+ M above 1/2.
    """

    def __init__(self, D, kappa, flavors=1):
        if D not in (2, 3, 4):
            raise ValueError("Wilson fermions are implemented for D = 2, 3 and 4")
        if not (flavors > 0 and 2 * flavors == int(2 * flavors)):
            raise ValueError("flavors must be a positive multiple of 1/2")
        self.D, self.kappa, self.flavors, self.mass = D, float(kappa), flavors, 0.0
        s = _PAULI[:3]
        if D == 4:
            g = [np.kron(s[1], a) for a in s] + [np.kron(s[0], np.eye(2))]
        else:
            g = s[:D]
        self.gamma = np.array(g, dtype=complex)
        self.n = self.gamma.shape[-1]
        self.sites = int(np.ceil(flavors))
        self.power = flavors / 2 / self.sites
        self._cache = {}

    def prepare(self, U, _=None):
        """``U`` has shape (..., D, N, N)."""
        V = U[..., None, :, :, :]
        return {"V": V, "Vd": dag(V)}

    def _spin(self, a, f):
        n, N = self.n, f.shape[-1]
        return (self._const("gamma", f)[a] @ f.reshape(*f.shape[:-2], N * N)).reshape(f.shape)

    def _apply(self, f, b, sign):
        out = f
        for a in range(self.D):
            V, Vd = b["V"][..., a, None, :, :], b["Vd"][..., a, None, :, :]
            F, B = V @ f @ Vd, Vd @ f @ V
            out = out - self.kappa * (F + B - sign * self._spin(a, F - B))
        return out

    def apply(self, f, b):
        return self._apply(f, b, 1)

    def apply_dagger(self, f, b):
        return self._apply(f, b, -1)

    def force(self, left, right, b):
        """F_U with d Re<left, M right> = sum Tr(F_U p) for U -> exp(i p) U, and zero for the absent second field."""
        out = []
        ld = dag(left)
        for a in range(self.D):
            V, Vd = b["V"][..., a, None, :, :], b["Vd"][..., a, None, :, :]
            # the spin matrices (1 -+ gamma) are Hermitian and act on the left field
            G = self._spin(a, left)
            Y, L = V @ right @ Vd, dag(left - G)
            K = V @ dag(left + G) @ Vd
            f = Y @ L - L @ Y - (right @ K - K @ right)
            out.append(herm(-1j * self.kappa * f).sum((-4, -3)))
        F = [f[..., None, :, :] for f in out]
        if is_torch(right):
            import torch

            F = torch.cat(F, -3)
        else:
            F = np.concatenate(F, -3)
        return F, 0 * F

    def dense(self, U, _=None):
        """M on traceless matrices, and one on the traces, for one flavor."""
        n, N = self.n, U.shape[-1]
        size = n * N * N
        e = np.broadcast_to(np.eye(size, dtype=complex).reshape(1, size, 1, n, N, N), (len(U), size, 1, n, N, N))
        t = traceless(e)
        return (self.apply(t, self.prepare(U[:, None])) + e - t).reshape(len(U), size, size).swapaxes(1, 2)

    def log_det(self, U, _=None):
        """log |det M|, the phase of det M and the force of log |det M| for one flavor (dense; for small N)."""
        M = self.dense(U)
        phase, logdet = np.linalg.slogdet(M)
        n, N, size = self.n, U.shape[-1], M.shape[-1]
        bad = ~np.isfinite(logdet)
        M, logdet = np.where(bad[:, None, None], np.eye(size), M), np.where(bad, np.nan, logdet)
        left = dag(np.linalg.inv(M)).swapaxes(1, 2).reshape(len(U), size, 1, n, N, N)
        e = np.eye(size, dtype=complex).reshape(1, size, 1, n, N, N)
        F, _ = self.force(left, np.broadcast_to(traceless(e), left.shape), self.prepare(U[:, None]))
        return logdet, phase, F.sum(1), None


class PseudoFermion:
    """|det M|^(1/2) = det(M^+ M)^(1/4) as a Gaussian integral over bosonic fields phi, for the rational HMC.

    The weight is exp(-phi^+ K^(-p) phi) with K = M^+ M and p = 1/4, or p = ``op.power`` if the operator has it. The powers of K are rational functions on
    [bound / condition, bound], where ``bound`` follows the largest eigenvalue. ``check`` holds the largest relative
    deviation of phi^+ K^(-1/4) phi from its value in the heat bath: it grows when an eigenvalue leaves the interval.

    Forces need not be accurate, only a fixed function of the fields, so that trajectories stay reversible: they use
    a coarser rational function and, with ``single=True``, single precision. The action is always in double precision.
    ``native=True`` solves the equations in C; ``sample`` sets it for ``backend="c"``.
    """

    def __init__(self, op, condition=1e5, tol=1e-7, cg_tol=1e-9, force_tol=1e-5, single=False):
        self.op, self.condition, self.tol = op, condition, tol
        self.p = getattr(op, "power", 0.25)
        self.cg_tol, self.force_tol, self.single = cg_tol, force_tol, single
        self.phi, self.bound, self.start, self.check = None, None, None, 0.0
        self.native = False
        self.iterations = {"heat bath": 0, "force": 0, "action": 0}

    def _K(self, b):
        return lambda v: self.op.apply_dagger(self.op.apply(v, b), b)

    def _largest(self, K, v):
        for _ in range(12):
            v = K(v / float(_norm2(v).max()) ** 0.5)
        return float((_inner(v, K(v)) / _norm2(v)).max())

    def _power(self, X, U, p, v, tol, cg_tol, name):
        c0, c, b, _ = rational_power(p, self.condition, tol)
        # Along a trajectory a step that is too large can lead anywhere; without a solution the trajectory is rejected.
        # The action gets as many iterations as the heat bath, because it is needed for the same fields.
        strict = name == "heat bath"
        max_iter = 5000 if name == "force" else 20000
        if self.native:
            from . import native

            x, status = native.solve(self.op, X, U, v, b * self.bound, cg_tol, max_iter, self.single and name == "force")
            if strict and (status == -1).any():
                raise RuntimeError(f"conjugate gradient did not converge in {max_iter} iterations")
            n = max(int(status.max()), 0)
        else:
            x, n = multishift_cg(self._K(self.op.prepare(X, U)), v, b * self.bound, cg_tol, max_iter=max_iter, strict=strict)
        self.iterations[name] += n
        return c0 * self.bound**p * v, c * self.bound ** (p + 1), x

    def refresh(self, X, U, backend):
        op, N = self.op, X.shape[-1]
        shape = (X.shape[0], op.sites, op.n, N, N)
        K = self._K(op.prepare(X, U))
        eta = traceless(local((backend.normal(shape) + 1j * backend.normal(shape)) / 2**0.5, 1))
        # power iteration underestimates; the margin also covers the change along a trajectory
        self.bound = 2.0 ** np.ceil(np.log2(1.5 * self._largest(K, eta)))
        v, c, x = self._power(X, U, self.p / 2, eta, self.tol, self.cg_tol, "heat bath")
        self.phi = v + _combine(c, x)
        self.start = _norm2(eta)
        S = self.action(X, U)
        if not bool((S == S).all()):
            raise RuntimeError("the fermion solver did not converge at the start of a trajectory; start from other fields")
        self.check = max(self.check, float((abs(S - self.start) / self.start).max()))

    def action(self, X, U):
        v, c, x = self._power(X, U, -self.p, self.phi, self.tol, self.cg_tol, "action")
        return _inner(self.phi, v + _combine(c, x))

    def force(self, X, U):
        if self.native:
            from . import native

            _, c, x = self._power(X, U, -self.p, self.phi, self.force_tol, self.force_tol, "force")
            if not isinstance(self.op, WilsonFermion):
                return native.fermion_force(self.op, X, U, -2 * c, x, self.single)
            b = {k: a[:, None] for k, a in self.op.prepare(X, U).items()}
            FX, FU = self.op.force(_weights(-2 * c, x) * self.op.apply(x, b), x, b)
            return FX.sum(1), FU.sum(1)
        kind = X.dtype
        low = np.complex64 if not is_torch(X) else X.to(_torch().complex64).dtype
        to = (lambda v, t: v.astype(t)) if not is_torch(X) else (lambda v, t: v.to(t))
        phi = self.phi
        if self.single:
            X, U, phi = to(X, low), to(U, low), to(phi, low)
        b = self.op.prepare(X, U)
        _, c, x = self._power(X, U, -self.p, phi, self.force_tol, self.force_tol, "force")
        # dS = -sum_k c_k 2 Re < M x_k, dM x_k >
        b = {k: a[:, None] for k, a in b.items()}
        FX, FU = self.op.force(_weights(-2 * c, x) * self.op.apply(x, b), x, b)
        return to(FX.sum(1), kind), to(FU.sum(1), kind)

    def mass_term(self, X, U):
        """The derivative of the action with respect to log(mass)."""
        b = self.op.prepare(X, U)
        _, c, x = self._power(X, U, -self.p, self.phi, self.tol, self.cg_tol, "action")
        y = self.op.apply(x, {k: a[:, None] for k, a in b.items()})
        return _inner(_weights(-2 * c, x) * y, self.op.mass_vertex(x))


def _torch():
    import torch

    return torch


def _norm2(v):
    return total((v.real**2 + v.imag**2).reshape(v.shape[0], -1).sum(1))


def _inner(a, b):
    return total((a.real * b.real + a.imag * b.imag).reshape(a.shape[0], -1).sum(1))


def _weights(c, x):
    w = c.astype(x.real.dtype) if not is_torch(x) else x.real.new_tensor(c)
    return w[:, None, None, None, None]


def _combine(c, x):
    return (_weights(c, x) * x).sum(1)
