"""Matrix models: which matrices there are, the action, and its force.

Conventions
-----------
* Arrays have shape ``(chains, ..., N, N)``.
* The Boltzmann weight is ``exp(-S)`` and ``S`` is of order N^2.
* The force ``F`` of a Hermitian matrix is defined by ``dS = Tr(F dX)``; for a unitary
  matrix by ``dS = Tr(F p) eps`` under ``U -> exp(i eps p) U``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _linalg
from ._linalg import dag, eye_like, herm, is_torch, norm2, roll, to_numpy, total, trace


@dataclass(frozen=True)
class Hermitian:
    """A set of Hermitian matrices. ``shape`` holds the labels, e.g. ``(D,)`` or ``(sites, D)``. ``N`` is for models with
    matrices of different sizes."""

    shape: tuple = ()
    traceless: bool = False
    scale: float = 1.0  # multiplies the HMC step of this field
    N: int | None = None  # size of these matrices, if it is not the N of the model


@dataclass(frozen=True)
class Unitary:
    """A set of unitary matrices (``special=True`` keeps the determinant fixed)."""

    shape: tuple = ()
    special: bool = False
    scale: float = 1.0


class Model:
    """Base class. Subclasses set ``N`` and ``fields`` and implement ``action_and_force``."""

    N: int
    fields: dict
    target: float = 0.8  # acceptance the step size is tuned to
    start = "cold"  # default start of a run
    fast_steps = 0  # > 0: slow_force is the expensive part of the force, fast_force the rest, integrated in smaller steps
    pseudo = None  # the pseudofermions, if there are any
    separate_action = False  # True: action_and_force returns no action, which is computed once per trajectory

    def action_and_force(self, state):
        raise NotImplementedError

    def action(self, state):
        return self.action_and_force(state)[0]

    def refresh(self, state, backend) -> bool:
        """Draw auxiliary fields before a trajectory. Return True if this changes the action."""
        return False

    def observables(self, state) -> dict:
        """Quantities recorded after every trajectory, each of shape ``(chains,)``."""
        return {}

    def exact(self) -> dict:
        """Exactly known expectation values, by observable name."""
        return {}

    def notes(self) -> list:
        """Warnings about this model that are shown with every result."""
        return []


def _quartic(X, cubic=False):
    """Force of -1/4 sum Tr[Xa,Xb]^2 with two large matrix products, and [X2,X3], [X3,X1], [X1,X2] if asked.

    NumPy arrays are processed in pieces small enough for the cache: large temporaries would be
    returned to the operating system after every call and cost more in page faults than the arithmetic.
    """
    *lead, D, N, _ = X.shape
    if not is_torch(X):
        Y = X.reshape(-1, D, N, N)
        step = max(1, 2**16 // (D * N) ** 2)
        if len(Y) > step:
            parts = [_quartic(Y[i:i + step], cubic) for i in range(0, len(Y), step)]
            F = np.concatenate([p[0] for p in parts]).reshape(X.shape)
            return F, (np.concatenate([p[1] for p in parts]).reshape(*lead, 3, N, N) if cubic else None)
    tall = X.reshape(*lead, D * N, N)
    wide = dag(tall)
    P = (tall @ wide).reshape(*lead, D, N, D, N)
    C = P - P.swapaxes(-4, -2)  # C[a, :, b, :] = [Xa, Xb]
    Q = (wide @ C.reshape(*lead, D * N, D * N)).reshape(*lead, N, D, N).swapaxes(-3, -2)
    B = None
    if cubic:
        B = 0 * X[..., :3, :, :]
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            B[..., a, :, :] = C[..., b, :, c, :]
    return Q + dag(Q), B


def _mass_array(mass2, D):
    return np.broadcast_to(np.asarray(mass2, dtype=float), (D,)).copy()


class _Potential:
    """V = -1/4 [Xa,Xb]^2 + 1/2 m_a^2 Xa^2 + (2i alpha/3) eps_abc Xa Xb Xc, per site, without the factor N."""

    def __init__(self, D, mass2, myers):
        if D < 1:
            raise ValueError("D must be at least 1")
        if myers and D < 3:
            raise ValueError("the Myers (cubic) term needs D >= 3; it acts on the first three matrices")
        self.D, self.mass2, self.myers = D, _mass_array(mass2, D), float(myers)

    def parts(self, X):
        F, B = _quartic(X, cubic=bool(self.myers))
        out = {"S4": (X.conj() * F).real.sum((-1, -2, -3)) / 4, "F": F}  # quartic, so X.F = 4 S
        if self.myers:
            G = 2j * self.myers * B
            out["S3"] = (X[..., :3, :, :].conj() * G).real.sum((-1, -2, -3)) / 3
            F[..., :3, :, :] += G
        if self.mass2.any():
            m = self.mass2 if not is_torch(X) else X.real.new_tensor(self.mass2)
            G = m[:, None, None] * X
            out["S2"] = (X.conj() * G).real.sum((-1, -2, -3)) / 2
            out["F"] = out["F"] + G
        return out


class YangMills(Model):
    """D-matrix Yang-Mills model (the bosonic part of IKKT for D=10).

        S = N Tr( -1/4 [Xa,Xb]^2 + 1/2 mass2_a Xa^2 + (2i myers/3) eps_abc Xa Xb Xc )

    ``mass2`` is one number or one per matrix. ``myers`` acts on the first three matrices;
    with it concentric fuzzy spheres are classical solutions, see :func:`fuzzy_spheres`.

    Without a mass the distribution of Tr X^2 has a power-law tail, P(R) ~ R^(-tail-1) for R^2 = Tr X^2, from
    configurations with some eigenvalues far away. The integral exists only for tail > 0, <Tr X^2> for
    tail > 2, and its error bar for tail > 4. ``model.tail`` holds the number.
    """

    def __init__(self, N, D, mass2=0.0, myers=0.0):
        if N < 2:
            raise ValueError("N must be at least 2")
        self.N, self.D = N, D
        self.V = _Potential(D, mass2, myers)
        if (self.V.mass2 < 0).any():
            raise ValueError("mass2 < 0 makes the integral diverge along commuting matrices")
        # k eigenvalues far from the rest: k positions in the massless directions, and a factor
        # r^(-2(D-2)) for each pair of eigenvalues that is separated
        flat = int((self.V.mass2 == 0).sum())
        self.tail = min(((D - 2) * (N**2 - k - (N - k) ** 2) - flat * k for k in range(1, N)), default=np.inf)
        if not flat:
            self.tail = np.inf
        if self.tail < 10:
            self.target = 0.97
        if self.tail <= 0:
            raise ValueError(f"the integral diverges for D={D}, N={N} with {flat} massless matrices; without masses it needs "
                             "D=3 with N>=4, D=4 with N>=3, or D>=5 with N>=2 (hep-th/0103159). Add mass2 > 0.")
        self.fields = {"X": Hermitian((D,), traceless=True, scale=N**-0.5)}

    def action_and_force(self, state):
        p = self.V.parts(state["X"])
        return self.N * (p["S4"] + p.get("S3", 0) + p.get("S2", 0)), {"X": self.N * p["F"]}

    def observables(self, state):
        X, N = state["X"], self.N
        p = self.V.parts(X)
        S4, S3, S2 = p["S4"], p.get("S3", 0), p.get("S2", 0)
        out = {"action": (S4 + S3 + S2) / N, "trF2": 4 * S4 / N,
               "virial": (4 * S4 + 3 * S3 + 2 * S2) / N / (self.D * (1 - 1 / N**2))}
        if self.tail > 2:
            out["trX2"] = norm2(X).sum(-1) / N
        return out

    def notes(self):
        if self.tail <= 2:
            return ["<Tr X^2> is infinite for this N and D, so trX2 is not recorded"]
        if self.tail <= 4:
            return ["Tr X^2 has infinite variance for this N and D: the error bar of trX2 means nothing"]
        if self.tail <= 8:
            return ["Tr X^2 has a heavy tail for this N and D: trX2 converges slowly and tends to come out too low"]
        return []

    def exact(self):
        out = {"virial": 1.0}
        if not self.V.myers and not self.V.mass2.any():
            out["action"] = self.D * (1 - 1 / self.N**2) / 4
            if self.N == 2 and self.D >= 7:
                from .exact import yang_mills_su2

                out["trX2"] = yang_mills_su2(self.D)
        return out


# |stencil|^2 = g0 + 2 g1 cos(p) + 2 g2 cos(2p), so any two-step difference needs only these numbers.
KINETIC = {
    "simple": (2.0, -1.0, 0.0),  # x(t+a) - x(t)
    "forward2": (6.5, -4.0, 0.75),  # 2x(t) - x(t+a)/2 - 3x(t-a)/2
}


class GaugedQM(Model):
    """Gauged matrix quantum mechanics at temperature T: the bosonic BFSS and BMN models.

        S = N int_0^{1/T} dt Tr( 1/2 (D_t Xa)^2 - 1/4 [Xa,Xb]^2 + 1/2 mass2_a Xa^2
                                 + (2i myers/3) eps_abc Xa Xb Xc )

    in units where the 't Hooft coupling is one. The gauge field lives on the links of a
    periodic time lattice. ``kinetic="simple"`` has O(a^2) errors. ``"forward2"`` is the difference
    2x(t) - x(t+a)/2 - 3x(t-a)/2 used in some codes; in this bosonic model it gives <Tr X^2> an O(a)
    error, so use it for comparisons.
    ``commutator=False`` drops the quartic term: gauged harmonic oscillators, solvable exactly.

    ``potential`` adds N^2 sum c prod Tr(w)/N to the Lagrangian, in the notation of :class:`WordModel` with
    A, B, C, ... for the first, second, third matrix. With ``D=1`` or ``commutator=False`` it can be the whole
    potential. ``gauged=False`` removes the gauge field, so that all representations of SU(N) contribute.
    ``traceless=False`` keeps the trace of each matrix (the default when ``potential`` is given); then every matrix
    needs a mass or an even power of its own in the potential.
    """

    def __init__(self, N, D=9, T=1.0, sites=16, mass2=0.0, myers=0.0, kinetic="simple", commutator=True,
                 potential=None, fixed=None, gauged=True, traceless=None):
        if sites < 3:
            raise ValueError("sites must be at least 3")
        if kinetic not in KINETIC:
            raise ValueError(f"kinetic must be one of {sorted(KINETIC)}, not {kinetic!r}")
        if not T > 0:
            raise ValueError("the temperature T must be positive")
        if not potential and np.any(np.asarray(mass2) < 0):
            raise ValueError("mass2 < 0 needs a potential that keeps the matrices finite")
        if not commutator and myers:
            raise ValueError("the Myers term needs the commutator term")
        if not potential and (not commutator or D == 1) and not np.all(np.asarray(mass2) > 0):
            raise ValueError("without a quartic term the integral diverges unless mass2 > 0")
        self.N, self.D, self.T, self.sites = N, D, float(T), sites
        self.a = 1 / (self.T * sites)
        self.kinetic, self.commutator = kinetic, commutator
        self.V = _Potential(D, mass2, myers)
        self.words = _Words(N, potential, fixed) if potential else None
        if self.words and not set(self.words.letters) <= set(self._letters):
            raise ValueError(f"potential may use the letters {self._letters} for the {D} matrices")
        self.gauged = gauged
        self.traceless = not potential if traceless is None else traceless
        if N < 2 and self.traceless:
            raise ValueError("a traceless matrix needs N of at least 2")
        if not self.traceless:
            # the commutator does not see the traces, so each needs a mass or an even power of its own
            alone = {ws[0][0] for c, ws in (self.words.terms if self.words else [])
                     if c > 0 and len(set("".join(ws))) == 1 and len("".join(ws)) % 2 == 0}
            loose = [k for k, m in zip(self._letters, self.V.mass2) if not m > 0 and k not in alone]
            if loose:
                raise ValueError(f"nothing confines the trace of {', '.join(loose)}; pass traceless=True or add a mass")
        self.fields = {"X": Hermitian((sites, D), traceless=self.traceless, scale=(N * self.a) ** -0.5)}
        if gauged:
            self.fields["U"] = Unitary((sites,), special=True, scale=(self.a / N) ** 0.5)

    @property
    def _letters(self):
        return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: self.D]

    def _parts(self, X):
        """Local terms per site: S2, S3, S4, words (value times degree) and the total local force F."""
        if self.commutator:
            p = self.V.parts(X)
        else:
            m = self.V.mass2 if not is_torch(X) else X.real.new_tensor(self.V.mass2)
            G = m[:, None, None] * X
            p = {"S4": 0.0, "F": G, "S2": (X.conj() * G).real.sum((-1, -2, -3)) / 2}
        p.setdefault("S3", 0.0)
        p.setdefault("S2", 0.0)
        p["W"] = p["WE"] = 0.0
        if self.words:
            w = self.words
            cache = w.bind({k: X[..., self._letters.index(k), :, :] for k in w.letters})
            v = w.values(cache)
            p["W"] = self.N * sum(v)
            p["WE"] = self.N * sum((1 + d / 2) * x for d, x in zip(w.degree, v))
            for k, f in w.force(cache).items():
                p["F"][..., self._letters.index(k), :, :] += f / self.N
        return p

    def action_and_force(self, state):
        X = state["X"]
        N, a = self.N, self.a
        g0, g1, g2 = KINETIC[self.kinetic]
        if self.gauged:
            U = state["U"][..., None, :, :]
            Um = roll(U, 1, 1)

        def fwd(Y):  # U(t) Y(t+a) U(t)^+
            Y = roll(Y, -1, 1)
            return U @ Y @ dag(U) if self.gauged else Y

        def bwd(Y):  # U(t-a)^+ Y(t-a) U(t-a)
            Y = roll(Y, 1, 1)
            return dag(Um) @ Y @ Um if self.gauged else Y

        R, L = fwd(X), bwd(X)
        K = g0 * X + g1 * (R + L)
        if g2:
            RR = fwd(R)
            K = K + g2 * (RR + bwd(L))
        p = self._parts(X)
        S = N / (2 * a) * (X.conj() * K).real.sum((-1, -2, -3, -4))
        S = total(S + N * a * (p["S4"] + p["S3"] + p["S2"] + p["W"]).sum(-1))
        F = {"X": N / a * K + N * a * p["F"]}
        if self.gauged:
            J = 2 * g1 * (R @ X)  # J - J^+ is the sum of [transported, other end]
            if g2:
                J = J + 2 * g2 * (RR @ X + R @ L)
            J = J.sum(-3)
            F["U"] = 1j * N / (2 * a) * (J - dag(J))
        return S, F

    def observables(self, state):
        X, N = state["X"], self.N
        p = self._parts(X)
        S4 = p["S4"]
        F = self.action_and_force(state)[1]["X"]
        dof = self.D * self.sites * (N**2 - self.traceless)
        # E = <V + X.V'/2> by the virial theorem
        mean = lambda v: total(v.sum(-1)) / self.sites
        E = mean((3 * S4 + 2.5 * p["S3"] + 2 * p["S2"] + p["WE"]) / N)
        out = {
            "energy": E,
            "trX2": mean(norm2(X).sum(-1)) / N,
            "virial": total((X.conj() * F).real.sum((-1, -2, -3, -4))) / dof,
        }
        if self.gauged:
            out["polyakov"] = abs(trace(holonomy(state["U"]))) / N
        if self.commutator and self.D > 1:
            out["trF2"] = 4 * mean(S4) / N
        return out

    def exact(self):
        out = {"virial": 1.0}
        plain = self.gauged and not self.V.myers and (not self.commutator or self.D == 1)
        if plain and self.D == 1 and not self.traceless and self.kinetic == "simple":
            c = np.zeros(1 + max([2] + (self.words.degree if self.words else [])))
            c[2] = self.V.mass2[0] / 2
            single = not self.words or all(len(ws) == 1 for _, ws in self.words.terms) and not self.words.fixed
            if single:
                for (x, ws), d in zip(self.words.terms if self.words else [], self.words.degree if self.words else []):
                    c[d] += x
                from .exact import one_matrix_qm

                out.update(one_matrix_qm(self.N, c, self.T, self.sites))
        elif plain and self.traceless and not self.words and self.N in (2, 3) and np.ptp(self.V.mass2) == 0 \
                and (self.N == 2 or self.V.mass2[0] ** 0.5 > 0.0101 * self.T):
            from .exact import gauged_oscillator

            out.update(gauged_oscillator(self.N, self.D, self.T, self.sites, self.V.mass2[0] ** 0.5, self.kinetic))
        return out


class SuperQM(GaugedQM):
    """Gauged matrix quantum mechanics with fermions: super Yang-Mills theory with D = 2, 3, 5 or 9 matrices.

    S = N int dt Tr( 1/2 (D_t Xa)^2 - 1/4 [Xa,Xb]^2 ) - 1/2 log |det M|, with M from :class:`~matrixmc.fermions.AdjointFermion`.
    D = 9 is the BFSS model. The phase of the Pfaffian is left out. ``fermions="rational"`` uses pseudofermions and a
    rational approximation (RHMC); ``condition`` is the ratio of the largest to the smallest eigenvalue of M^+ M it
    covers. ``single=True`` computes the forces in single precision, much faster on a GPU and still exact (the
    accept step uses double precision).
    ``fermions="exact"`` computes the determinant of the full matrix, of size 2(D-1) sites N^2: slow, for small
    systems and for checks.

    For D = 9, ``mass2``, ``myers`` (see :class:`GaugedQM`) and ``fermion_mass`` give the BMN model; :func:`BMN` sets them.

    The matrices can escape along commuting directions at finite N; watch ``trX2``.
    """

    def __init__(self, N, D=9, T=1.0, sites=8, kinetic="simple", antiperiodic=True, fermions="rational",
                 condition=1e5, single=False, mass2=0.0, myers=0.0, fermion_mass=0.0):
        super().__init__(N, D=D, T=T, sites=sites, kinetic=kinetic, mass2=mass2, myers=myers)
        from .fermions import AdjointFermion, PseudoFermion

        if fermions not in ("rational", "exact"):
            raise ValueError("fermions must be 'rational' or 'exact'")
        self.fermion = AdjointFermion(D, sites, self.a, kinetic, antiperiodic, fermion_mass)
        self.pseudo = PseudoFermion(self.fermion, condition, single=single) if fermions == "rational" else None

    @property
    def separate_action(self):
        return self.pseudo is not None

    @property
    def fast_steps(self):
        return 3 if self.pseudo else 0

    def slow_force(self, state):
        FX, FU = self.pseudo.force(state["X"], state["U"])
        return {"X": FX, "U": FU}

    def fast_force(self, state):
        return GaugedQM.action_and_force(self, state)[1]

    def action(self, state):
        if self.pseudo is None:
            return self.action_and_force(state)[0]
        return GaugedQM.action_and_force(self, state)[0] + self.pseudo.action(state["X"], state["U"])

    def refresh(self, state, backend):
        """New pseudofermions at the start of a trajectory. Returns False if there are none."""
        if self.pseudo is None:
            return False
        self.pseudo.refresh(state["X"], state["U"], backend)
        return True

    def notes(self):
        if self.pseudo and self.pseudo.check > 1e-4:
            return [f"eigenvalues of the fermion operator left the range of the rational approximation (error {self.pseudo.check:.1e}); "
                    "raise condition"]
        return []

    def action_and_force(self, state):
        S, F = super().action_and_force(state)
        if self.pseudo:  # the action is computed separately, see separate_action
            G = self.slow_force(state)
            return None, {"X": F["X"] + G["X"], "U": F["U"] + G["U"]}
        logdet, _, FX, FU = self.fermion.log_det(state["X"], state["U"])
        return S - logdet / 2, {"X": F["X"] - FX / 2, "U": F["U"] - FU / 2}

    def observables(self, state):
        X, U, N = state["X"], state["U"], self.N
        bosonic, p = GaugedQM.action_and_force(self, state)[0], self.V.parts(X)
        # The energy is the derivative of the lattice action with respect to log(a) at fixed X / sqrt(a), times T.
        # The virial theorem for X replaces the Yukawa term.
        local = {k: N * self.a * total(p[k].sum(-1)) for k in ("S2", "S3") if not isinstance(p.get(k, 0.0), float)}
        energy = 1.5 * self.D * self.sites * (N**2 - 1) - 3 * bosonic + 2 * local.get("S2", 0.0) + local.get("S3", 0.0)
        if self.fermion.mass:
            energy = energy + (self.pseudo.mass_term(X, U) if self.pseudo else self.fermion.mass_term(X, U))
        mean = lambda v: total(v.sum(-1)) / self.sites
        out = {
            "energy": self.T * energy / N**2,
            "trX2": mean(norm2(X).sum(-1)) / N,
            "trF2": 4 * mean(p["S4"]) / N,
            "polyakov": abs(trace(holonomy(U))) / N,
        }
        if self.V.myers:
            out["myers"] = mean(p["S3"]) / (N * 2 * self.V.myers)  # (i/3) eps_abc Tr Xa Xb Xc / N
        return out

    def exact(self):
        return {}


def BFSS(N, T=1.0, sites=16, D=9, kinetic="simple", fermions=None, **options):
    """BFSS model. Bosonic (:class:`GaugedQM`) unless ``fermions`` is "rational" or "exact" (:class:`SuperQM`)."""
    if fermions:
        return SuperQM(N, D=D, T=T, sites=sites, kinetic=kinetic, fermions=fermions, **options)
    return GaugedQM(N, D=D, T=T, sites=sites, kinetic=kinetic, **options)


def BMN(N, mu, T=1.0, sites=16, kinetic="simple", fermions=None, **options):
    """BMN (plane-wave) model. Bosonic unless ``fermions`` is "rational" or "exact" (:class:`SuperQM`).

    Masses mu (three matrices), mu/2 (six) and 3 mu/4 (fermions), cubic term i mu eps_abc Tr Xa Xb Xc.
    """
    kw = dict(D=9, T=T, sites=sites, mass2=[mu**2] * 3 + [mu**2 / 4] * 6, myers=1.5 * mu, kinetic=kinetic, **options)
    return SuperQM(N, fermions=fermions, fermion_mass=0.75 * mu, **kw) if fermions else GaugedQM(N, **kw)


def time_correlator(state):
    """Two-point function (1/N) Tr X(t0) W X(t0 + k a) W^+, averaged over t0.

    W is the product of the k links from t0 to t0 + k a. In a gauged model the result is gauge invariant but
    not periodic in k, because the way back around the circle is a different path.

    ``state`` is a dictionary with "X" of shape ``(chains, sites, D, N, N)`` and, for a gauged model, "U".
    Returns an array of shape ``(chains, sites, D)`` for k = 0, 1, ..., sites - 1.
    """
    X, U = state["X"], state.get("U")
    n = X.shape[-1]
    out, Y = [], X
    for _ in range(X.shape[1]):
        out.append((X * Y.swapaxes(-1, -2)).real.sum((-1, -2)).mean(1) / n)
        Y = roll(Y, -1, 1)
        if U is not None:
            Y = U[:, :, None] @ Y @ dag(U)[:, :, None]
    return np.stack([to_numpy(o) for o in out], 1)


def spin_matrices(N):
    """The three generators J_a of the spin (N-1)/2 representation, [J_a, J_b] = i eps_abc J_c."""
    m = (N - 1) / 2 - np.arange(N)
    up = np.diag(np.sqrt((N - 1) / 2 * ((N - 1) / 2 + 1) - m[1:] * (m[1:] + 1)), 1).astype(complex)
    return np.array([(up + up.T) / 2, (up - up.T) / 2j, np.diag(m)])


def fuzzy_spheres(model, sizes, chains=1):
    """Start for :func:`sample`: concentric fuzzy spheres, the block-diagonal classical solution of a model with a Myers term.

    ``sizes`` lists the dimensions of the blocks and must add up to N, e.g. ``[N]`` for one sphere, ``[N-1, 1]``.
    """
    V, N = model.V, model.N
    if getattr(model, "words", None) or not getattr(model, "commutator", True):
        raise ValueError("fuzzy spheres solve only the Yang-Mills potential with masses and a Myers term")
    if sum(sizes) != N or min(sizes) < 1:
        raise ValueError(f"sizes must be positive and add up to N = {N}")
    m2 = V.mass2[:3]
    if not V.myers or np.ptp(m2) or V.myers**2 < 2 * m2[0]:
        raise ValueError("a fuzzy sphere needs myers != 0, equal masses for the first three matrices and myers^2 >= 2 mass2")
    r = (V.myers + np.sign(V.myers) * np.sqrt(V.myers**2 - 2 * m2[0])) / 2
    J, i = np.zeros((V.D, N, N), complex), 0
    for n in sizes:
        J[:3, i:i + n, i:i + n] = r * spin_matrices(n)
        i += n
    X = np.broadcast_to(J, (chains, *model.fields["X"].shape, N, N)).copy()
    out = {"X": X}
    if "U" in model.fields:
        out["U"] = np.broadcast_to(np.eye(N, dtype=complex), (chains, model.sites, N, N)).copy()
    return out


def holonomy(U):
    """Ordered product of the links around the time circle, shape ``(chains, N, N)``."""
    W = U[:, 0]
    for t in range(1, U.shape[1]):
        W = W @ U[:, t]
    if _linalg.COMM is not None:
        parts = _linalg.COMM.gather(W[:, None], 1)
        W = parts[:, 0]
        for k in range(1, parts.shape[1]):
            W = W @ parts[:, k]
    return W


class SuperYangMills(YangMills):
    """Super Yang-Mills matrix model with D = 4, 6 or 10 matrices (D = 10: IKKT, or IIB matrix model), Euclidean.

        S = N Tr( -1/4 [Xa,Xb]^2 + 1/2 mass2_a Xa^2 + (2i myers/3) eps_abc Xa Xb Xc ) - 1/2 log |det M|,

    with M from :class:`~matrixmc.fermions.PointFermion`. D = 3 needs masses. The phase of the Pfaffian is left out; it
    is one for D = 4, and for N = 2. ``fermions``, ``condition`` and ``single`` are as in :class:`SuperQM`.
    Without masses Tr X^2 has a power-law tail that does not become steeper with N: ``tail = 2(D - 3)`` (hep-th/9902113).
    """

    def __init__(self, N, D=10, mass2=0.0, myers=0.0, fermion_mass=0.0, fermions="rational", condition=1e5, single=False):
        from .fermions import PointFermion, PseudoFermion

        if fermions not in ("rational", "exact"):
            raise ValueError("fermions must be 'rational' or 'exact'")
        massive = np.all(np.asarray(mass2) > 0)
        super().__init__(N, D, mass2 if massive else 1.0, myers)
        if not massive:
            if np.any(np.asarray(mass2) != 0):
                raise ValueError("give a mass to all matrices or to none")
            self.V = _Potential(D, 0.0, myers)
            self.tail = 2 * (D - 3)
            self.target = 0.97 if self.tail < 10 else 0.9
            if D == 3 or fermion_mass:
                raise ValueError("the integral diverges without masses for D = 3 or with a fermion mass")
        self.fermion = PointFermion(D, fermion_mass)
        self.pseudo = PseudoFermion(self.fermion, condition, single=single) if fermions == "rational" else None
        if self.pseudo:  # larger steps go wrong now and then where an eigenvalue is small; smaller ones cost nothing overall
            self.target = max(self.target, 0.95)

    start = "hot"  # the fermion operator vanishes at X = 0
    separate_action = property(lambda self: self.pseudo is not None)
    fast_steps = property(lambda self: 3 if self.pseudo else 0)

    def _site(self, X):
        one = 0 * X[:, :1]
        i = np.arange(self.N)
        one[..., i, i] = 1.0
        return X[:, None], one

    def refresh(self, state, backend):
        if self.pseudo is None:
            return False
        self.pseudo.refresh(*self._site(state["X"]), backend)
        return True

    def action(self, state):
        if self.pseudo is None:
            return self.action_and_force(state)[0]
        return YangMills.action_and_force(self, state)[0] + self.pseudo.action(*self._site(state["X"]))

    def slow_force(self, state):
        return {"X": self.pseudo.force(*self._site(state["X"]))[0][:, 0]}

    def fast_force(self, state):
        return YangMills.action_and_force(self, state)[1]

    def action_and_force(self, state):
        S, F = YangMills.action_and_force(self, state)
        if self.pseudo:
            return None, {"X": F["X"] + self.slow_force(state)["X"]}
        logdet, _, FX, _ = self.fermion.log_det(*self._site(state["X"]))
        return S - logdet / 2, {"X": F["X"] - FX[:, 0] / 2}

    def observables(self, state):
        out = super().observables(state)
        X, N = state["X"], self.N
        m = 0.0  # the derivative of the action with respect to log(mass)
        if self.fermion.mass:
            m = (self.pseudo or self.fermion).mass_term(*self._site(X)) / N**2
        # scaling X in the integral with the Pfaffian, a polynomial of degree (D-2)(N^2-1) in X and the mass
        dof = 2 * (self.D - 1) * (1 - 1 / N**2)
        out["virial"] = (out.pop("virial") * self.D * (1 - 1 / N**2) - m) / dof
        out["fermion_mass"] = m
        if not self.fermion.mass:
            del out["fermion_mass"]
        return out

    def notes(self):
        return super().notes() + SuperQM.notes(self)

    def exact(self):
        out = {"virial": 1.0}
        if not self.V.myers and not self.V.mass2.any():
            out["action"] = (self.D - 1) * (1 - 1 / self.N**2) / 2
        return out


class PolarizedIKKT(SuperYangMills):
    """IKKT model with the mass deformation that keeps 16 supersymmetries, in the normalisation of arXiv:2411.18678:

        S = Tr( -1/4 [X,X]^2 + 3 omega^2/64 X_i^2 + omega^2/64 X_p^2 + i omega/3 eps_ijk X_i X_j X_k + fermions ),

    i = 1, 2, 3 and p = 4, ..., 10, for traceless X. Observables other than ``dlogZ`` = d log Z / d omega are those of
    :class:`SuperYangMills`, in terms of X / N^(1/4). The phase of the Pfaffian, left out here, is one only for N = 2.
    """

    def __init__(self, N, omega, **options):
        w = omega / N**0.25
        self.omega = omega
        super().__init__(N, 10, mass2=[3 * w**2 / 32] * 3 + [w**2 / 32] * 7, myers=w / 2, fermion_mass=w / 4, **options)

    def observables(self, state):
        out = super().observables(state)
        p = self.V.parts(state["X"])
        out["dlogZ"] = -(self.N * (2 * p["S2"] + p["S3"]) + self.N**2 * out["fermion_mass"]) / self.omega
        return out

    def exact(self):
        out = super().exact()
        if self.N == 2:
            from .exact import polarized_ikkt

            out["dlogZ"] = polarized_ikkt(self.N, self.omega)
        return out


class EguchiKawai(Model):
    """Eguchi-Kawai reduced model of lattice Yang-Mills theory, optionally twisted.

        S = -N/lam * sum_{a<b} 2 Re( z_ab Tr Ua Ub Ua^+ Ub^+ ),   z_ab = exp(2 pi i twist_ab / N)

    ``lam`` is the lattice 't Hooft coupling g^2 N, i.e. 1/lam = beta/(2N^2).
    ``twist`` is an antisymmetric integer matrix, or an integer used for every a<b.
    """

    def __init__(self, N, D, lam, twist=0):
        if D < 2:
            raise ValueError("D must be at least 2")
        if not lam > 0:
            raise ValueError("lam must be positive")
        n = np.asarray(twist)
        if (n != np.round(n)).any():
            raise ValueError("twist must be an integer or an antisymmetric D x D integer matrix")
        n = n.astype(int)
        if n.ndim == 0:
            n = np.triu(np.full((D, D), int(n)), 1)
            n = n - n.T
        if n.shape != (D, D) or (n + n.T).any():
            raise ValueError("twist must be an integer or an antisymmetric D x D integer matrix")
        self.N, self.D, self.lam, self.twist = N, D, float(lam), n
        self.z = np.exp(2j * np.pi * n / N)
        self.fields = {"U": Unitary((D,), special=True, scale=(lam / N / (D - 1)) ** 0.5 / 2)}

    def _plaquettes(self, U):
        for a in range(self.D):
            for b in range(a + 1, self.D):
                yield a, b, self.z[a, b] * (U[:, a] @ U[:, b] @ dag(U[:, b] @ U[:, a]))

    def action_and_force(self, state):
        U, k = state["U"], self.N / self.lam
        S, F = 0.0, 0 * U
        for a, b, P in self._plaquettes(U):
            S = S - 2 * k * trace(P).real
            # d Tr P = i eps Tr p A, with A the loop opened at the varied link
            A = P - dag(U[:, b]) @ P @ U[:, b]
            B = dag(U[:, a]) @ P @ U[:, a] - P
            F[:, a] += -1j * k * (A - dag(A))
            F[:, b] += -1j * k * (B - dag(B))
        return S, {"U": F}

    def observables(self, state):
        U, N, D = state["U"], self.N, self.D
        plaq = sum(trace(P).real / N for _, _, P in self._plaquettes(U)) / (D * (D - 1) / 2)
        return {"plaquette": plaq, "center": (abs(trace(U)) / N).mean(-1)}

    def exact(self):
        if self.N == self.D == 2:
            from .exact import eguchi_kawai_su2

            return {"plaquette": eguchi_kawai_su2(self.lam, int(self.twist[0, 1]) % 2)}
        return {}


class AdjointEguchiKawai(EguchiKawai):
    """Eguchi-Kawai model with Wilson fermions in the adjoint representation, D = 2, 3 or 4.

        S = S_gauge(N, D, lam, twist) - flavors log |det M(kappa)|,  M from :class:`~matrixmc.fermions.WilsonFermion`.

    ``flavors`` counts Dirac flavors; 1/2 is one Majorana flavor. For D = 2 and 4 the determinant is real, and
    positive for D = 4; its sign is not included. For D = 3 it is complex and the phase is left out. ``fermions``, ``condition`` and ``single`` are as in :class:`SuperQM`.
    """

    def __init__(self, N, D, lam, kappa, flavors=1, twist=0, fermions="rational", condition=1e5, single=False):
        from .fermions import PseudoFermion, WilsonFermion

        if fermions not in ("rational", "exact"):
            raise ValueError("fermions must be 'rational' or 'exact'")
        super().__init__(N, D, lam, twist)
        self.kappa, self.flavors = float(kappa), flavors
        self.fermion = WilsonFermion(D, kappa, flavors)
        self.pseudo = PseudoFermion(self.fermion, condition, single=single) if fermions == "rational" else None

    separate_action = property(lambda self: self.pseudo is not None)
    fast_steps = property(lambda self: 3 if self.pseudo else 0)

    def refresh(self, state, backend):
        if self.pseudo is None:
            return False
        self.pseudo.refresh(state["U"], state["U"], backend)
        return True

    def slow_force(self, state):
        return {"U": self.pseudo.force(state["U"], state["U"])[0]}

    def fast_force(self, state):
        return EguchiKawai.action_and_force(self, state)[1]

    def action(self, state):
        if self.pseudo is None:
            return self.action_and_force(state)[0]
        return EguchiKawai.action_and_force(self, state)[0] + self.pseudo.action(state["U"], state["U"])

    def action_and_force(self, state):
        S, F = EguchiKawai.action_and_force(self, state)
        if self.pseudo:
            return None, {"U": F["U"] + self.slow_force(state)["U"]}
        logdet, _, G, _ = self.fermion.log_det(state["U"])
        return S - self.flavors * logdet, {"U": F["U"] - self.flavors * G}

    def notes(self):
        return SuperQM.notes(self)

    def exact(self):
        if self.N == self.D == 2:
            from .exact import eguchi_kawai_su2_adjoint

            return {"plaquette": eguchi_kawai_su2_adjoint(self.lam, self.kappa, self.flavors, int(self.twist[0, 1]) % 2)}
        return {}


class OneMatrix(Model):
    """One Hermitian matrix, S = N Tr V(M) with V(x) = sum_k coeffs[k] x^k (coeffs[0] is x^0)."""

    def __init__(self, N, coeffs=(0, 0, 0.5)):
        c = np.trim_zeros(np.asarray(coeffs, dtype=float), "b")
        if len(c) < 3 or len(c) % 2 == 0 or c[-1] <= 0:
            raise ValueError("V must have even degree >= 2 and a positive leading coefficient")
        self.N, self.coeffs = N, c
        self.fields = {"M": Hermitian((), scale=N**-0.5)}

    def _poly(self, M, c):
        out = c[-1] * eye_like(M) + 0 * M
        for ck in c[-2::-1]:
            out = out @ M + ck * eye_like(M)
        return out

    def action_and_force(self, state):
        M = state["M"]
        d = self.coeffs[1:] * np.arange(1, len(self.coeffs))
        return self.N * trace(self._poly(M, self.coeffs)).real, {"M": self.N * herm(self._poly(M, d))}

    def observables(self, state):
        M2 = state["M"] @ state["M"]
        return {"trM2": trace(M2).real / self.N, "trM4": norm2(M2) / self.N}

    def exact(self):
        from .exact import one_matrix

        m = one_matrix(self.N, self.coeffs)
        return {"trM2": m[2], "trM4": m[4]}


class _Words:
    """V = sum_terms c * prod_i tr(w_i), tr = Tr/N, for words in named matrices; "AA|B" is tr(AA) tr(B)."""

    def __init__(self, N, action, fixed=None, observe=()):
        fixed = {} if fixed is None else dict(fixed)
        for w in list(action) + list(observe):
            if not isinstance(w, str) or not all(p.isalpha() for p in w.split("|")):
                raise ValueError(f"{w!r} is not a word; write letters, with | between traces, e.g. 'AABB' or 'AA|BB'")
        self.N = N
        self.fixed = {}
        for k, m in fixed.items():
            m = np.asarray(m, dtype=complex)
            if len(k) != 1 or not k.isalpha() or m.shape != (N, N):
                raise ValueError(f"fixed[{k!r}] must be one letter and an array of shape ({N}, {N})")
            self.fixed[k] = m
        self.terms = [(float(c), w.split("|")) for w, c in action.items()]
        self.observe = list(dict.fromkeys(list(action) + list(observe)))
        self.letters = sorted(set("".join(action)) - set("|") - set(self.fixed))
        extra = set("".join(observe)) - set("|") - set(self.letters) - set(self.fixed)
        if extra or not self.letters:
            raise ValueError(f"unknown letters {sorted(extra)}" if extra else "the action contains no dynamical matrix")
        for w in self.observe:
            if not set(w) & set(self.letters):
                raise ValueError(f"{w!r} contains no dynamical matrix")
        self.degree = [sum(ch in self.letters for w in ws for ch in w) for _, ws in self.terms]
        # cyclic derivative of each word: letter -> {remaining word: multiplicity}
        self.grad = {}
        for w in {w for _, ws in self.terms for w in ws}:
            g = self.grad[w] = {}
            for p, k in enumerate(w):
                if k in self.letters:
                    rest = w[p + 1:] + w[:p]
                    g.setdefault(k, {})
                    g[k][rest] = g[k].get(rest, 0) + 1

    def bind(self, mats):
        """A cache of word products for the given matrices."""
        ref = mats[self.letters[0]]
        cache = {"": eye_like(ref) + 0 * ref, **mats}
        for k, m in self.fixed.items():
            cache[k] = m if not is_torch(ref) else ref.new_tensor(m)
        return cache

    def product(self, w, cache):
        if w not in cache:
            h = len(w) // 2
            cache[w] = self.product(w[:h], cache) @ self.product(w[h:], cache)
        return cache[w]

    def tr(self, w, cache):
        """Tr(w)/N, complex."""
        h = (len(w) + 1) // 2
        a, b = self.product(w[:h], cache), self.product(w[h:], cache)
        return (a * b.swapaxes(-1, -2)).sum((-1, -2)) / self.N

    def values(self, cache):
        """Real value of every term (coefficient included)."""
        out = []
        for c, ws in self.terms:
            v = c
            for w in ws:
                v = v * self.tr(w, cache)
            out.append(v.real)
        return out

    def force(self, cache):
        """d(N^2 V)/dX for each letter."""
        F = {k: 0.0 for k in self.letters}
        for c, ws in self.terms:
            for i, w in enumerate(ws):
                pre = c * self.N
                for j, other in enumerate(ws):
                    if j != i:
                        pre = pre * self.tr(other, cache)
                if len(ws) > 1:
                    pre = pre[..., None, None]
                for k, g in self.grad[w].items():
                    F[k] = F[k] + herm(pre * sum(m * self.product(r, cache) for r, m in g.items()))
        return F

    def measure(self, cache):
        out = {}
        for w in self.observe:
            v = 1.0
            for p in w.split("|"):
                v = v * self.tr(p, cache)
            out[w] = v.real
        return out


class WordModel(Model):
    """Hermitian matrices with a polynomial action written as words.

    ``WordModel(N, {"AA": 1/2, "BB": 1/2, "ABAB": -h, "AABB": h})`` is
    S = N Tr( A^2/2 + B^2/2 - h ABAB + h A^2 B^2 ). Each letter is one matrix. ``|`` separates traces:
    ``"AA|BB": c`` adds c Tr(A^2) Tr(B^2), so that every term is of order N^2. In general
    S = N^2 sum_terms c prod_i Tr(w_i)/N. Coefficients are real and the real part is taken.

    ``fixed`` gives constant matrices, e.g. ``fixed={"L": L}`` for the action {"AALL": c}.
    ``observe`` lists further words to record. Convergence of the integral is up to you.
    """

    def __init__(self, N, action, observe=(), fixed=None, traceless=False):
        self.N, self.words = N, _Words(N, action, fixed, observe)
        self.traceless = traceless
        self.fields = {k: Hermitian((), traceless=traceless, scale=N**-0.5) for k in self.words.letters}

    def action_and_force(self, state):
        cache = self.words.bind(state)
        return self.N**2 * sum(self.words.values(cache)), self.words.force(cache)

    def observables(self, state):
        w = self.words
        cache = w.bind(state)
        dof = len(self.fields) * (1 - self.traceless / self.N**2)
        virial = sum(d * v for d, v in zip(w.degree, w.values(cache))) / dof
        return {**w.measure(cache), "virial": virial}

    def exact(self):
        return {"virial": 1.0}


class GrossWitten(Model):
    """One unitary matrix, S = -(N/lam) Tr(U + U^+) (Gross-Witten-Wadia); transition at lam = 2."""

    def __init__(self, N, lam):
        if not lam > 0:
            raise ValueError("lam must be positive")
        self.N, self.lam = N, float(lam)
        self.fields = {"U": Unitary((), scale=(lam / N / 2) ** 0.5)}

    def action_and_force(self, state):
        U, k = state["U"], self.N / self.lam
        return -2 * k * trace(U).real, {"U": -1j * k * (U - dag(U))}

    def observables(self, state):
        return {"trU": trace(state["U"]).real / self.N}

    def exact(self):
        from .exact import gross_witten

        return {"trU": gross_witten(self.N, self.lam)}


class CustomModel(Model):
    """Any action you can write with PyTorch operations; forces come from autograd.

    ``action(**fields)`` receives tensors of shape ``(chains, *shape, N, N)`` and returns one
    real number per chain. ``observables`` maps names to functions of the same arguments.

    >>> two = CustomModel(8, {"A": Hermitian(), "B": Hermitian()},
    ...     lambda A, B: 8 * trace(A @ A / 2 + B @ B / 2 - 0.3 * A @ B).real)
    """

    def __init__(self, N, fields, action, observables=None):
        self.N, self.fields, self._action = N, fields, action
        self._obs = observables or {}

    def action_and_force(self, state):
        try:
            import torch
        except ImportError as e:
            raise ImportError("CustomModel differentiates the action with PyTorch: pip install 'matrixmc[torch]'") from e
        native = is_torch(next(iter(state.values())))
        t = {k: torch.as_tensor(v).detach().clone().requires_grad_(True) for k, v in state.items()}
        S = self._action(**t)
        if S.shape != (len(next(iter(t.values()))),) or S.is_complex():
            raise ValueError(f"action must return one real number per chain, got shape {tuple(S.shape)}, dtype {S.dtype}")
        grads = torch.autograd.grad(S.sum(), list(t.values()))
        F = {}
        for (k, x), g in zip(t.items(), grads):
            f = 1j * x.detach() @ g.mH if isinstance(self.fields[k], Unitary) else g
            F[k] = herm(f)
        S = S.detach()
        return (S, F) if native else (S.numpy(), {k: f.numpy() for k, f in F.items()})

    def observables(self, state):
        return {k: f(**state) for k, f in self._obs.items()}
