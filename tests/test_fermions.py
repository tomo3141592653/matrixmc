import numpy as np
import pytest

from matrixmc._linalg import NumpyBackend, expi, random_hermitian, random_unitary
from matrixmc.fermions import AdjointFermion, gamma_matrices


def fields(D, L=4, N=3, C=2, seed=0):
    xp = NumpyBackend(seed)
    rng = np.random.default_rng(seed)
    f = lambda: rng.normal(size=(C, L, 2 * (D - 1), N, N)) + 1j * rng.normal(size=(C, L, 2 * (D - 1), N, N))
    return xp, random_hermitian(xp, (C, L, D), N), random_unitary(xp, (C, L), N), f(), f()


@pytest.mark.parametrize("D", [2, 3, 5, 9])
def test_clifford(D):
    g = gamma_matrices(D)
    for a in range(D):
        for b in range(D):
            assert np.allclose(g[a] @ g[b] + g[b] @ g[a], 2 * (a == b) * np.eye(2 * D - 2))


@pytest.mark.parametrize("kinetic", ["simple", "forward2"])
@pytest.mark.parametrize("D", [2, 3, 5, 9])
def test_operator(D, kinetic):
    xp, X, U, f, h = fields(D)
    op = AdjointFermion(D, 4, 0.3, kinetic)
    b = op.prepare(X, U)
    dot = lambda u, v: (u.conj() * v).sum((1, 2, 3, 4))
    assert np.allclose(dot(h, op.apply(f, b)), dot(op.apply_dagger(h, b), f))
    # gauge covariance
    g = random_unitary(xp, (2, 4), 3)
    r = lambda Y: g[:, :, None] @ Y @ g.conj().swapaxes(-1, -2)[:, :, None]
    b2 = op.prepare(r(X), g @ U @ np.roll(g, -1, 1).conj().swapaxes(-1, -2))
    assert np.allclose(op.apply(r(f), b2), r(op.apply(f, b)))
    # derivatives
    FX, FU = op.force(h, f, b)
    dX, p, e = random_hermitian(xp, X.shape[:3], 3), random_hermitian(xp, U.shape[:2], 3), 1e-5
    val = lambda s: dot(h, op.apply(f, op.prepare(X + s * dX, expi(s * p) @ U))).real
    tr = lambda a, c: (a * c.swapaxes(-1, -2)).sum((-1, -2)).real
    assert np.allclose((val(e) - val(-e)) / 2 / e, tr(FX, dX).sum((1, 2)) + tr(FU, p).sum(1), rtol=1e-6)


@pytest.mark.parametrize("D", [2, 3, 5, 9])
def test_free_spectrum_and_antisymmetry(D):
    L, N, a = 4, 2, 0.4
    op = AdjointFermion(D, L, a)
    U = np.broadcast_to(np.eye(N, dtype=complex), (1, L, N, N))
    X = np.zeros((1, L, D, N, N), complex)
    sv = np.sort(np.linalg.svd(op.dense(X, U)[0], compute_uv=False))
    p = np.pi * (2 * np.arange(L) + 1) / L
    assert np.allclose(sv, np.sort(np.repeat(2 * abs(np.sin(p / 2)), 2 * (D - 1) * N * N)))  # no doublers
    # det M is a square: eigenvalues of M times its charge conjugation come in pairs, so |det M|^(1/2) is smooth
    _, X, U, *_ = fields(D, L=3, N=2, C=1)
    op = AdjointFermion(D, 3, a)
    s, ld = np.linalg.slogdet(op.dense(X, U)[0])
    s2, ld2 = np.linalg.slogdet(op.dense(-X.conj(), U.conj())[0])
    assert np.isclose(ld, ld2)


@pytest.mark.parametrize("D", [2, 3, 5])
def test_exact_model_forces(D):
    import matrixmc as mm

    m = mm.SuperQM(2, D=D, T=0.8, sites=3, fermions="exact")
    xp, X, U, *_ = fields(D, L=3, N=2, C=2)
    s = {"X": 0.7 * X, "U": U}
    F = m.action_and_force(s)[1]
    dX, p, e = random_hermitian(xp, X.shape[:3], 2), random_hermitian(xp, U.shape[:2], 2), 1e-5
    val = lambda t: m.action({"X": s["X"] + t * dX, "U": expi(t * p) @ U})
    tr = lambda a, c: (a * c.swapaxes(-1, -2)).sum((-1, -2)).real
    assert np.allclose((val(e) - val(-e)) / 2 / e, tr(F["X"], dX).sum((1, 2)) + tr(F["U"], p).sum(1), rtol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_pseudofermion_action_and_force(backend):
    from matrixmc._linalg import TorchBackend, to_numpy
    from matrixmc.fermions import PseudoFermion

    xp, X, U, *_ = fields(3, L=3, N=2, C=2)
    X = 0.7 * X
    op = AdjointFermion(3, 3, 0.4)
    pf = PseudoFermion(op, condition=1e6, cg_tol=1e-12, force_tol=1e-8)
    if backend == "torch":
        pytest.importorskip("torch")
        xt = TorchBackend(0)
    else:
        xt = xp
    as_ = xt.asarray
    pf.refresh(as_(X), as_(U), xt)
    assert pf.check < 1e-6
    S = to_numpy(pf.action(as_(X), as_(U)))
    FX, FU = map(to_numpy, pf.force(as_(X), as_(U)))
    # against the eigenvalues of M^+ M
    M = op.dense(X, U)
    w, v = np.linalg.eigh(M.conj().swapaxes(1, 2) @ M)
    amp = abs(np.einsum("cik,ci->ck", v.conj(), to_numpy(pf.phi).reshape(2, -1))) ** 2
    assert np.allclose(S, (amp * w**-0.25).sum(1), rtol=1e-6)
    dX, p, e = random_hermitian(xp, X.shape[:3], 2), random_hermitian(xp, U.shape[:2], 2), 1e-4
    val = lambda t: to_numpy(pf.action(as_(X + t * dX), as_(expi(t * p) @ U)))
    tr = lambda a, c: (a * c.swapaxes(-1, -2)).sum((-1, -2)).real
    assert np.allclose((val(e) - val(-e)) / 2 / e, tr(FX, dX).sum((1, 2)) + tr(FU, p).sum(1), rtol=1e-5)
    pf.single = True
    G = to_numpy(pf.force(as_(X), as_(U))[0])
    assert G.dtype == complex and np.allclose(G, FX, atol=1e-3 * abs(FX).max())


def test_rational_hmc_conserves_energy_and_is_reversible():
    import matrixmc as mm
    from matrixmc import hmc

    m = mm.SuperQM(2, D=3, T=2.0, sites=3, single=True)
    xp, X, U, *_ = fields(3, L=3, N=2, C=2)
    s = {"X": 0.7 * X, "U": U}
    m.refresh(s, xp)
    P = hmc.random_momenta(m, 2, xp)
    H = lambda st, p: m.action(st) + hmc.kinetic_energy(p)
    dH = []
    for steps in (20, 40):
        t, Q, _, _ = hmc.integrate(m, s, P, 0.4 / steps, steps)
        dH.append(abs(H(t, Q) - H(s, P)).max())
    assert dH[1] < 0.35 * dH[0]
    back, Q, _, _ = hmc.integrate(m, t, {k: -v for k, v in Q.items()}, 0.4 / steps, steps)
    assert np.allclose(back["X"], s["X"], atol=2e-5)


@pytest.mark.parametrize("D", [2, 3, 5, 9])
def test_pfaffian_exists(D):
    # a matrix C with C gamma_a = gamma_a^T C makes C M antisymmetric, so the integral over the spinors is a Pfaffian
    g, n = gamma_matrices(D), 2 * (D - 1)
    eqs = [np.kron(np.eye(n), h.T) - np.kron(h.T, np.eye(n)) for h in g]
    sv, V = np.linalg.svd(np.concatenate(eqs))[1:]
    V = V[sv < 1e-10].conj()
    C = (np.random.default_rng(0).normal(size=len(V)) @ V).reshape(n, n)
    C = C + C.T
    assert max(abs(C @ h - h.T @ C).max() for h in g) < 1e-12 and np.linalg.cond(C) < 1e3
    _, X, U, *_ = fields(D, L=3, N=2, C=1)
    M = AdjointFermion(D, 3, 0.4).dense(X, U)[0]
    transpose = np.arange(4).reshape(2, 2).T.ravel()  # Tr(f g) pairs the entries ij and ji
    B = np.kron(np.eye(3), np.kron(C, np.eye(4)[transpose])) @ M
    assert np.allclose(B, -B.T)


@pytest.mark.parametrize("kinetic", ["simple", "forward2"])
@pytest.mark.parametrize("D", [2, 3, 5, 9])
def test_mass_from_commuting_matrices(D, kinetic):
    # Separated diagonal matrices give the off-diagonal fermions the mass x: |det M| ~ (2 cosh(beta x / 2))^(2(D-1))
    beta, x, out = 1.0, 2.0, []
    for L in (32, 64):
        X = np.zeros((1, L, D, 2, 2), complex)
        X[:, :, 0] = np.diag([x / 2, -x / 2])
        U = np.broadcast_to(np.eye(2, dtype=complex), (1, L, 2, 2))
        op = AdjointFermion(D, L, beta / L, kinetic)
        logdet = lambda X: _logdet_momentum(op, X, U)
        out.append((logdet(X) - logdet(0 * X)) / (2 * 2 * (D - 1)))
    limit = 2 * out[1] - out[0]  # the error is linear in the spacing for both, from the largest momenta
    assert limit == pytest.approx(np.log(np.cosh(beta * x / 2)), abs=0.01)


def _logdet_momentum(op, X, U):
    """log |det M| for fields that do not depend on time, one momentum at a time."""
    L, n = op.sites, 2 * (op.D - 1)
    e = np.zeros((1, 4 * n, L, n, 2, 2), complex)
    e.reshape(1, 4 * n, L, 4 * n)[0, np.arange(4 * n), 0, np.arange(4 * n)] = 1
    row = op.apply(e, op.prepare(X[:, None], U[:, None])).reshape(4 * n, L, 4 * n)
    t = np.arange(L)
    p = np.pi * (2 * np.arange(L) + 1) / L
    blocks = np.einsum("pt,itj->pij", np.exp(-1j * p[:, None] * t), row)
    return np.linalg.slogdet(blocks)[1].sum()


@pytest.mark.parametrize("N", [2, 3])
def test_zero_point_energy_of_fuzzy_spheres(N):
    # The classical vacua of the BMN model are supersymmetric: the frequencies of the bosons and of the fermions around
    # a fuzzy sphere have equal sums. This fixes the sign of the fermion mass relative to the Myers term.
    import matrixmc as mm

    mu = 1.3
    m = mm.BMN(N, mu, fermions="exact", sites=3)
    X = mm.fuzzy_spheres(m, [N])["X"][0, 0]
    basis = np.zeros((N * N, N, N), complex)
    for k, (i, j) in enumerate(np.ndindex(N, N)):
        basis[k, i, j] += 0.5 if i == j else (1 if i < j else 1j) / 2
        basis[k] += basis[k].conj().T
        basis[k] /= np.linalg.norm(basis[k])
    dirs = np.zeros((9 * N * N, 9, N, N), complex)
    for d in range(9):
        dirs[d * N * N:(d + 1) * N * N, d] = basis
    e = 1e-4
    F = lambda s: m.V.parts(X + s * dirs)["F"]
    H = np.einsum("bdij,cdji->bc", (F(e) - F(-e)) / 2 / e, dirs).real
    w = np.linalg.eigvalsh((H + H.T) / 2)
    assert w.min() > -1e-6
    bosons = np.sqrt(np.clip(w, 0, None)).sum()
    op = m.fermion
    size = 16 * N * N
    f = np.eye(size, dtype=complex).reshape(size, 1, 16, N, N)
    h = op._yukawa(f, op.prepare(X[None, None], np.eye(N)[None, None] + 0j)).reshape(size, size) / op.a
    assert np.allclose(h, h.conj().T)
    assert abs(np.linalg.eigvalsh(h)).sum() / 2 == pytest.approx(bosons, rel=1e-3)


def test_mass_term():
    from matrixmc.fermions import PseudoFermion

    xp, X, U, *_ = fields(9, L=3, N=2, C=2)
    X = 0.5 * X
    zero, one = np.zeros((1, 3, 9, 1, 1), complex), np.ones((1, 3, 1, 1), complex)

    def ld(m):  # without the trace, which decouples
        op = AdjointFermion(9, 3, 0.3, mass=m)
        return op.log_det(X, U)[0] - op.log_det(zero, one)[0]

    op = AdjointFermion(9, 3, 0.3, mass=1.5)
    e = 1e-3
    assert np.allclose(op.mass_term(X, U), -(ld(1.5 * (1 + e)) - ld(1.5 * (1 - e))) / 4 / e, rtol=1e-5)
    pf = PseudoFermion(op)
    pf.refresh(X, U, xp)
    S = []
    for m in (1.5 * (1 + e), 1.5 * (1 - e)):
        pf.op = AdjointFermion(9, 3, 0.3, mass=m)
        S.append(pf.action(X, U))
    pf.op = op
    assert np.allclose(pf.mass_term(X, U), (S[0] - S[1]) / 2 / e, rtol=1e-4)


@pytest.mark.parametrize("D", [3, 4, 6, 10])
def test_point_fermion(D):
    from matrixmc.fermions import PointFermion

    xp = NumpyBackend(0)
    rng = np.random.default_rng(0)
    op = PointFermion(D, 0.7 if D == 10 else 0.0)
    f, h = (rng.normal(size=(2, 1, op.n, 3, 3, 2)) @ [1, 1j] for _ in range(2))
    X, U = random_hermitian(xp, (2, 1, D), 3), np.broadcast_to(np.eye(3) + 0j, (2, 1, 3, 3))
    b = op.prepare(X, U)
    dot = lambda u, v: (u.conj() * v).sum((1, 2, 3, 4))
    assert np.allclose(dot(h, op.apply(f, b)), dot(op.apply_dagger(h, b), f))
    dX, e = random_hermitian(xp, X.shape[:3], 3), 1e-5
    val = lambda s: op.log_det(X + s * dX, U)[0]
    assert np.allclose((val(e) - val(-e)) / 2 / e, (op.log_det(X, U)[2] * dX.swapaxes(-1, -2)).sum((1, 2, 3, 4)).real, rtol=1e-5)
    # log |det M| does not depend on rotations of the massless matrices
    q = np.linalg.qr(rng.normal(size=(D, D)))[0]
    if D != 10:
        assert np.allclose(op.log_det(np.einsum("ab,csbij->csaij", q, X), U)[0], val(0))
    if D == 4:
        assert np.allclose(op.log_det(X, U)[1], 1)  # no sign problem


def test_polarized_ikkt_partition_function():
    import matrixmc as mm

    # for small omega each separated eigenvalue contributes 1/omega^2; for large omega the fuzzy sphere wins
    for N in (2, 3):
        assert mm.exact.polarized_ikkt(N, 0.05) * 0.05 == pytest.approx(-2 * (N - 1), rel=0.01)
        assert mm.exact.polarized_ikkt(N, 20.0) == pytest.approx(9 * 4 * 20.0**3 / 2**15 * (N**3 - N), rel=0.01)


@pytest.mark.parametrize("D", [4, 10])
def test_super_yang_mills_virial(D):
    import matrixmc as mm

    m = mm.SuperYangMills(2, D, mass2=1.0)
    s = mm.sample(m, n=60, chains=64, warmup=100, seed=D, step_size=0.2)
    assert abs(s["virial"].value - 1) < 5 * s["virial"].error < 0.2


@pytest.mark.parametrize("L, m, t", [(4, 0.375, 0.7), (3, 0.2, 2.1), (5, 0.6, 0.0)])
def test_massive_determinant_without_matrices(L, m, t):
    """X = 0 and a constant gauge field: half of the components propagate with 1 + am, half with 1 - am."""
    op = AdjointFermion(9, L, 1.0, mass=m)
    u = np.diag(np.exp(0.5j * t / L * np.array([1, -1])))
    M = op.dense(np.zeros((1, L, 9, 2, 2), complex), np.broadcast_to(u, (1, L, 2, 2)))[0]
    want = sum(4 * (L * np.log(r) + np.log(2 * np.cosh(L * np.log(r)) + 2 * np.cos(s)))
               for r in (1 + m, 1 - m) for s in (0, 0, t, -t))
    assert np.linalg.slogdet(M)[1] == pytest.approx(want, rel=1e-11)
