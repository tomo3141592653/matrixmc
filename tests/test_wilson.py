import numpy as np
import pytest

import matrixmc as mm
from matrixmc._linalg import NumpyBackend, expi, random_hermitian, random_unitary
from matrixmc.fermions import WilsonFermion


def test_conjugate_and_commuting_links():
    rng = np.random.default_rng(0)
    for D in (2, 3, 4):
        op = WilsonFermion(D, 0.13)
        U = random_unitary(NumpyBackend(1), (2, D), 3)
        f, g = (rng.normal(size=(2, 1, op.n, 3, 3)) + 1j * rng.normal(size=(2, 1, op.n, 3, 3)) for _ in range(2))
        b = op.prepare(U)
        assert np.vdot(g, op.apply(f, b)) == pytest.approx(np.vdot(op.apply_dagger(g, b), f))
        # diagonal links: free Wilson fermions with the momenta theta_i - theta_j
        t = rng.normal(size=(1, D, 3))
        U = np.exp(1j * t)[..., None] * np.eye(3)
        p = t[0, :, :, None] - t[0, :, None, :]
        q = (1 - 2 * op.kappa * np.cos(p).sum(0)) ** 2 + (2 * op.kappa) ** 2 * (np.sin(p) ** 2).sum(0)
        want = op.n / 2 * (np.log(q).sum() - np.log(q[0, 0]))  # one of the three neutral components is the trace
        assert op.log_det(U)[0][0] == pytest.approx(want)


def test_determinant_is_real_and_positive_in_four_dimensions():
    for N in (2, 3):
        U = random_unitary(NumpyBackend(2), (6, 4), N)
        assert np.allclose(WilsonFermion(4, 0.3).log_det(U)[1], 1)


@pytest.mark.parametrize("fermions", ["exact", "rational"])
@pytest.mark.parametrize("D, flavors", [(2, 1), (4, 0.5), (3, 2)])
def test_force(fermions, D, flavors):
    m = mm.AdjointEguchiKawai(3, D, 1.5, 0.12, flavors, twist=1, fermions=fermions)
    xp = NumpyBackend(3)
    U, p = random_unitary(xp, (2, D), 3), random_hermitian(xp, (2, D), 3)
    m.refresh({"U": U}, xp)
    if m.pseudo:
        m.pseudo.force_tol = 1e-10
    F, h = m.action_and_force({"U": U})[1]["U"], 1e-5
    S = [m.action({"U": expi(e * p) @ U}) for e in (h, -h)]
    assert (S[0] - S[1]) / (2 * h) == pytest.approx((F @ p).trace(axis1=-2, axis2=-1).real.sum(1), rel=1e-5)


def test_pseudofermions_give_the_determinant():
    """<exp(-phi^+ (K'^-p - K^-p) phi)> over the heat bath at U is the ratio of the determinants at U' and U."""
    xp = NumpyBackend(4)
    U = np.broadcast_to(random_unitary(xp, (1, 2), 2), (20000, 2, 2, 2))
    V = expi(0.1 * random_hermitian(xp, (1, 2), 2)) @ U[:1]
    for flavors in (0.5, 1, 1.5):
        m = mm.AdjointEguchiKawai(2, 2, 1.0, 0.15, flavors)
        m.refresh({"U": U}, xp)
        w = np.exp(-m.pseudo.action(np.broadcast_to(V, U.shape), None) + m.pseudo.action(U, None))
        op = m.fermion
        want = np.exp(flavors * (op.log_det(V)[0] - op.log_det(U[:1])[0]))[0]
        assert abs(w.mean() - want) < 4 * w.std() / len(w) ** 0.5 and w.std() / len(w) ** 0.5 < 0.05 * abs(want - 1)


@pytest.mark.parametrize("fermions", ["exact", "rational"])
@pytest.mark.parametrize("kappa, flavors, twist", [(0.2, 1, 0), (0.24, 2, 1)])
def test_su2_plaquette(fermions, kappa, flavors, twist):
    m = mm.AdjointEguchiKawai(2, 2, 3.0, kappa, flavors, twist, fermions=fermions)
    want = m.exact()["plaquette"]
    assert abs(want - mm.EguchiKawai(2, 2, 3.0, twist).exact()["plaquette"]) > 0.03
    s = mm.sample(m, n=300, chains=48, warmup=60, seed=1)
    assert abs(s["plaquette"].pull(want)) < 4 and s["plaquette"].error < 0.01


def test_phase_of_the_determinant():
    """Real for D = 2 and 4, complex for D = 3, as the documentation says."""
    from matrixmc.fermions import WilsonFermion

    xp = mm._linalg.NumpyBackend(0)
    for D, real in ((2, True), (3, False), (4, True)):
        U = mm._linalg.random_unitary(xp, (5, D), 3)
        sign = np.linalg.slogdet(WilsonFermion(D, 0.3).dense(U))[0]
        assert (abs(sign.imag).max() < 1e-8) == real
