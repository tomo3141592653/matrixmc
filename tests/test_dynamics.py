"""Checks that hold to rounding: forces, reversibility, order of the integrator, backends."""
import numpy as np
import pytest

import matrixmc as mm
from matrixmc import hmc
from matrixmc._linalg import NumpyBackend, expi, random_hermitian

MODELS = {
    "ym": mm.YangMills(4, 4),
    "ym-mass-myers": mm.YangMills(4, 5, mass2=[1, 2, 3, 4, 5], myers=0.7),
    "bfss-simple": mm.BFSS(3, T=0.8, sites=5, D=3),
    "bfss-forward2": mm.BFSS(3, T=0.8, sites=5, D=3, kinetic="forward2"),
    "bmn": mm.BMN(3, mu=1.3, T=0.9, sites=4),
    "oscillator": mm.GaugedQM(3, D=2, sites=4, mass2=1.0, commutator=False),
    "ek": mm.EguchiKawai(4, 3, lam=1.5),
    "tek": mm.EguchiKawai(4, 4, lam=1.5, twist=1),
    "one-matrix": mm.OneMatrix(5, [0, 0.2, 0.5, -0.1, 0.3]),
    "words": mm.WordModel(4, {"A": 0.3, "AA": 0.5, "BB": 0.7, "AAB": 0.1, "ABAB": -0.3, "AABB": 0.4, "AAAA": 0.2, "BBBB": 0.2}),
    "multitrace": mm.WordModel(4, {"AA": 0.5, "AAAA": 0.3, "A|AAA": 0.4, "AA|AA": 0.2, "AB|AB": 0.1, "BB": 1}),
    "fixed": mm.WordModel(4, {"AA": 0.5, "AAAA": 0.3, "AALL": 0.4, "ALAL": -0.4, "AK": 0.2},
                          fixed={"L": mm.spin_matrices(4)[1], "K": mm.spin_matrices(4)[0]}),
    "qm-words": mm.GaugedQM(3, D=2, sites=4, mass2=1.0, potential={"AAAA": 0.3, "AABB": 0.2, "A|A": 0.1, "BBB": 0.1}),
    "qm-one": mm.GaugedQM(3, D=1, sites=4, potential={"AA": -1.0, "AAAA": 1.0}),
    "qm-ungauged": mm.GaugedQM(3, D=2, sites=4, mass2=1.0, gauged=False, kinetic="forward2"),
    "gww": mm.GrossWitten(4, 1.7),
}


@pytest.fixture(params=MODELS, ids=list(MODELS))
def model(request):
    return MODELS[request.param]


def start(model, chains=3, seed=1):
    xp = NumpyBackend(seed)
    return hmc.initial_state(model, chains, xp, "hot"), xp


def test_force_is_gradient(model):
    s, xp = start(model)
    P = {k: random_hermitian(xp, (3, *f.shape), model.N) for k, f in model.fields.items()}
    F = model.action_and_force(s)[1]

    def shifted(h):
        return {k: s[k] + h * P[k] if isinstance(f, mm.Hermitian) else expi(h * P[k]) @ s[k]
                for k, f in model.fields.items()}

    h = 1e-3  # five-point formula
    S = {i: model.action(shifted(i * h)) for i in (-2, -1, 1, 2)}
    num = (8 * (S[1] - S[-1]) - (S[2] - S[-2])) / (12 * h)
    ana = sum((F[k].conj() * P[k]).real.reshape(3, -1).sum(1) for k in P)
    scale = max(1, abs(ana).max())
    assert np.allclose(num, ana, atol=1e-7 * scale, rtol=0)


@pytest.mark.parametrize("integrator", ["leapfrog", "omelyan"])
def test_reversible_and_second_order(model, integrator):
    s, xp = start(model)
    P = hmc.random_momenta(model, 3, xp)
    H0 = model.action(s) + hmc.kinetic_energy(P)
    s1, P1, S1, _ = hmc.integrate(model, s, P, 0.02, 10, integrator=integrator)
    back, *_ = hmc.integrate(model, s1, {k: -p for k, p in P1.items()}, 0.02, 10, integrator=integrator)
    assert all(np.allclose(back[k], s[k], atol=1e-10) for k in s)
    dH = []
    for n in (20, 40):
        _, P1, S1, _ = hmc.integrate(model, s, P, 0.2 / n, n, integrator=integrator)
        dH.append(np.abs(S1 + hmc.kinetic_energy(P1) - H0).max())
    assert 3.4 < dH[0] / dH[1] < 4.6


def test_gauge_invariance():
    m = MODELS["bfss-forward2"]
    s, xp = start(m)
    g = hmc.random_unitary(xp, (3, m.sites), m.N)
    X = g[:, :, None] @ s["X"] @ mm.dag(g)[:, :, None]
    U = g @ s["U"] @ mm.dag(np.roll(g, -1, 1))
    assert np.allclose(m.action({"X": X, "U": U}), m.action(s))


def test_forward2_is_the_square_of_the_difference():
    m = MODELS["bfss-forward2"]
    s, _ = start(m)
    X, U = s["X"], s["U"][:, :, None]
    Um = np.roll(U, 1, 1)
    f = 2 * X - U @ np.roll(X, -1, 1) @ mm.dag(U) / 2 - 1.5 * mm.dag(Um) @ np.roll(X, 1, 1) @ Um
    kin = m.N / (2 * m.a) * mm.norm2(f).sum((1, 2))
    pot = -m.N * m.a / 4 * sum(mm.trace(mm.comm(X[:, :, a], X[:, :, b]) @ mm.comm(X[:, :, a], X[:, :, b])).real.sum(1)
                               for a in range(3) for b in range(3))
    assert np.allclose(m.action(s), kin + pot)


def test_torch_backend_matches_numpy(model):
    torch = pytest.importorskip("torch")
    s, _ = start(model)
    S, F = model.action_and_force(s)
    S2, F2 = model.action_and_force({k: torch.as_tensor(v) for k, v in s.items()})
    assert np.allclose(S, S2.numpy())
    assert all(np.allclose(F[k], F2[k].numpy()) for k in F)


def test_custom_model_autograd_matches_hand_written_force():
    pytest.importorskip("torch")
    N = 4
    ym, ek = mm.YangMills(N, 3), mm.EguchiKawai(N, 2, lam=1.5)

    def s_ym(X):
        c = sum(mm.norm2(mm.comm(X[:, a], X[:, b])) for a in range(3) for b in range(3))
        return N / 4 * c

    def s_ek(U):
        return -2 * N / 1.5 * mm.trace(U[:, 0] @ U[:, 1] @ mm.dag(U[:, 0]) @ mm.dag(U[:, 1])).real

    for model, act in ((ym, s_ym), (ek, s_ek)):
        s, _ = start(model)
        S, F = model.action_and_force(s)
        S2, F2 = mm.CustomModel(N, model.fields, act).action_and_force(s)
        assert np.allclose(S, S2)
        assert all(np.allclose(F[k], F2[k]) for k in F)


def test_words_match_yang_mills():
    ym = mm.YangMills(4, 2, mass2=1.0)
    s, _ = start(ym)
    X = s["X"]
    w = mm.WordModel(4, {"AA": 0.5, "BB": 0.5, "ABAB": -1, "AABB": 1})
    S, F = w.action_and_force({"A": X[:, 0], "B": X[:, 1]})
    S2, F2 = ym.action_and_force(s)
    assert np.allclose(S, S2) and np.allclose(F["A"], F2["X"][:, 0]) and np.allclose(F["B"], F2["X"][:, 1])


@pytest.mark.parametrize("size", [1e-3, 0.3, 5.0])
def test_exponential_agrees_between_backends(size):
    torch = pytest.importorskip("torch")
    h = size * random_hermitian(NumpyBackend(2), (7,), 5)
    assert np.allclose(expi(h), expi(torch.as_tensor(h)).numpy(), atol=1e-13)


def test_fuzzy_spheres_are_classical_solutions():
    for m in (mm.YangMills(6, 4, myers=1.7), mm.YangMills(6, 3, mass2=0.5, myers=1.2), mm.BMN(6, mu=1.5, sites=4)):
        for sizes in ([6], [3, 2, 1]):
            s = mm.fuzzy_spheres(m, sizes, chains=2)
            S, F = m.action_and_force(s)
            assert abs(F["X"]).max() < 1e-11
            if m.fields.get("U"):
                assert np.allclose(S, 0)  # BMN vacua have zero energy
    J = mm.spin_matrices(5)
    assert np.allclose(mm.comm(J[0], J[1]), 1j * J[2])


def test_time_correlator():
    m = MODELS["bfss-simple"]
    s, xp = start(m)
    c = mm.time_correlator(s)
    assert np.allclose(c[:, 0].sum(1), mm.norm2(s["X"]).sum(-1).mean(1) / m.N)
    free = mm.time_correlator({"X": s["X"]})
    assert np.allclose(free[:, 1:], free[:, :0:-1])  # periodic without a gauge field
    g = hmc.random_unitary(xp, (3, m.sites), m.N)
    t = {"X": g[:, :, None] @ s["X"] @ mm.dag(g)[:, :, None], "U": g @ s["U"] @ mm.dag(np.roll(g, -1, 1))}
    assert np.allclose(c, mm.time_correlator(t))
