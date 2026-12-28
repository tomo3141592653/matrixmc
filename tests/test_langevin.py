import numpy as np
import pytest

import matrixmc as mm
from matrixmc import exact
from matrixmc.complex_langevin import (ComplexGrossWitten, ComplexPolarizedIKKT, ComplexYangMills, LangevinSamples,
                               LorentzianYangMills, _cool, _expi, _imaginary_norm)


def cplx(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def off(e, want):
    """Distance from the exact value in standard errors, real and imaginary part."""
    want = complex(want)
    return max(abs(e.real.pull(want.real)), abs(e.imag.pull(want.imag)) if e.imag.error else 0.0)


def test_gross_witten_complex_exact():
    for b1, b2 in ((1.0, 1.0), (3 + 0.5j, 2.5), (1 + 1j, -0.4)):
        t = 2 * np.pi * np.arange(48) / 48
        z = np.exp(1j * np.stack(np.meshgrid(t, t, t), -1).reshape(-1, 3))
        w = abs((z[:, 0] - z[:, 1]) * (z[:, 0] - z[:, 2]) * (z[:, 1] - z[:, 2])) ** 2 * np.exp(1.5 * (b1 * z.sum(1) + b2 * (1 / z).sum(1)))
        assert exact.gross_witten_complex(3, b1, b2)["trU"] == pytest.approx((w * z.sum(1)).sum() / w.sum() / 3, abs=1e-10)


def test_su2_integral():
    # real couplings against HMC, equal rotation of all matrices, and the scaling law of the massless model
    a = sum(exact.yang_mills_su2_complex(5, 1, 1, 1.0, 1.0))
    s = mm.sample(mm.YangMills(2, 5, mass2=1.0), n=2000, chains=16, seed=1)["trX2"]
    assert abs(s.pull(a.real)) < 4
    r = np.exp(0.3j)  # X -> r X
    b = sum(exact.yang_mills_su2_complex(5, r**4, r**4, r**2, r**2))
    assert b == pytest.approx(a / r**2, rel=1e-6)
    t = [exact.yang_mills_su2_complex(10, 1j, -1j, -2j * np.exp(0.6j), 2j * np.exp(-0.6j), p) for p in (60, 80)]
    assert np.allclose(t[0], t[1], atol=2e-4)


@pytest.mark.parametrize("model", [
    ComplexYangMills(3, 4, coupling=0.5 + 1j, mass2=[1j, 1, 2, 0.3], myers=0.7 + 0.2j),
    ComplexYangMills(3, 4, fermions=True),
    ComplexPolarizedIKKT(3, 4.0),
])
def test_drift_is_the_holomorphic_derivative(model):
    rng = np.random.default_rng(0)
    N, D = model.N, model.D
    X, d = (mm._linalg.traceless(0.4 * cplx(rng, (1, D, N, N))) for _ in range(2))
    one = np.eye(N, dtype=complex)[None, None]

    def S(X):
        F4, F3, F2 = model._parts(X)
        s = N * np.einsum("caij,caji->", X, F4 / 4 + F3 / 3 + F2 / 2)
        if model.fermion:
            sign, log = np.linalg.slogdet(model.fermion.dense(X[:, None], one))
            s = s - (log[0] + np.log(sign[0])) / 2
        return s

    h = 1e-5
    want = np.einsum("caij,caji->", model.drift({"X": X})["X"], d)
    assert (S(X + h * d) - S(X - h * d)) / (2 * h) == pytest.approx(want, rel=1e-6)


def test_agrees_with_the_real_models():
    m, c = mm.PolarizedIKKT(3, 4.0, fermions="exact"), ComplexPolarizedIKKT(3, 4.0)
    X = mm._linalg.random_hermitian(mm._linalg.NumpyBackend(0), (2, 10), 3) / 2
    # the drift is the force plus an imaginary part from the phase of the Pfaffian
    F, G = m.action_and_force({"X": X})[1]["X"], c.drift({"X": X})["X"]
    assert np.allclose(mm._linalg.traceless(F), mm._linalg.traceless(mm._linalg.herm(G)))
    assert np.allclose(m.observables({"X": X})["dlogZ"], c.observables({"X": X})["dlogZ"].real)


def test_group_correction_and_error_estimate():
    m = ComplexGrossWitten(3, 2.0, 2.0)
    s = mm.langevin(m, 20, 300, warmup=5, step=0.05, interval=0.5, seed=1, cooling=0)
    assert off(s["trU"], m.exact()["trU"]) < 4 and s["trU"].real.error < 0.003


@pytest.mark.parametrize("model, kw", [
    (ComplexGrossWitten(3, 3 + 0.5j, 2.5), dict(time=20, step=0.02)),
    (ComplexYangMills(2, 5, coupling=np.exp(0.5j), mass2=1.0), dict(time=12, step=0.02)),
    (LorentzianYangMills(2, 5, gamma=4.0, eps=1.2), dict(time=12, step=0.02)),  # eps = 0.8 has a heavy drift tail
])
def test_complex_action(model, kw):
    s = mm.langevin(model, chains=200, warmup=5, interval=0.5, seed=2, **kw)
    ex = model.exact()
    if "trX2" not in ex:
        ex["trX2"] = sum(exact.yang_mills_su2_complex(5, np.exp(0.5j), np.exp(0.5j), 1.0, 1.0))
    for k in ("trU", "trX2"):
        if k in s.data:
            assert off(s[k], ex[k]) < 4, (str(s[k]), ex[k])
    assert not any("cannot be trusted" in p for p in s.problems())


def test_wrong_convergence_is_reported():
    m = ComplexGrossWitten(3, 1 + 0.5j, 0.8 + 0.1j)
    s = mm.langevin(m, 60, 32, step=0.02, interval=0.2, seed=2)
    assert off(s["trU"], m.exact()["trU"]) > 3
    assert any("cannot be trusted" in p for p in s.problems())


def test_drift_tail_test_on_known_distributions():
    rng = np.random.default_rng(3)
    make = lambda u: LangevinSamples(None, {}, u, u, 0.01, 0.1, 0.01, {})
    p, s = make(rng.random((4000, 5)) ** (-1 / 3)).drift_tail()
    assert p == pytest.approx(3, abs=0.4) and s < -2
    assert make(1 + rng.exponential(size=(4000, 5))).drift_tail()[1] > 2


def test_gauge_cooling():
    rng = np.random.default_rng(1)
    m = ComplexYangMills(3, 4, mass2=1.0)
    X = mm._linalg.random_hermitian(mm._linalg.NumpyBackend(0), (2, 4), 3)
    g = _expi(0.3 * cplx(rng, (2, 1, 3, 3)))
    state = {"X": g @ X @ np.linalg.inv(g)}
    obs, before = m.observables(state)["action"], _imaginary_norm(m, state)
    state = _cool(m, state, 3000)
    assert np.allclose(m.observables(state)["action"], obs)
    assert (_imaginary_norm(m, state) < 1e-3 * before).all()


def test_continuation():
    m = ComplexGrossWitten(2, 1.5, 1.5)
    a = mm.langevin(m, 4, 2, warmup=0, seed=1)
    b = mm.langevin(m, 2, 2, warmup=0, seed=1)
    c = mm.langevin(m, 2, start=b)
    assert np.allclose(a.data["trU"][20:], c.data["trU"])


def test_exact_values_are_right_or_refused():
    for N, lam in ((16, 0.5), (32, 3.0), (20, 0.05)):
        assert exact.gross_witten_complex(N, 2 / lam, 2 / lam)["trU"] == pytest.approx(exact.gross_witten(N, lam))
    assert exact.gross_witten_complex(3, 0, 0.7) == {"trU": 0.35, "trUinv": 0}
    assert exact.gross_witten_complex(3, 1e-7, 0.7)["trU"] == pytest.approx(0.35, abs=1e-6)
    with pytest.raises(ValueError):
        exact.gross_witten_complex(40, 4 + 1j, 4)
    with pytest.raises(ValueError):
        exact.yang_mills_su2_complex(7, 1, 1, 0.001, 0.001)
    assert "trX2" not in mm.LorentzianYangMills(2).exact()


def test_divergent_integrals_are_refused():
    for kw in (dict(N=2, D=4, mass2=-1), dict(N=2, D=5), dict(N=3, D=4, coupling=-1, mass2=1)):
        with pytest.raises(ValueError):
            ComplexYangMills(**kw)
