import numpy as np
import pytest

import matrixmc as mm
from matrixmc.rational import multishift_cg, rational_power


@pytest.mark.parametrize("p", [-0.25, 0.125])
@pytest.mark.parametrize("kappa", [1e3, 1e6])
def test_rational_power(p, kappa):
    c0, c, b, err = rational_power(p, kappa, 1e-7)
    x = np.geomspace(1 / kappa, 1, 777)
    assert abs((c0 + (c / (x[:, None] + b)).sum(1)) / x**p - 1).max() < 1.2e-7
    assert (b > 0).all() and len(b) < 25


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_multishift_cg(backend):
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 40, 40)) + 1j * rng.normal(size=(3, 40, 40))
    A = A @ A.conj().swapaxes(1, 2) / 40 + 0.01 * np.eye(40)
    v = rng.normal(size=(3, 40)) + 1j * rng.normal(size=(3, 40))
    b = [0.5, 1e-3, 3.0, 0.02]
    if backend == "torch":
        torch = pytest.importorskip("torch")
        At = torch.tensor(A)
        x, _ = multishift_cg(lambda y: (At @ y[..., None])[..., 0], torch.tensor(v), b, tol=1e-11)
        x = x.numpy()
    else:
        x, _ = multishift_cg(lambda y: (A @ y[..., None])[..., 0], v, b, tol=1e-11)
    for k, s in enumerate(b):
        assert np.allclose((A @ x[:, k, :, None])[..., 0] + s * x[:, k], v, atol=1e-8)


def test_unconverged_chain_becomes_nan():
    A = np.array([np.diag(np.geomspace(1e-9, 1, 60)), np.eye(60)]) + 0j
    v = np.ones((2, 60)) + 0j
    x, _ = multishift_cg(lambda y: (A @ y[..., None])[..., 0], v, [1e-12, 1.0], tol=1e-11, max_iter=20, strict=False)
    assert np.isnan(x[0]).all() and np.allclose(x[1, 0], 1)
    with pytest.raises(RuntimeError):
        multishift_cg(lambda y: (A @ y[..., None])[..., 0], v, [1e-12, 1.0], tol=1e-11, max_iter=20)


@pytest.mark.parametrize("kind", ["numpy", "torch"])
def test_a_diverged_chain_does_not_disturb_the_others(kind):
    if kind == "torch":
        pytest.importorskip("torch")
    from matrixmc.hmc import _backend
    from matrixmc._linalg import to_numpy
    from matrixmc.rational import multishift_cg

    xp = _backend(kind, 0, "cpu")
    a = np.random.default_rng(0).normal(size=(3, 12, 12))
    a = a @ a.swapaxes(1, 2) + np.eye(12) + 0j
    rhs = xp.asarray(np.random.default_rng(1).normal(size=(3, 12, 1)) + 0j)
    broken = a.copy()
    broken[0] = np.nan
    good, bad = (to_numpy(multishift_cg(lambda v, m=xp.asarray(m): m @ v, rhs, [0.0, 1.0])[0]) for m in (a, broken))
    assert np.isnan(bad[0]).all() and np.allclose(bad[1:], good[1:], rtol=1e-8)
    assert np.allclose(np.linalg.solve(a, to_numpy(rhs)), good[:, 0], rtol=1e-8)
    h = np.zeros((2, 3, 3), complex)
    h[0], h[1] = np.nan, np.diag([1, 2, 3])
    e = to_numpy(mm._linalg.expi(xp.asarray(h)))
    assert np.isnan(e[0]).all() and np.allclose(e[1], np.diag(np.exp(1j * np.array([1, 2, 3]))))
