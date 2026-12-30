"""Lattice gauge theory with reduced directions, and the fuzzy onion."""
import numpy as np
import pytest

import matrixmc as mm
from matrixmc._linalg import NumpyBackend, expi
from matrixmc.hmc import initial_state, random_momenta
from matrixmc.onion import polarization_tensors


def check_force(m, seed=0):
    b = NumpyBackend(seed)
    st, P = initial_state(m, 2, b, "hot"), random_momenta(m, 2, b)
    F = m.action_and_force(st)[1]
    eps = 1e-5

    def moved(e):
        return m.action({k: st[k] + e * P[k] if isinstance(f, mm.Hermitian) else expi(e * P[k]) @ st[k] for k, f in m.fields.items()})

    want = sum(np.einsum("...ij,...ji->...", F[k], P[k]).real.reshape(2, -1).sum(1) for k in P)
    np.testing.assert_allclose((moved(eps) - moved(-eps)) / (2 * eps), want, rtol=1e-6)


@pytest.mark.parametrize("m", [
    mm.LatticeGauge(3, (3, 2, 1), 1.3, twist=1),
    mm.LatticeGauge(2, (2, 1, 1, 3), 2.0),
    mm.LatticeGauge(3, (4, 2), [[0, 0.7], [0.7, 0]]),
    mm.FuzzyOnion(5, a=0.7, b=-2.0, c=1.5, spacing=0.8),
])
def test_force(m):
    check_force(m)


def test_all_directions_reduced_is_eguchi_kawai():
    m, ek = mm.LatticeGauge(4, (1, 1, 1), 0.8, twist=1), mm.EguchiKawai(4, 3, 0.8, twist=1)
    st = initial_state(m, 2, NumpyBackend(1), "hot")
    S, F = m.action_and_force(st)
    S0, F0 = ek.action_and_force({"U": st["U"][:, 0, 0, 0]})
    np.testing.assert_allclose(S, S0)
    np.testing.assert_allclose(F["U"][:, 0, 0, 0], F0["U"], atol=1e-12)


def test_gauge_invariance():
    m = mm.LatticeGauge(3, (3, 1, 2), 1.0, twist=1)
    b = NumpyBackend(2)
    U = initial_state(m, 1, b, "hot")["U"]
    g = mm._linalg.random_unitary(b, (1, 3, 1, 2), 3)
    V = np.stack([g @ U[..., a, :, :] @ mm.dag(np.roll(g, -1, 1 + a)) for a in range(3)], -3)
    for (k, a), c in zip(m.observables({"U": U}).items(), m.observables({"U": V}).values()):
        np.testing.assert_allclose(a, c, err_msg=k)


@pytest.mark.parametrize("shape, twist", [((1, 1), 0), ((1, 1), 1), ((3, 1), 0), ((3, 1), 1), ((3, 2), 0)])
def test_two_dimensional_su2(shape, twist):
    m = mm.LatticeGauge(2, shape, 4.0, twist=twist)
    if shape == (1, 1):
        assert m.exact()["plaquette"] == pytest.approx(mm.exact.eguchi_kawai_su2(4.0, twist), abs=1e-12)
    s = mm.sample(m, n=1500, chains=16, seed=3)
    assert abs(s["plaquette"].pull(m.exact()["plaquette"])) < 4
    assert s["plaquette"].error < 0.01


def test_planes_with_a_twist_are_not_alike():
    assert "plaquette_13" in mm.LatticeGauge(3, (1, 1, 1, 1), 1.0, twist=1).observables({"U": np.eye(3)[None, None, None, None, None, None] + np.zeros((1, 1, 1, 1, 1, 4, 3, 3), complex)})


def test_bad_lattices():
    for shape, lam in [((4,), 1.0), ((2.5, 2), 1.0), ((4, 0), 1.0), ((2, 2), -1.0), ((2, 2), [[0, 1], [2, 0]])]:
        with pytest.raises(ValueError):
            mm.LatticeGauge(3, shape, lam)


@pytest.mark.parametrize("N", [2, 5, 80])
def test_polarization_tensors(N):
    L = mm.spin_matrices(N)
    tensors = polarization_tensors(N)
    for m in (range(N) if N < 10 else (0, 1, 40)):
        T, up = np.zeros((N - m, N, N)), np.zeros((N - m - 1, N, N))
        i = np.arange(N - m)
        T[:, i, i + m] = tensors[m]
        KT = sum(mm.comm(l, mm.comm(l, T)) for l in L)
        l = np.arange(m, N)[:, None, None]
        np.testing.assert_allclose(KT, l * (l + 1) * T, atol=1e-10 * N**2)
        if m + 1 < N:
            up[:, i[:-1], i[:-1] + m + 1] = tensors[m + 1]
            low = -mm.comm(L[0] - 1j * L[1], up)
            np.testing.assert_allclose(low, np.sqrt(l[1:] * (l[1:] + 1) - m * (m + 1)) * T[1:], atol=1e-9 * N)


def test_fuzzy_onion_laplacian():
    """Fields that depend on the radius only: K is the Laplace operator of a ball on a radial lattice."""
    M, h = 12, 0.3
    m = mm.FuzzyOnion(M, a=1.0, spacing=h)
    r = h * np.arange(1, M + 1)
    f = np.sin(np.pi * r / (h * (M + 1))) / r
    st = {f"X{k}": f[k - 1] * np.eye(k)[None] + 0j for k in range(1, M + 1)}
    norm = (4 * np.pi * h * r**2 * f**2).sum()
    np.testing.assert_allclose(m.action(st) / norm, 4 / h**2 * np.sin(np.pi / (2 * (M + 1))) ** 2, rtol=1e-12)
    # the field z, with l = 1, has K z = 0 inside
    R = np.arange(1, M + 1)
    z = {f"X{k}": mm.spin_matrices(k)[2][None] * 2 * h * k / max(k**2 - 1, 1) ** 0.5 for k in R}
    F = m.action_and_force(z)[1]
    inside = [abs(F[f"X{k}"]).max() for k in range(3, M)]  # the layer N = 1 has no l = 1, which the layer 2 feels
    assert max(inside) < 1e-9 * abs(F[f"X{M}"]).max()


def test_fuzzy_onion_runs():
    free = mm.FuzzyOnion(4, a=1.0, b=0.5)
    s = mm.sample(free, n=2000, chains=8, seed=1)
    for k, v in free.exact().items():
        assert abs(s[k].pull(v)) < 4, k
    s = mm.sample(mm.FuzzyOnion(4, a=1.0, b=-3.0, c=1.0), n=1000, chains=8, seed=2)
    assert abs(s["virial"].pull(1.0)) < 4
    with pytest.raises(ValueError, match="diverges"):
        mm.FuzzyOnion(4, a=1.0, b=-3.0)


def test_torch_agrees():
    pytest.importorskip("torch")
    for m in (mm.LatticeGauge(3, (2, 1, 3), 1.0), mm.FuzzyOnion(4, b=-1.0, c=1.0)):
        a = initial_state(m, 2, NumpyBackend(1), "hot")
        import torch

        t = {k: torch.as_tensor(v) for k, v in a.items()}
        (S, F), (St, Ft) = m.action_and_force(a), m.action_and_force(t)
        np.testing.assert_allclose(S, St.numpy())
        for k in F:
            np.testing.assert_allclose(F[k], Ft[k].numpy(), atol=1e-10)
        for k, v in m.observables(a).items():
            np.testing.assert_allclose(v, m.observables(t)[k].numpy(), err_msg=k)


def test_fields_of_different_sizes():
    m = mm.FuzzyOnion(3, b=1.0)
    with pytest.raises(ValueError, match="size"):
        mm.langevin(m, time=1)
