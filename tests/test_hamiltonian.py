import shutil

import numpy as np
import pytest

import matrixmc as mm
from matrixmc.hamiltonian import structure_constants


def test_structure_constants():
    for N in (2, 3):
        t, f = structure_constants(N)
        assert np.allclose(np.einsum("aij,bji->ab", t, t), np.eye(N**2 - 1))
        assert np.allclose(np.einsum("aij,bjk->abik", t, t) - np.einsum("bij,ajk->abik", t, t), 1j * np.einsum("abc,cik->abik", f, t))


@pytest.mark.parametrize("lam, e0", [(0.2, 3.134), (0.5, 3.297), (1.0, 3.516), (2.0, 3.854)])
def test_su2_two_matrices_published(lam, e0):
    """Ground states of arXiv:2108.02942 (mass 1, 't Hooft coupling lam), in our units."""
    u = lam ** (1 / 3)
    a, b = (mm.lowest_states(2, 2, mass2=u**-2, cutoff=c) for c in (6, 10))
    assert b.energy[0] * u == pytest.approx(e0, abs=6e-4)
    assert (b.energy <= a.energy + 1e-9).all()  # variational


def test_free_oscillators():
    """Singlets of three commuting-coupling-free matrices: one matrix gives E = zero point, +2 for Tr X^2, +3 for Tr X^3 (N = 3)."""
    s = mm.lowest_states(3, 1, mass2=1.0, cutoff=6, levels=4, omega=0.9)
    assert np.allclose(s.energy - 4, [0, 2, 3, 4], atol=2e-2)
    s = mm.lowest_states(3, 1, mass2=1.0, cutoff=5, levels=3, omega=1.0)
    assert np.allclose(s.energy - 4, [0, 2, 3]) and s.trX2[0] == pytest.approx(8 / 2 / 9)


def test_myers_term_and_monte_carlo():
    """Low temperature Monte Carlo with a cubic term against the Hamiltonian."""
    kw = dict(mass2=1.5, myers=1.2)
    a, b = (mm.lowest_states(2, 3, cutoff=c, levels=8, **kw) for c in (7, 9))
    assert a.energy[0] == pytest.approx(b.energy[0], abs=3e-3)
    assert mm.lowest_states(2, 3, mass2=1.5, cutoff=9).energy[0] - b.energy[0] > 0.02
    T, e = 0.4, []
    for sites in (8, 16):
        s = mm.sample(mm.GaugedQM(2, D=3, T=T, sites=sites, **kw), n=1500, chains=24, warmup=200, seed=sites,
                      backend="c" if shutil.which("cc") else "numpy")["energy"]
        e.append((s.value, s.error))
    value, error = (4 * e[1][0] - e[0][0]) / 3, np.hypot(4 * e[1][1], e[0][1]) / 3  # a^2 errors removed
    assert abs(value - b.thermal_energy(T) / 4) < 4 * error + 0.01


def test_supersymmetric_ground_state_has_zero_energy():
    a, b = (mm.lowest_states(2, 2, mass2=1.0, cutoff=c, fermions=True, levels=4) for c in (5, 8))
    assert 0 <= b.energy[0] < a.energy[0] and b.energy[0] < 1e-3
    assert b.energy[1] > 1


@pytest.mark.parametrize("kw", [dict(cutoff=4, levels=6), dict(mass2=1.0, cutoff=4, levels=4), dict(mass2=1.5, myers=1.2, cutoff=4, levels=5)])
def test_degenerate_levels_are_complete(kw):
    """Against dense diagonalisation of the same matrix: a single Lanczos run misses members of the spin-2 multiplet."""
    from matrixmc import hamiltonian

    seen, solve = {}, hamiltonian._lowest
    try:
        hamiltonian._lowest = lambda A, k, rng: seen.update(e=np.linalg.eigvalsh(A.toarray())[:k]) or solve(A, k, rng)
        s = mm.lowest_states(2, 3, **kw)
    finally:
        hamiltonian._lowest = solve
    assert np.allclose(s.energy, seen["e"], atol=1e-9) and s.casimir.max() < 1e-12


def test_bad_input():
    for kw in (dict(mass2=-1.0), dict(omega=-1.0), dict(cutoff=60), dict(mass2=np.nan)):
        with pytest.raises(ValueError):
            mm.lowest_states(2, 2, **kw)
    with pytest.raises(ValueError, match="gauge invariant"):
        mm.lowest_states(2, 1, mass2=1.0, cutoff=3)
