import shutil
import subprocess

import numpy as np
import pytest

import matrixmc as mm
from matrixmc import native
from matrixmc._linalg import NumpyBackend
from matrixmc.hmc import initial_state, integrate, random_momenta

pytestmark = pytest.mark.skipif(not any(map(shutil.which, ("cc", "gcc", "clang"))), reason="no C compiler")

MODELS = [
    mm.YangMills(5, 4, mass2=[1, 1, 1, 0.5], myers=1.3),
    mm.YangMills(3, 10),
    mm.BFSS(4, T=1.0, sites=5),
    mm.BFSS(2, T=1.0, sites=11),
    mm.GaugedQM(3, D=3, T=0.7, sites=4, kinetic="forward2", mass2=0.3),
    mm.BMN(4, 1.5, T=1.0, sites=6),
    mm.GaugedQM(4, D=1, sites=4, mass2=1.0, gauged=False),
]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("chains", [1, 9])
def test_same_trajectory_as_numpy(model, chains):
    xp = NumpyBackend(1)
    start = initial_state(model, chains, xp, "hot")
    P = random_momenta(model, chains, xp)
    a, b = integrate(model, start, P, 0.05, 7), native.integrate(model, start, P, 0.05, 7)
    for i in (0, 1, 3):
        for k in model.fields:
            assert np.allclose(a[i][k], b[i][k], rtol=0, atol=1e-10 * abs(a[i][k]).max())
    assert np.allclose(a[2], b[2], rtol=1e-11)


def test_same_chain_and_continuation():
    m = mm.BFSS(2, T=2.0, sites=4)
    a, b = (mm.sample(m, n=20, chains=3, warmup=10, seed=3, backend=k) for k in ("numpy", "c"))
    assert np.allclose(a.data["energy"], b.data["energy"], rtol=1e-6)
    assert np.allclose(mm.sample(m, n=5, start=a).data["trX2"], mm.sample(m, n=5, start=b).data["trX2"], rtol=1e-6)


def test_unsupported_models_are_refused():
    for m in (mm.OneMatrix(3), mm.GaugedQM(3, D=2, mass2=1.0, commutator=False), mm.SuperYangMills(2, 4, fermions="exact")):
        with pytest.raises(ValueError, match="supports"):
            mm.sample(m, n=4, backend="c")


@pytest.mark.parametrize("example, compiler", [("bfss.c", "cc"), ("bfss.f90", "gfortran")])
def test_c_and_fortran_programs(example, compiler, tmp_path):
    """The stand-alone Monte Carlo of the C library, called from C and from Fortran, against the Python package."""
    import pathlib

    if not shutil.which(compiler) or not shutil.which("cc"):
        pytest.skip(f"no {compiler}")
    src, here = native.source(), pathlib.Path(__file__).parent.parent / "examples" / "native"
    subprocess.run(["cc", *[f for f in native.FLAGS if f not in ("-shared", "-fPIC")], "-c", str(src / "matrixmc.c"), "-o", "m.o"],
                   cwd=tmp_path, check=True)
    extra = [str(src / "matrixmc.f90")] if compiler == "gfortran" else ["-std=c99", f"-I{src}"]
    subprocess.run([compiler, *extra, str(here / example), "m.o", "-o", "run", "-lm"], cwd=tmp_path, check=True)
    out = subprocess.run(["./run"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.splitlines()
    s = mm.sample(mm.BFSS(4, T=1.0, sites=8), n=500, chains=8, seed=2, backend="c")
    for line in out[1:]:
        name, value, _, error = line.split()
        assert abs(float(value) - s[name].value) < 4.5 * np.hypot(float(error), s[name].error)


def test_library_cache(tmp_path, monkeypatch):
    """A damaged file is replaced, a relative directory works, and denormal numbers survive loading the library."""
    import subprocess
    import sys

    script = """
import os, pathlib, numpy as np, matrixmc.native as n
x = np.array([1e-310])
n.library()
assert (x * 0.5)[0] > 0
f, = pathlib.Path("cache").glob("*.so")
f.unlink(); f.write_bytes(b"")
n.library.cache_clear()
n.library()
assert [p.name for p in pathlib.Path("cache").iterdir()] == [f.name]
"""
    import os
    import pathlib

    env = {**os.environ, "MATRIXMC_CACHE": "cache", "PYTHONPATH": str(pathlib.Path(mm.__file__).parents[1])}
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, check=True)


def test_no_steps():
    m = mm.GaugedQM(2, D=2, T=1.0, sites=4, mass2=1.0)
    xp = mm._linalg.NumpyBackend(0)
    state = mm.hmc.initial_state(m, 2, xp, "hot")
    P = mm.hmc.random_momenta(m, 2, xp)
    new, Q, S, F = mm.native.integrate(m, state, P, 0.1, 0)
    assert all(np.array_equal(P[k], Q[k]) for k in P) and np.allclose(S, m.action_and_force(state)[0])


FERMIONS = {
    "BFSS": lambda: mm.SuperQM(3, D=9, T=1.0, sites=9, kinetic="forward2", mass2=1.0),
    "three matrices": lambda: mm.SuperQM(2, D=3, T=1.0, sites=4, mass2=1.0),
    "BMN": lambda: mm.BMN(2, 2.0, T=1.0, sites=4, fermions="rational"),
    "super Yang-Mills": lambda: mm.SuperYangMills(3, D=4),
    "polarized IKKT": lambda: mm.PolarizedIKKT(3, omega=4.0),
    "Eguchi-Kawai": lambda: mm.AdjointEguchiKawai(3, D=4, lam=0.4, kappa=0.12),
    "Eguchi-Kawai, 3/2 flavors": lambda: mm.AdjointEguchiKawai(4, D=2, lam=0.4, kappa=0.12, flavors=1.5),
}


@pytest.mark.parametrize("name", FERMIONS)
@pytest.mark.parametrize("chains", [2, 10])  # fewer and more than fit into one register
def test_fermion_action_and_force(name, chains):
    from matrixmc._linalg import NumpyBackend
    from matrixmc.hmc import initial_state

    if chains == 10 and name in ("BFSS", "BMN"):
        pytest.skip("a time lattice puts its sites into the registers, not the chains")
    m = FERMIONS[name]()
    m.pseudo.force_tol = 1e-9
    state = initial_state(m, chains, NumpyBackend(1), "hot")
    out = []
    for native in (False, True):
        m.pseudo.native = native
        m.refresh(state, NumpyBackend(2))
        out.append({"phi": m.pseudo.phi, "action": m.action(state), **m.slow_force(state)})
    for k, a in out[0].items():
        assert abs(out[1][k] - a).max() < 1e-7 * abs(a).max(), k
    m.pseudo.single, m.pseudo.force_tol = True, 1e-5
    for k, f in m.slow_force(state).items():
        assert abs(out[0][k] - f).max() < 1e-2 * abs(out[0][k]).max(), k  # a coarser force


@pytest.mark.parametrize("name", ["three matrices", "BMN", "polarized IKKT", "Eguchi-Kawai"])
def test_fermion_trajectories(name):
    a, b = (mm.sample(FERMIONS[name](), n=4, chains=2, warmup=0, step_size=0.1, seed=3, start="hot", backend=k) for k in ("numpy", "c"))
    for k in a:
        assert abs(a.data[k] - b.data[k]).max() < 1e-5 * (1 + abs(a.data[k]).max()), k


def test_fermion_solver_without_a_solution():
    from matrixmc import native

    m = mm.SuperYangMills(2, D=4)
    rng = np.random.default_rng(0)
    X = mm._linalg.random_hermitian(mm._linalg.NumpyBackend(0), (3, 4), 2)
    X[1] = np.nan
    v = rng.normal(size=(3, 1, m.fermion.n, 2, 2)) + 0j
    x, status = native.solve(m.fermion, X[:, None], None, v, np.array([1.0, 0.1]), 1e-10, 500)
    assert status[1] == -2 and np.isnan(x[1]).all()
    assert (status[[0, 2]] > 0).all() and np.isfinite(x[[0, 2]]).all()
    x, status = native.solve(m.fermion, X[:, None], None, v, np.array([1e-6]), 1e-12, 1)
    assert status[0] == -1 and np.isnan(x[0]).all()


def test_small_right_hand_sides_in_single_precision():
    m = mm.SuperYangMills(3, D=4)
    b = NumpyBackend(0)
    X = initial_state(m, 2, b, "hot")["X"][:, None]
    v = b.normal((2, 1, m.fermion.n, 3, 3)) + 0j
    x, _ = native.solve(m.fermion, X, None, v, np.array([0.1]), 1e-5, 1000, True)
    y, _ = native.solve(m.fermion, X, None, 1e-30 * v, np.array([0.1]), 1e-5, 1000, True)
    np.testing.assert_allclose(1e30 * y, x, atol=1e-3 * abs(x).max())


def test_fermions_from_fortran(tmp_path):
    """The solver called with ordinary Fortran matrices, as the comment in matrixmc.f90 says. The program prints the residual."""
    import pathlib

    if not shutil.which("gfortran") or not shutil.which("cc"):
        pytest.skip("no gfortran")
    src = native.source()
    subprocess.run(["cc", "-std=c99", "-O1", "-c", str(src / "matrixmc.c"), "-o", "m.o"], cwd=tmp_path, check=True)
    program = pathlib.Path(__file__).with_name("fermion.f90")
    subprocess.run(["gfortran", str(src / "matrixmc.f90"), str(program), "m.o", "-o", "run", "-lm"], cwd=tmp_path, check=True)
    out = subprocess.run(["./run"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.split()
    assert out[0] == "0" and int(out[1]) > 0 and float(out[2]) < 1e-10
