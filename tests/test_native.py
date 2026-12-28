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
    for m in (mm.OneMatrix(3), mm.GaugedQM(3, D=2, mass2=1.0, commutator=False), mm.SuperYangMills(2, 4)):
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
