"""Molecular dynamics in C for ``sample(model, backend="c")``.

The C source is part of the package and is compiled on first use with the system compiler (environment variable CC,
otherwise cc or gcc) into the user's cache directory (or MATRIXMC_CACHE). C and Fortran programs can use the same source:
``matrixmc.h``, ``matrixmc.c`` and ``matrixmc.f90`` in the directory :func:`source`.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import pathlib
import platform
import shlex
import shutil
import subprocess
import tempfile

import numpy as np

FLAGS = ["-std=c99", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-fopenmp-simd", "-fPIC"]


class _Model(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int32) for k in ("N", "D", "sites", "gauged", "traceless")] \
        + [(k, ctypes.c_double) for k in ("a", "g0", "g1", "g2", "myers", "scale_x", "scale_u")] \
        + [("mass2", ctypes.POINTER(ctypes.c_double))]


class _Fermion(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int32) for k in ("kind", "N", "D", "n", "sites")] + [("a", ctypes.c_double), ("c", ctypes.c_double * 3)] \
        + [(k, ctypes.POINTER(ctypes.c_double)) for k in ("gamma", "mass", "A", "sign")]


POINT, TIME, WILSON, MAX_SHIFTS = 0, 1, 2, 32


def source() -> pathlib.Path:
    """The directory with the C and Fortran source files."""
    return pathlib.Path(__file__).parent


def _cpu():
    try:
        with open("/proc/cpuinfo") as f:
            return next((line for line in f if line.startswith(("flags", "Features"))), "")
    except OSError:
        return platform.processor()


@functools.lru_cache(maxsize=1)
def library():
    """The compiled library as a :class:`ctypes.CDLL`. Compiles it if necessary."""
    cc = shlex.split(os.environ.get("CC", "")) or [next((c for c in ("cc", "gcc", "clang") if shutil.which(c)), "")]
    if not cc[0]:
        raise RuntimeError('backend="c" needs a C compiler; none of cc, gcc, clang was found. Set the environment variable CC.')
    code = b"".join((source() / f).read_bytes() for f in ("matrixmc.h", "matrixmc.c", "fermion.inc"))
    key = hashlib.sha256(code + " ".join(cc + FLAGS + [platform.machine(), _cpu()]).encode()).hexdigest()[:16]
    cache = pathlib.Path(os.environ.get("MATRIXMC_CACHE") or pathlib.Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache") / "matrixmc")
    path = cache.expanduser().resolve() / f"matrixmc-{key}.so"
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:  # missing or damaged
        _compile(cc, path)
        lib = ctypes.CDLL(str(path))
    d = ctypes.POINTER(ctypes.c_double)
    lib.mmc_integrate_chains.argtypes = [ctypes.POINTER(_Model), ctypes.c_int32, d, d, d, d, ctypes.c_double, ctypes.c_int32, d, d, d]
    lib.mmc_integrate_chains.restype = None
    f, n, i = ctypes.POINTER(_Fermion), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)
    lib.mmc_fermion_solve.argtypes = [f, n, d, d, d, n, d, ctypes.c_double, n, n, d, i]
    lib.mmc_fermion_force.argtypes = [f, n, d, d, n, d, d, n, d, d]
    return lib


def _compile(cc, path):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.mkdtemp(dir=path.parent)
    except OSError as e:
        raise RuntimeError(f"cannot write to {path.parent}: {e.strerror}. Set the environment variable MATRIXMC_CACHE to another directory.") from e
    try:
        for openmp in (["-fopenmp"], []):  # some compilers come without OpenMP
            # linked without -ffast-math, with which gcc would switch off denormal numbers in the whole Python process
            for args in ([*FLAGS, "-c", str(source() / "matrixmc.c"), "-o", f"{tmp}/a.o"], ["-shared", f"{tmp}/a.o", "-o", f"{tmp}/a.so", "-lm"]):
                try:
                    done = subprocess.run([*cc, *openmp, *args], capture_output=True, text=True)
                except OSError as e:
                    raise RuntimeError(f"cannot run the C compiler {cc[0]!r}: {e.strerror}. Set the environment variable CC.") from e
                if done.returncode:
                    break
            else:
                os.replace(f"{tmp}/a.so", path)
                return
        raise RuntimeError(f"compiling matrixmc.c failed:\n{done.stderr}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def supports(model):
    from ..models import AdjointEguchiKawai, GaugedQM, PolarizedIKKT, SuperQM, SuperYangMills, YangMills

    if getattr(model, "words", None) or not getattr(model, "commutator", True):
        return False
    if type(model) in (SuperQM, SuperYangMills, PolarizedIKKT, AdjointEguchiKawai):
        return model.pseudo is not None
    return type(model) in (YangMills, GaugedQM)


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if a is not None else None


def _array(a, dtype=complex):
    return np.ascontiguousarray(a, dtype=dtype)


def _operator(op, N):
    """The C description of a fermion operator, and the arrays that it points to."""
    from ..fermions import PointFermion, WilsonFermion

    kind = WILSON if isinstance(op, WilsonFermion) else POINT if isinstance(op, PointFermion) else TIME
    gamma = _array(op.gamma)
    mass = _array(op.mass * op.G3) if op.mass else None
    A, sign = (_array(op.A, float), _array(op.sign, float)) if kind == TIME else (None, None)
    a, c = (op.kappa, (0, 0, 0)) if kind == WILSON else (op.a, op.c)
    keep = gamma, mass, A, sign
    return _Fermion(kind, N, op.D, op.n, op.sites if kind == TIME else 1, a, (ctypes.c_double * 3)(*c), *map(_ptr, keep)), keep


def solve(op, X, U, rhs, shifts, tol, max_iter, single=False):
    """:func:`matrixmc.rational.multishift_cg` for K = M^+ M in C. Returns the solutions and the iterations of each chain,
    -1 where ``max_iter`` were not enough and -2 where the fields are not finite; there the solutions are NaN."""
    f, keep = _operator(op, rhs.shape[-1])
    X = None if f.kind == WILSON else _array(X)
    U = None if f.kind == POINT else _array(U)
    chains = len(rhs)
    if f.kind == WILSON and op.sites > 1:  # independent fields on the same links
        U = np.repeat(U, op.sites, 0)
        chains *= op.sites
    order = np.argsort(shifts)
    b, rhs = _array(np.asarray(shifts)[order], float), _array(rhs)
    if len(b) > MAX_SHIFTS:
        raise ValueError(f"at most {MAX_SHIFTS} shifts")
    x = np.empty((chains, len(b), f.sites, *rhs.shape[2:]), dtype=complex)
    status = np.empty(chains, dtype=np.int32)
    if library().mmc_fermion_solve(ctypes.byref(f), chains, _ptr(X), _ptr(U), _ptr(rhs), len(b), _ptr(b), tol, max_iter, single, _ptr(x),
                                   status.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))):
        raise MemoryError("not enough memory for the fermion solver")
    x[status < 0] = np.nan
    if chains > len(rhs):
        x = x.reshape(len(rhs), op.sites, len(b), *rhs.shape[2:]).swapaxes(1, 2)
        status = status.reshape(len(rhs), op.sites)
        status = np.where((status < 0).any(1), status.min(1), status.max(1))
    return x[:, np.argsort(order)], status


def fermion_force(op, X, U, c, x, single=False):
    """The sum over k of c_k ``op.force(M x_k, x_k)`` in C, for ``x`` of shape (chains, k, sites, spinor, N, N)."""
    f, keep = _operator(op, x.shape[-1])
    X, x, c = _array(X), _array(x), _array(c, float)
    FX = np.empty_like(X)
    U, FU = (_array(U), np.empty_like(U)) if f.kind == TIME else (None, 0 * U)
    if library().mmc_fermion_force(ctypes.byref(f), len(X), _ptr(X), _ptr(U), len(c), _ptr(c), _ptr(x), single, _ptr(FX),
                                   _ptr(FU) if f.kind == TIME else None):
        raise MemoryError("not enough memory for the fermion force")
    return FX, FU


def integrate(model, state, P, eps, steps):
    """The Omelyan integrator of :func:`matrixmc.hmc.integrate` in C: new state, momenta, action, force."""
    from ..models import KINETIC

    sites = getattr(model, "sites", 0)
    links = "U" in model.fields
    g = KINETIC[model.kinetic] if sites else (0.0, 0.0, 0.0)
    mass2 = np.ascontiguousarray(model.V.mass2, dtype=float)
    m = _Model(model.N, model.D, sites, links, model.fields["X"].traceless, model.a if sites else 1.0, *g, model.V.myers,
               model.fields["X"].scale, model.fields["U"].scale if links else 0.0, _ptr(mass2))
    copy = lambda d: {k: np.array(d[k], dtype=complex, order="C") for k in model.fields}
    new, P = copy(state), copy(P)
    F = {k: np.empty_like(v) for k, v in new.items()}
    S = np.empty(len(new["X"]))
    library().mmc_integrate_chains(ctypes.byref(m), len(S), _ptr(new["X"]), _ptr(new.get("U")), _ptr(P["X"]), _ptr(P.get("U")),
                                   eps, steps, _ptr(S), _ptr(F["X"]), _ptr(F.get("U")))
    return new, P, S, F
