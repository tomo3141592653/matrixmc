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
    code = b"".join((source() / f).read_bytes() for f in ("matrixmc.h", "matrixmc.c"))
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
    from ..models import GaugedQM, YangMills

    return type(model) is YangMills or type(model) is GaugedQM and model.commutator and not model.words


def integrate(model, state, P, eps, steps):
    """The Omelyan integrator of :func:`matrixmc.hmc.integrate` in C: new state, momenta, action, force."""
    from ..models import KINETIC

    sites = getattr(model, "sites", 0)
    links = "U" in model.fields
    g = KINETIC[model.kinetic] if sites else (0.0, 0.0, 0.0)
    mass2 = np.ascontiguousarray(model.V.mass2, dtype=float)
    ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if a is not None else None
    m = _Model(model.N, model.D, sites, links, model.fields["X"].traceless, model.a if sites else 1.0, *g, model.V.myers,
               model.fields["X"].scale, model.fields["U"].scale if links else 0.0, ptr(mass2))
    copy = lambda d: {k: np.array(v, dtype=complex, order="C") for k, v in d.items()}
    new, P = copy(state), copy(P)
    F = {k: np.empty_like(v) for k, v in new.items()}
    S = np.empty(len(new["X"]))
    library().mmc_integrate_chains(ctypes.byref(m), len(S), ptr(new["X"]), ptr(new.get("U")), ptr(P["X"]), ptr(P.get("U")),
                                   eps, steps, ptr(S), ptr(F["X"]), ptr(F.get("U")))
    return new, P, S, F
