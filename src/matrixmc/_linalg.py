"""Batched matrix helpers that accept NumPy arrays and PyTorch tensors alike.

The last two axes are always the matrix indices; everything before them is a batch.
"""
from __future__ import annotations

import math
import sys

import numpy as np


def is_torch(a) -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(a, torch.Tensor)


def dag(a):
    """Hermitian conjugate."""
    return a.mH if is_torch(a) else a.conj().swapaxes(-1, -2)


def trace(a):
    """Trace over the matrix indices."""
    if is_torch(a):
        return a.diagonal(dim1=-2, dim2=-1).sum(-1)
    return np.trace(a, axis1=-2, axis2=-1)


def norm2(a):
    """Tr(a a^dagger), real."""
    return (a.real**2 + a.imag**2).sum((-1, -2))


def comm(a, b):
    """Commutator [a, b]."""
    return a @ b - b @ a


def herm(a):
    """Hermitian part."""
    return (a + dag(a)) / 2


def eye_like(a):
    n = a.shape[-1]
    if is_torch(a):
        import torch

        return torch.eye(n, dtype=a.dtype, device=a.device)
    return np.eye(n, dtype=a.dtype)


def traceless(a):
    """Remove the trace part."""
    return a - (trace(a) / a.shape[-1])[..., None, None] * eye_like(a)


COMM = None  # set while the time lattice is shared among processes, see distributed.py


def total(a):
    """Sum over the processes of a quantity that has been summed over the sites of this one."""
    return a if COMM is None else COMM.total(a)


def local(a, axis):
    """The sites of this process, from an array for all sites."""
    return a if COMM is None else COMM.local(a, axis)


def roll(a, shift, axis):
    """Shift along the time axis."""
    if COMM is not None:
        return COMM.roll(a, shift, axis)
    if is_torch(a):
        return a.roll(shift, axis)
    return np.roll(a, shift, axis)


def expi(h):
    """exp(i h) for Hermitian h, unitary to machine precision."""
    if is_torch(h):
        import torch

        # Taylor series with scaling and squaring; batched eigh is very slow on GPUs for small matrices
        n = norm2(h)
        size = float(n.max()) ** 0.5
        if not math.isfinite(size):  # an overflowed trajectory: give NaN, which is rejected, and go on with the others
            bad = ~torch.isfinite(n)[..., None, None]
            return torch.where(bad, float("nan"), expi(torch.where(bad, 0, h)))
        squarings = max(0, math.ceil(math.log2(size))) if size > 1 else 0
        x, size = 1j * h / 2**squarings, size / 2**squarings
        order, term = 1, size
        while term > 1e-17 and order < 20:
            order += 1
            term *= size / order
        e = eye_like(h)
        out = e + x / order
        for k in range(order - 1, 0, -1):
            out = e + x @ out / k
        for _ in range(squarings):
            out = out @ out
        return out
    bad = ~np.isfinite(h).all((-1, -2))  # an overflowed trajectory: give NaN, which is rejected
    if bad.any():
        h = np.where(bad[..., None, None], 0, h)
    w, v = np.linalg.eigh(h)
    out = (v * np.exp(1j * w)[..., None, :]) @ dag(v)
    if bad.any():
        out[bad] = np.nan
    return out


def reunitarize(u):
    """Remove accumulated rounding from a nearly unitary matrix (one Newton step of the polar projection)."""
    return u @ (3 * eye_like(u) - dag(u) @ u) / 2


def to_numpy(a):
    return a.detach().cpu().numpy() if is_torch(a) else np.asarray(a)


class NumpyBackend:
    name = "numpy"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def normal(self, shape):
        return self.rng.normal(size=shape)

    def uniform(self, shape):
        return self.rng.random(shape)

    def asarray(self, a):
        return np.asarray(a)

    def get_state(self):
        return self.rng.bit_generator.state

    def set_state(self, s):
        self.rng.bit_generator.state = s


class TorchBackend:
    name = "torch"

    def __init__(self, seed=None, device="cpu"):
        import torch

        self.torch, self.device = torch, torch.device(device)
        self.rng = torch.Generator(device=self.device)
        if seed is None:
            self.rng.seed()
        else:
            self.rng.manual_seed(seed)

    def normal(self, shape):
        return self.torch.randn(shape, generator=self.rng, device=self.device, dtype=self.torch.float64)

    def uniform(self, shape):
        return self.torch.rand(shape, generator=self.rng, device=self.device, dtype=self.torch.float64)

    def asarray(self, a):
        return self.torch.as_tensor(a, device=self.device)

    def get_state(self):
        return self.rng.get_state().cpu().numpy().tolist()

    def set_state(self, s):
        self.rng.set_state(self.torch.tensor(s, dtype=self.torch.uint8))


def random_hermitian(backend, shape, N, zero_trace=True):
    """Gaussian Hermitian matrices with weight exp(-Tr h^2 / 2)."""
    s = tuple(shape) + (N, N)
    a = (backend.normal(s) + 1j * backend.normal(s)) / 2
    a = a + dag(a)
    return traceless(a) if zero_trace else a


def random_unitary(backend, shape, N):
    """Haar-distributed unitary matrices."""
    s = tuple(shape) + (N, N)
    z = (backend.normal(s) + 1j * backend.normal(s)) / math.sqrt(2)
    if is_torch(z):
        q, r = backend.torch.linalg.qr(z)
        d = r.diagonal(dim1=-2, dim2=-1)
        return q * (d / d.abs())[..., None, :]
    q, r = np.linalg.qr(z)
    d = np.diagonal(r, axis1=-2, axis2=-1)
    return q * (d / np.abs(d))[..., None, :]
