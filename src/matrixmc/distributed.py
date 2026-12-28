"""One matrix quantum mechanics spread over several GPUs or computers: each process holds a part of the time lattice.

Start the same script on all of them with ``torchrun --nproc-per-node 4 run.py`` and call :func:`split_sites` first::

    import matrixmc as mm
    rank = mm.split_sites()
    s = mm.sample(mm.BFSS(16, T=0.5, sites=32, fermions="rational", single=True), n=1000, seed=1, backend="torch", device="cuda")
    if rank == 0:
        print(s)

All processes get the complete result. With the same seed the chains are those of a run in one process, until rounding
errors, which grow along the chain, become visible.
"""
from __future__ import annotations

import contextlib
import os

from . import _linalg

_group = None


class _Sites:
    """Communication between neighbours on the time circle and sums over all sites."""

    def __init__(self, sites):
        import torch.distributed as dist

        self.dist, self.rank, self.size = dist, dist.get_rank(), dist.get_world_size()
        if sites % self.size:
            raise ValueError(f"{sites} sites cannot be divided evenly among {self.size} processes")
        self.count = sites // self.size

    def local(self, x, axis):
        """The part of a complete array that belongs to this process."""
        return x.narrow(axis, self.rank * self.count, self.count)

    def roll(self, x, shift, axis):
        """The local part of torch.roll of the complete array, for shift +1 or -1."""
        import torch

        n = x.shape[axis]
        edge = x.narrow(axis, 0 if shift < 0 else n - 1, 1)
        send = torch.view_as_real(edge.contiguous()).contiguous()
        got = torch.empty_like(send)
        to, source = (self.rank + shift) % self.size, (self.rank - shift) % self.size
        work = self.dist.batch_isend_irecv([self.dist.P2POp(self.dist.isend, send, to), self.dist.P2POp(self.dist.irecv, got, source)])
        for w in work:
            w.wait()
        got = torch.view_as_complex(got)
        return torch.cat([x.narrow(axis, 1, n - 1), got] if shift < 0 else [got, x.narrow(axis, 0, n - 1)], axis)

    def agree(self, value):
        """The Python object of the first process on all processes."""
        box = [value]
        self.dist.broadcast_object_list(box, 0)
        return box[0]

    def total(self, x):
        x = x.clone()
        self.dist.all_reduce(x)
        return x

    def gather(self, x, axis):
        """The complete array on every process."""
        import torch

        send = torch.view_as_real(x.contiguous()).contiguous()
        parts = [torch.empty_like(send) for _ in range(self.size)]
        self.dist.all_gather(parts, send)
        return torch.cat([torch.view_as_complex(p) for p in parts], axis)


def split_sites(backend=None) -> int:
    """Let :func:`~matrixmc.sample` share the time lattice among the processes started by torchrun. Returns the rank.

    ``seed`` and ``start`` of the first process are used by all.

    It applies to :class:`~matrixmc.GaugedQM` and to :class:`~matrixmc.SuperQM` with ``fermions="rational"``, with
    ``backend="torch"``. ``backend`` is passed to torch.distributed; by default nccl is used for ``device="cuda"`` and gloo for the CPU.
    """
    global _group
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        gpus = torch.cuda.is_available()
        if gpus and "LOCAL_RANK" in os.environ:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count())
        dist.init_process_group(backend or ("cpu:gloo,cuda:nccl" if gpus and dist.is_nccl_available() else "gloo"))
    _group = dist.get_world_size() > 1
    return dist.get_rank()


@contextlib.contextmanager
def _active(model, backend, device):
    """Inside this context the functions of _linalg communicate."""
    if not _group:
        yield None
        return
    from .models import GaugedQM, SuperQM

    if type(model) not in (GaugedQM, SuperQM) or backend != "torch" or (type(model) is SuperQM and model.pseudo is None):
        raise ValueError('split_sites supports GaugedQM and SuperQM(fermions="rational") with backend="torch"')
    import torch.distributed as dist

    config, need = str(dist.get_backend_config()), "nccl" if device.startswith("cuda") else "gloo"
    if need not in config:
        raise ValueError(f"device={device!r} needs {need} for communication, but split_sites was called with {config}")
    _linalg.COMM = _Sites(model.sites)
    try:
        yield _linalg.COMM
    finally:
        _linalg.COMM = None
