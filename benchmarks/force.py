"""Time per force evaluation of the bosonic BFSS model (D=9, 8 sites), per chain, in milliseconds."""
import sys
import time

import numpy as np

import matrixmc as mm
from matrixmc import hmc


def run(N, chains, kinetic, backend, device="cpu", budget=1.0):
    m = mm.BFSS(N, sites=8, kinetic=kinetic)
    xp = hmc._backend(backend, 0, device)
    s = hmc.initial_state(m, chains, xp, "hot")
    sync = (lambda: xp.torch.cuda.synchronize()) if device == "cuda" else (lambda: None)
    m.action_and_force(s)
    sync()
    n, t = 0, time.perf_counter()
    while time.perf_counter() - t < budget:
        m.action_and_force(s)
        sync()
        n += 1
    return (time.perf_counter() - t) / n / chains * 1e3


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "numpy"
    for N in (2, 4, 8, 16, 32):
        ch = max(1, 256 // N**2)
        kw = dict(backend="torch", device="cuda") if dev == "cuda" else dict(backend=dev)
        print(N, *(f"{k}: chains 1 {run(N, 1, k, **kw):.3f}  chains {ch} {run(N, ch, k, **kw):.3f}" for k in ("simple", "forward2")), flush=True)
