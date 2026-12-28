import os
import socket
import subprocess
import sys

import numpy as np
import pytest

import matrixmc as mm

pytest.importorskip("torch")

SCRIPT = """
import sys, numpy as np, torch, matrixmc as mm
torch.set_num_threads(1)
rank = mm.split_sites("gloo") if len(sys.argv) > 2 else 0
kw = dict(backend="torch", seed=1, chains=2, warmup=3)
out = {}
def keep(name, s):
    out.update({f"{name}/{k}": v for k, v in s.data.items()} | {f"{name}/{k}": mm._linalg.to_numpy(v) for k, v in s.state.items()})
m = mm.GaugedQM(3, D=3, T=1.0, sites=8, kinetic="forward2", mass2=0.5, myers=0.4)
s = mm.sample(m, n=4, keep_every=2, **kw)
keep("boson", s)
out["configs"] = s.configs["X"]
keep("again", mm.sample(m, n=4, start=s))
keep("susy", mm.sample(mm.BMN(2, 2.0, T=1.0, sites=4, fermions="rational"), n=4, step_size=0.2, **kw))
s = mm.sample(m, n=30, start=s.state, backend="torch", warmup=0, step_size=0.8 * s.step_size)  # without a seed the processes must still agree
assert s.acceptance > 0.5 and abs(s.exp_dH.value - 1) < 0.5, (s.acceptance, s.exp_dH)
if rank == 0:
    np.savez(sys.argv[1], **out)
"""


def test_same_chains_with_two_processes(tmp_path):
    script = tmp_path / "run.py"
    script.write_text(SCRIPT)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "WORLD_SIZE": "2", "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.path.dirname(os.path.dirname(mm.__file__))}
    subprocess.run([sys.executable, str(script), "one.npz"], cwd=tmp_path, check=True, env=env, timeout=300)
    procs = [subprocess.Popen([sys.executable, str(script), "two.npz", "split"], cwd=tmp_path, env={**env, "RANK": str(r)}) for r in (0, 1)]
    assert [p.wait(timeout=300) for p in procs] == [0, 0]
    a, b = np.load(tmp_path / "one.npz"), np.load(tmp_path / "two.npz")
    assert set(a.files) == set(b.files) and len(a.files) > 15
    for k in a.files:
        assert np.allclose(a[k], b[k], rtol=1e-6, atol=1e-6), k
