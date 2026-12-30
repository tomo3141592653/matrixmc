"""Hamiltonian Monte Carlo for any :class:`~matrixmc.models.Model`, many chains at once."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import _linalg
from ._linalg import (NumpyBackend, TorchBackend, expi, herm, local, random_hermitian, random_unitary,
                      reunitarize, to_numpy, total, traceless)
from .distributed import _active
from .models import Hermitian, Model, Unitary
from .stats import _gamma, chains_disagree, Estimate, estimate

OMELYAN = 0.1931833275037836


def _backend(name, seed, device):
    if name in ("numpy", "c"):
        return NumpyBackend(seed)
    if name == "torch":
        return TorchBackend(seed, device)
    raise ValueError(f"backend must be 'numpy', 'c' or 'torch', not {name!r}")


def _size(model, f):
    return getattr(f, "N", None) or model.N


def initial_state(model: Model, chains, backend, start="cold"):
    """'cold': zero / unit matrices. 'hot': small Gaussian / Haar random matrices."""
    if start not in ("cold", "hot"):
        raise ValueError("start must be 'cold', 'hot' or a state dictionary")
    out = {}
    for k, f in model.fields.items():
        shape = (chains, *f.shape)
        if isinstance(f, Hermitian):
            h = random_hermitian(backend, shape, _size(model, f), f.traceless)
            out[k] = h * (_size(model, f)**-0.5 if start == "hot" else 0.0)
        elif start == "hot":
            u = random_unitary(backend, shape, model.N)
            if f.special:
                w = np.linalg.det(to_numpy(u)) ** (-1 / model.N)
                u = u * backend.asarray(w)[..., None, None]
            out[k] = u
        else:
            e = np.broadcast_to(np.eye(model.N, dtype=complex), (*shape, model.N, model.N))
            out[k] = backend.asarray(e.copy())
    return out


def _checked(model, start, xp):
    """A user-supplied state: right names and shapes, Hermitian or unitary, traceless where the model needs it."""
    if set(start) != set(model.fields):
        raise ValueError(f"the start needs exactly the fields {sorted(model.fields)}, not {sorted(start)}")
    out, chains = {}, None
    for k, f in model.fields.items():
        x = xp.asarray(start[k])
        want = (*f.shape, _size(model, f), _size(model, f))
        chains = chains or x.shape[0]
        if tuple(x.shape) != (chains, *want):
            raise ValueError(f"start[{k!r}] must have shape (chains, {', '.join(map(str, want))}), not {tuple(x.shape)}")
        if isinstance(f, Unitary):
            y, kind = reunitarize(x), "unitary"
        else:
            y, kind = herm(x), "Hermitian"
            if f.traceless and float(abs(y - traceless(y)).max()) > 1e-8 * (1 + float(abs(y).max())):
                raise ValueError(f"start[{k!r}] must be traceless")
            y = traceless(y) if f.traceless else y
        if not float(abs(y - x).max()) <= 1e-6 * (1 + float(abs(x).max())):
            raise ValueError(f"start[{k!r}] is not {kind}")
        out[k] = y
    return out


def _forces(model, state, fast=False):
    if model.fast_steps:
        S, F = None, (model.fast_force if fast else model.slow_force)(state)
    else:
        S, F = model.action_and_force(state)
    for k, f in model.fields.items():
        if getattr(f, "traceless", False) or getattr(f, "special", False):
            F[k] = traceless(F[k])
    return S, F


def _drift(model, state, P, eps):
    out = {}
    for k, f in model.fields.items():
        h = eps * f.scale
        out[k] = state[k] + h * P[k] if isinstance(f, Hermitian) else expi(h * P[k]) @ state[k]
    return out


def _kick(model, P, F, eps):
    return {k: P[k] - eps * f.scale * F[k] for k, f in model.fields.items()}


def _move(model, state, P, eps):
    """The drift of the outer integrator: free, or an inner Omelyan integrator with the cheap part of the force."""
    if not model.fast_steps:
        return _drift(model, state, P, eps), P
    h = eps / model.fast_steps
    if model.pseudo and model.pseudo.native and hasattr(model, "V"):
        from . import native

        return native.integrate(model, state, P, h, model.fast_steps)[:2]
    F = _forces(model, state, True)[1]
    for i in range(model.fast_steps):
        P = _kick(model, P, F, OMELYAN * h * (1 if i == 0 else 2))
        state = _drift(model, state, P, h / 2)
        P = _kick(model, P, _forces(model, state, True)[1], (1 - 2 * OMELYAN) * h)
        state = _drift(model, state, P, h / 2)
        F = _forces(model, state, True)[1]
    return state, _kick(model, P, F, OMELYAN * h)


def integrate(model, state, P, eps, steps, F=None, integrator="omelyan"):
    """Molecular dynamics. Returns the new state, momenta, action and force."""
    if F is None:
        F = _forces(model, state)[1]
    if integrator == "leapfrog":
        for _ in range(steps):
            P = _kick(model, P, F, eps / 2)
            state, P = _move(model, state, P, eps)
            S, F = _forces(model, state)
            P = _kick(model, P, F, eps / 2)
    elif integrator == "omelyan":
        for _ in range(steps):
            P = _kick(model, P, F, OMELYAN * eps)
            state, P = _move(model, state, P, eps / 2)
            P = _kick(model, P, _forces(model, state)[1], (1 - 2 * OMELYAN) * eps)
            state, P = _move(model, state, P, eps / 2)
            S, F = _forces(model, state)
            P = _kick(model, P, F, OMELYAN * eps)
    else:
        raise ValueError("integrator must be 'leapfrog' or 'omelyan'")
    return state, P, S, F


def _steps(length, eps):
    return max(1, int(np.ceil(length / eps - 0.25)))


def random_momenta(model, chains, backend):
    return {
        k: local(random_hermitian(backend, (chains, *f.shape), _size(model, f),
                                  getattr(f, "traceless", False) or getattr(f, "special", False)), 1)
        for k, f in model.fields.items()
    }


def kinetic_energy(P):
    return total(sum((p.real**2 + p.imag**2).reshape(p.shape[0], -1).sum(1) for p in P.values())) / 2


@dataclass
class Samples:
    """Result of :func:`sample`. ``samples["trX2"]`` is an :class:`Estimate`."""

    model: Model
    data: dict  # name -> array (steps, chains)
    configs: dict  # field -> array (kept, chains, ..., N, N); empty unless keep_every is set
    acceptance: float
    exp_dH: Estimate
    step_size: float
    steps: int
    state: dict = field(repr=False)
    rng_state: object = field(repr=False, default=None)
    length: float = 1.0
    integrator: str = "omelyan"
    backend: str = "numpy"
    longest_rejection: int = 0  # most consecutive rejections in any chain

    def __getitem__(self, name) -> Estimate:
        return estimate(self.data[name])

    def __iter__(self):
        return iter(self.data)

    def flat(self, name="X"):
        """Kept configurations with the step and chain axes merged."""
        if name not in self.configs:
            raise KeyError(f"no configurations of {name!r} were kept; pass keep_every=... to sample()")
        c = self.configs[name]
        return c.reshape(-1, *c.shape[2:])

    def summary(self) -> str:
        exact = self.model.exact()
        lines = [f"{'':12}{'mean':>16}{'tau':>8}{'exact':>14}{'pull':>7}"]
        for k in self.data:
            e = self[k]
            tail = f"{exact[k]:14.6g}{e.pull(exact[k]):7.1f}" if k in exact and e.error > 0 else ""
            lines.append(f"{k:12}{str(e):>16}{e.tau:8.1f}{tail}")
        m = len(next(iter(self.state.values())))
        lines.append(f"{m} chains x {self.exp_dH.n // m} trajectories, acceptance {self.acceptance:.2f}, "
                     f"<exp(-dH)> = {self.exp_dH}")
        return "\n".join(lines + ["! " + p for p in self.problems()])

    def problems(self) -> list:
        """Signs that the error bars cannot be trusted, in words. An empty list is good but proves nothing."""
        out = list(self.model.notes())
        short, split = [], []
        for k, x in self.data.items():
            e, n = self[k], len(x)
            if e.error == 0:
                continue
            if n < 50 * e.tau:
                short.append(k)
            if chains_disagree(x, _gamma(x, 5.0)):
                split.append(k)
        if short:
            out.append(f"series shorter than 50 autocorrelation times, errors may be too small: {', '.join(short)}")
        if split:
            out.append(f"the chains disagree with each other, errors are from their scatter: {', '.join(split)}")
        if self.longest_rejection >= 20:
            out.append(f"one chain was stuck for {self.longest_rejection} trajectories; use a higher target acceptance or a longer run")
        return out

    __str__ = summary

    def save(self, path):
        """Write everything needed to analyse or continue the run (npz)."""
        arr = {f"data/{k}": v for k, v in self.data.items()}
        arr |= {f"config/{k}": v for k, v in self.configs.items()}
        arr |= {f"state/{k}": to_numpy(v) for k, v in self.state.items()}
        meta = dict(acceptance=self.acceptance, step_size=self.step_size, steps=self.steps, rng=self.rng_state,
                    length=self.length, integrator=self.integrator, backend=self.backend,
                    longest_rejection=self.longest_rejection,
                    exp_dH=[self.exp_dH.value, self.exp_dH.error, self.exp_dH.tau, self.exp_dH.n])
        np.savez(_npz(path), meta=json.dumps(meta), **arr)


def _npz(path):
    return path if str(path).endswith(".npz") else f"{path}.npz"


def load(path, model) -> Samples:
    """Read a file written by :meth:`Samples.save`."""
    with np.load(_npz(path)) as z:
        meta = json.loads(str(z["meta"]))
        part = lambda p: {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(p + "/")}
        return Samples(model, part("data"), part("config"), meta["acceptance"], Estimate(*meta["exp_dH"]),
                       meta["step_size"], meta["steps"], part("state"), meta["rng"],
                       meta["length"], meta["integrator"], meta["backend"], meta["longest_rejection"])


def sample(model: Model, n=1000, chains=8, warmup=None, seed=None, start=None, *, length=None, step_size=None,
           target=None, integrator=None, keep_every=None, backend=None, device=None, progress=False) -> Samples:
    """Draw ``n`` trajectories in each of ``chains`` independent chains.

    ``step_size`` (0.1 if not given) is only the first guess: it is tuned during ``warmup`` (default n//4, at
    least 100) to the acceptance ``target`` (default 0.8, or 0.97 where the matrices have heavy tails, because a
    larger step cannot enter the tail, and 0.95 for super Yang-Mills integrals) and then frozen; with ``warmup=0`` it is used as it is.
    ``length`` is the mean trajectory length (default 1); each trajectory is up to 20% shorter or longer, which
    avoids periodic orbits. ``integrator`` is "omelyan" (default) or "leapfrog", ``backend`` "numpy", "c" or "torch",
    ``device`` "cpu" (default) or "cuda". "c" gives the same chains as "numpy" up to rounding and is faster for small N; it
    supports Yang-Mills models and matrix quantum mechanics, both also with rational fermions, and :class:`AdjointEguchiKawai`, and
    compiles a C file on first use.

    ``start`` is "cold" (default for most models), "hot", a dictionary of arrays with a chain axis in front, or a previous :class:`Samples` to
    continue from. Then warmup defaults to 0, the settings and the random stream are taken over, and the result
    holds only the new trajectories.
    """
    if n < 4:
        raise ValueError("n must be at least 4")
    start = model.start if start is None else start
    prev = start if isinstance(start, Samples) else None
    target = target or model.target
    length = length or (prev.length if prev else 1.0)
    integrator = integrator or (prev.integrator if prev else "omelyan")
    backend = backend or (prev.backend if prev else "numpy")
    if device is None:  # continue where the previous run was
        device = next((str(v.device) for v in prev.state.values() if hasattr(v, "detach")), "cpu") if prev else "cpu"
    xp = _backend(backend, seed, device)
    if backend == "c":
        from . import native

        if not native.supports(model) or integrator != "omelyan":
            raise ValueError('backend="c" supports Yang-Mills models, matrix quantum mechanics (BFSS, BMN) without a potential and with the commutator '
                             'term, both also with fermions="rational", and AdjointEguchiKawai, all with integrator="omelyan"')
        native.library()
    if prev:
        warmup = 0 if warmup is None else warmup
        step_size = step_size or prev.step_size
        start = prev.state
        if seed is None:
            if "torch" in (backend, prev.backend) and backend != prev.backend:
                raise ValueError(f"the run used backend={prev.backend!r}; pass a new seed to continue with {backend!r}")
            xp.set_state(prev.rng_state)
    if isinstance(start, dict):
        state = _checked(model, {k: to_numpy(v) for k, v in start.items()}, xp)
        chains = len(next(iter(state.values())))
    else:
        state = initial_state(model, chains, xp, start)
    warmup = max(100, n // 4) if warmup is None else warmup
    if model.pseudo:
        model.pseudo.native = backend == "c"
    with _active(model, backend, device) as comm:
        if comm:  # everything random or given by the user comes from the first process
            xp.set_state(comm.agree(xp.get_state()))
            whole = comm.agree({k: to_numpy(v) for k, v in state.items()})
            chains = len(next(iter(whole.values())))
            state = {k: comm.local(xp.asarray(v), 1).clone() for k, v in whole.items()}
            step_size, warmup, n = comm.agree((step_size, warmup, n))
            progress = progress and comm.rank == 0
        return _run(model, n, chains, warmup, state, xp, length, step_size or 0.1, target, integrator, keep_every, backend, progress)


def _run(model, n, chains, warmup, state, xp, length, eps, target, integrator, keep_every, backend, progress):
    if backend == "c":
        from . import native
    whole = lambda v: v if _linalg.COMM is None else _linalg.COMM.gather(v, 1)
    where = xp.torch.where if backend == "torch" else np.where
    exp = xp.torch.exp if backend == "torch" else np.exp

    S = F = None
    data, configs, boltz, acc = {}, {k: [] for k in model.fields}, [], 0.0
    stuck, longest = np.zeros(chains, int), 0
    for it in range(-warmup, n):
        if model.refresh(state, xp) or F is None:
            S, F = _forces(model, state)
            if model.separate_action:
                S = model.action(state)
        P = random_momenta(model, chains, xp)
        tau = length * (0.8 + 0.4 * float(xp.uniform((1,))[0]))
        steps = _steps(tau, eps)
        if _linalg.COMM is not None:  # different processors may round differently
            tau, steps = _linalg.COMM.agree((tau, steps))
        H0 = S + kinetic_energy(P)
        with np.errstate(over="ignore", invalid="ignore"):
            if backend == "c" and not model.fast_steps:
                new, P, S1, F1 = native.integrate(model, state, P, tau / steps, steps)
            else:
                new, P, S1, F1 = integrate(model, state, P, tau / steps, steps, F, integrator)
            if model.separate_action:
                S1 = model.action(new)
            dH = S1 + kinetic_energy(P) - H0
        dH = where(dH == dH, dH, xp.asarray(np.inf))  # an overflowed trajectory is rejected
        prob = exp(-dH.clip(-50, 700))
        ok = xp.uniform((chains,)) < prob
        if _linalg.COMM is not None:
            ok = xp.asarray(_linalg.COMM.agree(to_numpy(ok)))

        def pick(a, b):
            return where(ok.reshape((chains,) + (1,) * (a.ndim - 1)), a, b)

        for k, f in model.fields.items():
            fresh = reunitarize(new[k]) if isinstance(f, Unitary) else herm(new[k])
            state[k], F[k] = pick(fresh, state[k]), pick(F1[k], F[k])
        S = pick(S1, S)
        rate = float(prob.clip(0, 1).mean())
        if it < 0:
            eps = min(eps * np.exp((rate - target) * (1.0 if it < -warmup // 2 else 0.3)), length)
            continue
        acc += rate / n
        stuck = np.where(to_numpy(ok), 0, stuck + 1)
        longest = max(longest, int(stuck.max()))
        boltz.append(to_numpy(prob))
        for k, v in model.observables(state).items():
            data.setdefault(k, []).append(to_numpy(v))
        if keep_every and it % keep_every == keep_every - 1:
            for k in configs:
                configs[k].append(to_numpy(whole(state[k])))
        if progress and (it + 1) % max(1, n // 10) == 0:
            print(f"{it + 1}/{n} trajectories, acceptance {acc * n / (it + 1):.2f}", flush=True)
    return Samples(model, {k: np.array(v) for k, v in data.items()},
                   {k: np.array(v) for k, v in configs.items()} if keep_every else {},
                   acc, estimate(np.array(boltz)), eps, _steps(length, eps), {k: whole(v) for k, v in state.items()}, xp.get_state(),
                   length, integrator, backend, longest)
