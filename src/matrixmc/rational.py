"""Fractional powers of positive operators: rational approximation and the multi-shift conjugate gradient."""
from __future__ import annotations

import functools

import numpy as np
from scipy.optimize import least_squares

from ._linalg import to_numpy, total


@functools.lru_cache(maxsize=None)
def rational_power(p, kappa, tol=1e-7):
    """x^p on [1/kappa, 1] as c0 + sum_k c_k / (x + b_k) with relative error below ``tol``.

    Returns ``(c0, c, b, error)``. The number of poles is the smallest that reaches the tolerance.
    """
    u = np.log(kappa) * (np.cos(np.pi * (np.arange(500) + 0.5) / 500) - 1) / 2
    x = np.exp(u)
    fine = np.exp(np.linspace(-np.log(kappa), 0, 4001))

    def weights(logb):
        B = np.hstack([np.ones((len(x), 1)), 1 / (x[:, None] + np.exp(logb))]) / x[:, None] ** p
        s = np.linalg.norm(B, axis=0)
        c = np.linalg.lstsq(B / s, np.ones(len(x)), rcond=1e-15)[0]
        return c / s, (B / s) @ c - 1

    for n in range(4, 31):
        start = np.linspace(-np.log(kappa) - 2.5, 2.5, n)
        fit = least_squares(lambda b: weights(b)[1] / tol, start, xtol=1e-12, ftol=1e-10, gtol=None, max_nfev=200,
                            bounds=(-np.log(kappa) - 8, 8))
        c = weights(fit.x)[0]
        b = np.exp(fit.x)
        err = abs((c[0] + (c[1:] / (fine[:, None] + b)).sum(1)) / fine**p - 1).max()
        if err < tol:
            return float(c[0]), c[1:], b, float(err)
    raise RuntimeError(f"no rational approximation of x^{p} to {tol} for condition number {kappa}")


def _dot(a, b):
    return total((a.real * b.real + a.imag * b.imag).reshape(a.shape[0], -1).sum(1))


def multishift_cg(K, rhs, shifts, tol=1e-10, max_iter=20000, check_every=None, strict=True):
    """Solve (K + b_k) x_k = rhs for all shifts at once. K is Hermitian and positive.

    ``rhs`` has shape ``(chains, ...)``; the result ``(chains, shifts, ...)``. ``tol`` bounds |residual| / |rhs|.
    Convergence is tested every ``check_every`` iterations (1 for NumPy, 10 for PyTorch, where each test waits for the GPU).
    A chain that has not converged after ``max_iter`` iterations raises an error, or with ``strict=False`` returns NaN.
    A chain with NaN or infinity in the operator or in ``rhs`` returns NaN and does not affect the others.
    """
    gpu = hasattr(rhs, "detach")
    if gpu:
        import torch as xp

        scalars = lambda v: xp.as_tensor(v, dtype=xp.float64, device=rhs.device)
        cast = lambda v: v.to(rhs.real.dtype)
    else:
        xp, scalars, cast = np, np.asarray, lambda v: v
    check_every = check_every or (10 if gpu else 1)
    order = np.argsort(shifts)
    b = np.asarray(shifts, dtype=float)[order]
    C, m, tail = rhs.shape[0], len(b), rhs.shape[1:]
    one = (1,) * len(tail)
    s = scalars(b - b[0])[None]  # shifts relative to the smallest, which drives the iteration
    x = xp.zeros((C, m, *tail), dtype=rhs.dtype, **({"device": rhs.device} if gpu else {}))
    p = xp.stack([rhs] * m, 1)
    r = rhs + 0
    rr = scalars(_dot(r, r))
    rr0 = xp.where(rr > 0, rr, xp.ones_like(rr))
    al_old, be = xp.ones_like(rr), xp.zeros_like(rr)
    z_old = xp.ones((C, m), dtype=s.dtype, **({"device": rhs.device} if gpu else {}))
    z = z_old + 0
    live = m
    for it in range(1, max_iter + 1):
        q = p[:, 0]
        Kq = K(q) + float(b[0]) * q
        qKq = scalars(_dot(q, Kq))
        al = xp.where(qKq > 0, rr / xp.where(qKq > 0, qKq, xp.ones_like(qKq)), xp.zeros_like(qKq))
        A, B, Z0, Z = al[:, None], be[:, None], z_old[:, :live], z[:, :live]
        Z1 = Z * Z0 * al_old[:, None] / (A * B * (Z0 - Z) + Z0 * al_old[:, None] * (1 + s[:, :live] * A))
        x[:, :live] += cast(A * Z1 / Z).reshape(C, live, *one) * p[:, :live]
        r = r - cast(al).reshape(C, *one) * Kq
        rr_new = scalars(_dot(r, r))
        be = xp.where(rr > 0, rr_new / xp.where(rr > 0, rr, xp.ones_like(rr)), xp.zeros_like(rr))
        if it % check_every == 0:
            # the residual of shift k is z_k times the residual of the first; large shifts finish first
            res = to_numpy(xp.sqrt(rr_new / rr0)[:, None] * abs(Z1))
            bad = ~np.isfinite(res[:, 0]) | ~np.isfinite(to_numpy(rr0))
            res = np.where(bad[:, None], 0, res).max(0)
            if res[0] <= tol:
                break
            live = min(live, int(np.nonzero(res > tol)[0].max()) + 1)
            Z, Z1 = Z[:, :live], Z1[:, :live]
        p[:, :live] = cast(Z1).reshape(C, live, *one) * r[:, None] + cast(be[:, None] * (Z1 / Z) ** 2).reshape(C, live, *one) * p[:, :live]
        z_old[:, :live], z[:, :live] = Z + 0, Z1
        al_old, rr = xp.where(al > 0, al, xp.ones_like(al)), rr_new
    else:
        if strict:
            raise RuntimeError(f"conjugate gradient did not converge in {max_iter} iterations")
        bad = ~(to_numpy(xp.sqrt(rr_new / rr0)) <= tol)
    if bad.any():
        x[xp.asarray(np.nonzero(bad)[0], **({"device": rhs.device} if gpu else {}))] = float("nan")
    back = np.argsort(order)
    return x[:, back.tolist()], it
