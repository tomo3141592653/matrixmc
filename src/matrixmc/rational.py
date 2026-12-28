"""Fractional powers of positive operators: rational approximation and the multi-shift conjugate gradient."""
from __future__ import annotations

import functools

import numpy as np
from scipy.optimize import least_squares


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
    return (a.real * b.real + a.imag * b.imag).reshape(a.shape[0], -1).sum(1)


def multishift_cg(K, rhs, shifts, tol=1e-10, max_iter=5000):
    """Solve (K + b_k) x_k = rhs for all shifts at once. K is Hermitian and positive.

    ``rhs`` has shape ``(chains, ...)``; the result ``(chains, shifts, ...)``. ``tol`` bounds |residual| / |rhs|.
    """
    order = np.argsort(shifts)
    b = np.asarray(shifts, dtype=float)[order]
    s = b[1:] - b[0]
    C, m = rhs.shape[0], rhs.ndim - 1
    ex = lambda v: v.reshape(v.shape + (1,) * m)
    num = lambda v: v.detach().cpu().numpy() if hasattr(v, "detach") else v
    new = (lambda v: rhs.real.new_tensor(v)) if hasattr(rhs, "detach") else np.asarray
    x = [0 * rhs for _ in b]
    p = [1 * rhs for _ in b]
    r = 1 * rhs
    rr = num(_dot(r, r))
    rr0 = np.where(rr > 0, rr, 1.0)
    al_old, be = np.ones(C), np.zeros(C)
    z_old, z = np.ones((len(s), C)), np.ones((len(s), C))
    active = len(s)
    for it in range(max_iter):
        Kp = K(p[0]) + b[0] * p[0]
        pKp = num(_dot(p[0], Kp))
        al = np.where(pKp > 0, rr / np.where(pKp > 0, pKp, 1), 0.0)
        for k in range(active):
            z_new = z[k] * z_old[k] * al_old / (al * be * (z_old[k] - z[k]) + z_old[k] * al_old * (1 + s[k] * al))
            x[k + 1] = x[k + 1] + ex(new(al * z_new / z[k])) * p[k + 1]
            z_old[k], z[k] = z[k], z_new
        a = ex(new(al))
        x[0] = x[0] + a * p[0]
        r = r - a * Kp
        rr_new = num(_dot(r, r))
        be = np.where(rr > 0, rr_new / np.where(rr > 0, rr, 1), 0.0)
        # a shifted residual is z_k times the residual; large shifts finish first
        while active and (rr_new * z[active - 1] ** 2 <= tol**2 * rr0).all():
            active -= 1
        if (rr_new <= tol**2 * rr0).all() or not np.isfinite(rr_new).all():
            break
        for k in range(active):
            p[k + 1] = ex(new(z[k])) * r + ex(new(be * (z[k] / z_old[k]) ** 2)) * p[k + 1]
        p[0] = r + ex(new(be)) * p[0]
        al_old, rr = np.where(al > 0, al, 1.0), rr_new
    else:
        raise RuntimeError(f"conjugate gradient did not converge in {max_iter} iterations")
    out = [None] * len(b)
    for k, i in enumerate(order):
        out[i] = x[k]
    if hasattr(rhs, "detach"):
        import torch

        return torch.stack(out, 1), it + 1
    return np.stack(out, 1), it + 1
