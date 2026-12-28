"""Bounds on planar (N = infinity) expectation values of matrix integrals, from loop equations and positivity.

The method of P. D. Anderson and M. Kruczenski (arXiv:1612.08140), H. W. Lin (arXiv:2002.08387) and V. Kazakov and Z. Zheng
(arXiv:2108.04830), whose relaxation of the products of traces is used in :func:`word_bounds`.
"""
from __future__ import annotations

import itertools

import numpy as np


def quartic_bounds(m2, g, size=8, tol=1e-10):
    """(lower, upper) bound on tr M^2 for S = N Tr( m2/2 M^2 + g M^4 ), g > 0, in the symmetric phase at N = infinity.

    ``size`` is the size of the matrix of moments tr M^(i+j) that must be positive. All moments follow from tr M^2.
    """
    if not g > 0:
        raise ValueError("needs g > 0")

    def smallest(x):
        # scaled moments q_k = tr M^2k / s^k keep the matrix well conditioned
        q = [1.0, 1.0]
        for n in range(1, 2 * size):  # m2 tr M^2n + 4 g tr M^(2n+2) = sum_l tr M^2l tr M^(2n-2-2l)
            q.append((sum(q[k] * q[n - 1 - k] for k in range(n)) / x**2 - m2 * q[n] / x) / (4 * g))
        out = np.inf
        for odd in (0, 1):
            H = np.array([[q[i + j + odd] for j in range(size)] for i in range(size)])
            d = np.diag(H)
            if (d <= 0).any():
                return -1.0
            out = min(out, np.linalg.eigvalsh(H / np.sqrt(d * d[:, None]))[0])
        return out

    # a region allowed by small matrices is found by a scan, then followed as the size grows
    full, lo, hi = size, 0.0, None
    top = 2 * (1 / (4 * g)) ** 0.5 + (max(-m2, 0) / (4 * g)) * 2 + 1e-12
    grid = np.linspace(top / 4000, top, 4000)
    for size in range(1, full + 1):
        ok = np.array([smallest(x) >= -tol for x in grid])
        if not ok.any():
            raise RuntimeError(f"rounding errors: no allowed value left at size {size}; use a smaller size")
        a, b = np.nonzero(ok)[0][[0, -1]]
        step = grid[1] - grid[0]
        edges = []
        for x, d in ((grid[a], -step), (grid[b], step)):
            inside, outside = x, x + d
            for _ in range(50):
                mid = (inside + outside) / 2
                inside, outside = (mid, outside) if mid > 0 and smallest(mid) >= -tol else (inside, mid)
            edges.append(inside)
        lo, hi = edges
        pad = (hi - lo) * 0.05 + 1e-13
        grid = np.linspace(max(lo - pad, 1e-14), hi + pad, 1001)
    return float(lo), float(hi)


def _canonical(w, parity, swaps):
    """The representative of a word under cyclic shifts, reversal and the symmetries of the action; None if it vanishes."""
    if any(w.count(k) % 2 for k in parity):
        return None
    best = w
    for table in swaps:
        v = w.translate(table)
        for u in (v, v[::-1]):
            for i in range(max(len(u), 1)):
                best = min(best, u[i:] + u[:i])
    return best


def word_bounds(action, observable, length=3, sense="both", solver="CLARABEL", **options):
    """Bounds on tr(w) = Tr(w)/N at N = infinity for S = N^2 sum_w c_w tr(w), in the notation of :class:`~matrixmc.WordModel`.

    ``action`` is a dictionary such as ``{"AA": 0.5, "BB": 0.5, "AAAA": 0.25, "BBBB": 0.25, "AABB": 1, "ABAB": -1}`` with real
    coefficients, single traces only. ``length`` is the largest length of the words in the positive matrix; the size of the
    problem grows exponentially with it. Expectation values odd in a letter are taken as zero if the action is even in it, and
    letters that can be exchanged are treated alike: bounds for the symmetric phase.

    Needs cvxpy (``pip install matrixmc[bootstrap]``). Returns (lower, upper), or one of them for ``sense`` "lower" or "upper".
    The numbers are as accurate as the solver, about 1e-6.
    """
    try:
        import cvxpy as cp
    except ImportError as e:
        raise ImportError("word_bounds needs cvxpy: pip install matrixmc[bootstrap]") from e
    if any("|" in w for w in action):
        raise ValueError("word_bounds supports single traces only")
    letters = "".join(sorted(set("".join(action))))
    if not set(observable) <= set(letters) or not observable:
        raise ValueError(f"the observable must be a word in the letters {letters}")
    parity = [k for k in letters if all(w.count(k) % 2 == 0 for w in action)]
    plain = [str.maketrans("", "")]
    cyc = lambda w: _canonical(w, (), plain)
    total = lambda a: {k: round(v, 14) for k, v in sorted(_collect((cyc(w), c) for w, c in a.items()).items()) if v}
    swaps = []
    for p in itertools.permutations(letters):
        t = str.maketrans(letters, "".join(p))
        if total({w.translate(t): c for w, c in action.items()}) == total(action):
            swaps.append(t)
    canon = lambda w: _canonical(w, parity, swaps)
    top = 2 * length
    if len(observable) > top:
        raise ValueError("the observable is longer than 2 * length")
    names = [""]
    for n in range(1, top + 1):
        names += sorted({c for w in itertools.product(letters, repeat=n) if (c := canon("".join(w)))})
    index = {w: i for i, w in enumerate(names)}
    # products of two non-trivial traces are entries of X, with [[1, x], [x, X]] >= 0 instead of X = x x^T
    small = [w for w in names if 0 < len(w) <= top - 2]
    where = {w: i + 1 for i, w in enumerate(small)}
    x = cp.Variable(len(names))
    Z = cp.Variable((len(small) + 1,) * 2, symmetric=True)
    rules = [x[0] == 1, Z[0, 0] == 1, Z >> 0] + [Z[0, i] == x[index[w]] for w, i in where.items()]
    degree = max(map(len, action))
    seen = set()
    for n in range(top - degree + 2):
        for w in map("".join, itertools.product(letters, repeat=n)):
            for k in letters:
                # tr( dV/dk w ) = sum over w = u k v of tr(u) tr(v)
                left = _collect((canon(v[i + 1:] + v[:i] + w), c) for v, c in action.items() for i in range(len(v)) if v[i] == k)
                right = _collect((tuple(sorted((canon(w[:i]), canon(w[i + 1:])))), 1) for i in range(n)
                                 if w[i] == k and canon(w[:i]) is not None and canon(w[i + 1:]) is not None)
                left.pop(None, None)
                key = (tuple(sorted(left.items())), tuple(sorted(right.items())))
                if key in seen or not (left or right):
                    continue
                seen.add(key)
                product = lambda a, b: x[index[b]] if a == "" else Z[where[a], where[b]]
                rules.append(sum(c * x[index[v]] for v, c in left.items()) == sum(c * product(*p) for p, c in right.items()))
    words = [""] + ["".join(w) for n in range(1, length + 1) for w in itertools.product(letters, repeat=n)]
    blocks = {}
    for w in words:
        blocks.setdefault(tuple(w.count(k) % 2 for k in parity), []).append(w)
    for block in blocks.values():
        pick = np.array([[index[canon(a[::-1] + b)] if canon(a[::-1] + b) is not None else -1 for b in block] for a in block])
        flat = cp.hstack([x, np.zeros(1)])
        P = cp.Variable(pick.shape, symmetric=True)
        rules += [P >> 0, cp.vec(P, order="C") == flat[np.where(pick < 0, len(names), pick).ravel()]]
    target = canon(observable)
    if target is None:
        return (0.0, 0.0) if sense == "both" else 0.0
    out = []
    for s in ("lower", "upper") if sense == "both" else (sense,):
        goal = (cp.Minimize if s == "lower" else cp.Maximize)(x[index[target]])
        problem = cp.Problem(goal, rules)
        problem.solve(solver=solver, **options)
        if problem.status == "unbounded":
            out.append(-np.inf if s == "lower" else np.inf)
        elif problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"the solver reports: {problem.status}")
        else:
            out.append(float(problem.value))
    return tuple(out) if sense == "both" else out[0]


def _collect(pairs):
    out = {}
    for k, v in pairs:
        out[k] = out.get(k, 0) + v
    return out
