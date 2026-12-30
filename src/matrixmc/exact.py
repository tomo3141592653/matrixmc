"""Exact finite-N results used to check the simulations (and useful on their own)."""
from __future__ import annotations

import numpy as np
from scipy.special import ive


def _range(V, height):
    """Interval outside of which V exceeds its minimum by ``height``, and the minimum."""
    if V.degree() < 2 or V.degree() % 2 or V.coef[-1] <= 0:
        raise ValueError("V must have even degree and a positive leading coefficient")
    crit = V.deriv().roots()
    crit = crit[abs(crit.imag) < 1e-9 * (1 + abs(crit))].real
    vmin = V(crit).min()
    ends = []
    for x0, sign in ((crit.min(), -1), (crit.max(), 1)):  # V is monotonic outside its critical points
        d = 1e-6
        while V(x0 + sign * d) - vmin < height:
            d *= 1.05
        ends.append(x0 + sign * d)
    return *ends, vmin


def _jacobi(N, coeffs, extra=8):
    """Recurrence coefficients of the polynomials orthogonal under exp(-N V), and the N-fermion density."""
    V = np.polynomial.Polynomial(np.trim_zeros(np.asarray(coeffs, dtype=float), "b"))
    lo, hi, vmin = _range(V, 60 / N + 12)
    # the weight vanishes at both ends, so the trapezoidal rule converges exponentially
    x = np.linspace(lo, hi, max(3000, 20 * N))
    h = x[1] - x[0]
    n = N + extra
    a, b, rho = np.zeros(n), np.zeros(n), np.zeros(len(x))
    # the functions are cur * exp(scale): the weight alone would underflow, the polynomials alone overflow
    scale = -N / 2 * (V(x) - vmin)
    prev, cur = np.zeros(len(x)), np.ones(len(x))
    cur /= np.sqrt(h * np.exp(2 * scale).sum())
    for k in range(n):
        f2 = np.exp(2 * (scale + np.log(np.maximum(abs(cur), 1e-300)))) * h
        if k < N:
            rho += f2 / h / N
        a[k] = (x * f2).sum()
        nxt = (x - a[k]) * cur - (b[k - 1] * prev if k else 0)
        b[k] = np.sqrt(np.exp(2 * (scale + np.log(np.maximum(abs(nxt), 1e-300)))).sum() * h)
        prev, cur = cur, nxt / b[k]
        big = np.maximum(abs(cur), abs(prev))
        big = np.where(big > 1e50, big, 1.0)
        prev, cur, scale = prev / big, cur / big, scale + np.log(big)
    return a, b, x, rho


def one_matrix(N, coeffs, kmax=6):
    """<Tr M^k>/N for k = 0..kmax in the model S = N Tr V(M), from orthogonal polynomials."""
    a, b, *_ = _jacobi(N, coeffs, extra=kmax + 2)
    out, P = [], np.eye(len(a))
    for _ in range(kmax + 1):
        out.append(np.trace(P[:N, :N]) / N)
        Q = P * a  # P times the tridiagonal matrix (a, b)
        Q[:, 1:] += P[:, :-1] * b[:-1]
        Q[:, :-1] += P[:, 1:] * b[:-1]
        P = Q
    return np.array(out)


def one_matrix_density(N, coeffs):
    """Exact eigenvalue density of the one-matrix model: returns (x, rho) with integral one."""
    return _jacobi(N, coeffs)[2:]


def gross_witten(N, lam):
    """<Tr U>/N in the Gross-Witten-Wadia model at finite N, from orthogonal polynomials on the circle."""
    m = 64 + 8 * N + int(16 * (N / lam) ** 0.5) * 4
    t = 2 * np.pi * np.arange(m) / m
    w = np.exp(2 * N / lam * (np.cos(t) - 1))
    z, sw = np.exp(1j * t), np.sqrt(w / w.sum())
    Q, tr = [sw.astype(complex)], 0.0
    for _ in range(N):  # Arnoldi: Tr U is the trace of multiplication by z on degree < N
        v = z * Q[-1]
        tr += np.vdot(Q[-1], v).real
        B = np.array(Q)
        for _ in range(2):
            v = v - (B.conj() @ v) @ B
        Q.append(v / np.linalg.norm(v))
    return tr / N


def gross_witten_planar(lam):
    """Large-N limit of :func:`gross_witten`."""
    return 1 / lam if lam >= 2 else 1 - lam / 4


def eguchi_kawai_su2(lam, twist=0):
    """Mean plaquette of the D=2 Eguchi-Kawai model for N = 2.

    Characters integrate to int dU dV chi_r(U V U^+ V^+) = 1/d_r, so Z(k) = sum_n I_n(4k)/(2k) with k = 2/lam.
    """
    k = 2 / lam
    n = np.arange(1, int(40 + 16 * k))
    sign = (-1.0) ** (n * twist) * (-1.0) ** twist  # the twist z = -1 acts as k -> -k
    z = (sign * ive(n, 4 * k)).sum()
    dz = (sign * 2 * (ive(n - 1, 4 * k) + ive(n + 1, 4 * k))).sum()
    return float((dz / z - 1 / k) / 4)


def lattice_gauge_su2(lam, plaquettes, twist=0):
    """Mean plaquette of SU(2) lattice gauge theory in two dimensions on a periodic lattice with this number of plaquettes.

    The weight of a plaquette is sum_n n a_n chi_n with a_n = 2 I_n(x)/x and x = 8/lam, and gluing the plaquettes to a torus
    leaves Z = sum_n a_n^plaquettes.
    """
    x = 8 / lam
    n = np.arange(1, int(40 + 4 * x))
    a = 2 * ive(n, x) / x
    da = (ive(n - 1, x) + ive(n + 1, x)) / x - a / x
    p = (a / a[0]) ** plaquettes * (-1.0) ** ((n - 1) * twist * plaquettes)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float((p * np.where(a > 0, da / a, 0)).sum() / p.sum())


def gauged_oscillator(N, D, T, sites, mass, kinetic="simple", grid=None):
    """D gauged harmonic oscillators in the adjoint of SU(N), N = 2 or 3, on the time lattice.

    The matrices are integrated out by hand; what is left is the integral over the
    holonomy eigenvalues, done here by quadrature. Exact at finite lattice spacing.
    """
    from .models import KINETIC

    if N not in (2, 3):
        raise ValueError("gauged_oscillator is implemented for N = 2 and 3")
    g0, g1, g2 = KINETIC[kinetic]
    a = 1 / (T * sites)
    q = 2 * np.pi * np.arange(sites) / sites

    # the integrand has peaks of width mass/T where two angles meet; all angles sit on one periodic grid
    m = grid or max(4096 if N == 2 else 384, int(40 * T / mass))
    if N == 3 and m > 4000:
        raise ValueError(f"mass/T = {mass / T:.2g} is too small for the N = 3 quadrature")
    phi = np.arange(m) * 2 * np.pi / m
    p = q + phi[:, None] / sites
    lam = g0 + 2 * g1 * np.cos(p) + 2 * g2 * np.cos(2 * p) + (a * mass) ** 2
    with np.errstate(divide="ignore"):
        logf = 2 * np.log(abs(np.sin(phi / 2))) - D * np.log(lam).sum(1)
    inv, z = (1 / lam).sum(1), np.exp(1j * phi)
    k = np.arange(m)
    if N == 2:
        logw, x2, tr = logf, inv[0] + 2 * inv, z + 1
    else:
        ij = (k[:, None] - k) % m
        logw = logf[:, None] + logf + logf[ij]
        x2 = 2 * (inv[0] + inv[:, None] + inv + inv[ij])
        tr = z[:, None] + z + 1
    w = np.exp(logw - logw.max())
    w /= w.sum()
    trx2 = float((w * x2).sum() * D * a / (N**2 * sites))
    return {"trX2": trx2, "energy": mass**2 * trx2, "polyakov": float((w * abs(tr)).sum() / N)}


def yang_mills_su2(D):
    """<Tr X^2>/N of the massless Yang-Mills model for N = 2 and D >= 7 (it is infinite for D = 5, 6).

    X_a = x_a . sigma/2; the integral depends only on the eigenvalues a > b > c of the 3x3 matrix sum_a x_a x_a^T.
    The overall scale is integrated by hand, the two ratios numerically.
    """
    from scipy.special import gammaln

    if D < 7:
        raise ValueError("<Tr X^2> is infinite for N = 2 and D < 7")
    t = np.linspace(-60, 60, 1601)
    A, C = 1 + np.exp(t)[:, None], 1 / (1 + np.exp(t))
    logh = ((D - 4) / 2 * np.log(A * C) + np.log(np.exp(t)[:, None] + 1 / (1 + np.exp(-t))) + 2 * t[:, None]  # a-c, (a-b) da
            + np.log(C) + 2 * (t - np.logaddexp(0, t)))  # (b-c) dc
    logq = np.log(A + C + A * C)
    P = 1.5 * D
    top, bottom = logh - (P + 1) / 2 * logq, logh - P / 2 * logq
    m = bottom.max()
    ratio = (np.exp(top - m) * (A + 1 + C)).sum() / np.exp(bottom - m).sum() / 4
    return float(ratio * 2**0.5 * np.exp(gammaln((P + 1) / 2) - gammaln(P / 2)))


def one_matrix_qm(N, coeffs, T, sites, points=500):
    """Gauged quantum mechanics of one Hermitian matrix, L = N Tr( M'^2/2 + V(M) ), on the time lattice.

    After integrating out the gauge field the eigenvalues are N free fermions, so everything follows from the
    one-particle transfer matrix. Exact at finite N, temperature and lattice spacing.
    """
    c = np.trim_zeros(np.asarray(coeffs, dtype=float), "b")
    V = np.polynomial.Polynomial(c)
    a = 1 / (T * sites)
    height = 10 + 25 * T / N
    while True:
        lo, hi, vmin = _range(V, height)
        n = max(points, int(3 * (hi - lo) * (N / a) ** 0.5))
        if n > 4000:
            raise ValueError("the time step is too small for this grid")
        x = np.linspace(lo, hi, n)
        v = np.exp(-N * a / 2 * (V(x) - vmin))
        w, f = np.linalg.eigh(v[:, None] * np.exp(-N / (2 * a) * (x[:, None] - x) ** 2) * v)
        if (f[[0, -1], -N:] ** 2).max() < 1e-20:
            break
        height *= 2
    w, f = w[::-1], f[:, ::-1]
    # canonical occupation numbers of N fermions, from elementary symmetric polynomials of the level weights;
    # logarithms because the weights span hundreds of orders of magnitude at low temperature
    p = sites * np.log(np.maximum(w, 1e-300) / w[0])
    keep = (w > w[0] * 1e-14) & (p > p[N - 1] - 45)
    p, f = p[keep], f[:, keep]
    e = np.full((len(p), N + 1), -np.inf)  # row i: log e_0..e_N of all levels except i
    e[:, 0] = 0
    for j, y in enumerate(p):
        new = np.logaddexp(e[:, 1:], y + e[:, :-1])
        new[j] = e[j, 1:]
        e[:, 1:] = new
    occ = p + e[:, N - 1]
    occ = np.exp(occ - np.logaddexp(occ, e[:, N]))
    rho = (f**2 @ occ) / N
    mom = [float(rho @ x**k) for k in range(max(3, len(c)))]
    return {"trX2": mom[2], "energy": float(sum((1 + k / 2) * ck * mom[k] for k, ck in enumerate(c) if k))}


def polarized_ikkt(N, omega):
    """d log Z / d omega of the polarized IKKT model for traceless matrices, N = 2 or 3.

    Z is the sum over representations of SU(2) from supersymmetric localization, arXiv:2411.18678. It includes the phase
    of the Pfaffian.
    """
    from math import factorial

    if N not in (2, 3):
        raise ValueError("available for N = 2 and 3")
    parts = {2: [(2,), (1, 1)], 3: [(3,), (2, 1), (1, 1, 1)]}[N]

    def log_z(w):
        logs = []
        for r in parts:
            sizes = {n: r.count(n) for n in r}
            c = 1.0
            for n, k in sizes.items():
                J = np.arange(1, n)
                c *= (32 / (3 * np.pi) / n * np.prod((2 + 3 * J) ** 3 / (1 + 3 * J) ** 3)) ** k / factorial(k)
            # one block at 0, the others on a grid; the centre of mass is the trace, which is left out
            half = 12 / w**2 * 3 + 8
            pts = {1: 1, 2: 40001, 3: 1601}[len(r)]
            axis = np.sinh(np.linspace(-np.arcsinh(20 * half), np.arcsinh(20 * half), pts)) / 20
            weight = np.gradient(axis) if pts > 1 else np.ones(1)
            grids = np.meshgrid(*[axis] * (len(r) - 1), indexing="ij") if len(r) > 1 else []
            m = [0.0, *grids]
            q = sum(n * x**2 for n, x in zip(r, m)) - sum(n * x for n, x in zip(r, m)) ** 2 / N
            f = np.exp(-3 * w**4 / 128 * q)
            for g in range(len(grids)):
                f = f * weight.reshape([-1 if i == g else 1 for i in range(len(grids))])
            for i in range(len(r)):
                for j in range(i):
                    y = (8 * (m[i] - m[j])) ** 2
                    for J in np.arange(abs(r[i] - r[j]) / 2, (r[i] + r[j]) / 2):
                        f = f * (((2 + 3 * J) ** 2 + y) / ((1 + 3 * J) ** 2 + y)) ** 3 * ((3 * J) ** 2 + y) / ((3 + 3 * J) ** 2 + y)
            logs.append(9 * w**4 / 2**15 * sum(n**3 - n for n in r) + np.log(c * np.sum(f)))
        return np.logaddexp.reduce(logs)

    e = 1e-4 * omega
    return float((log_z(omega + e) - log_z(omega - e)) / (2 * e))


def gross_witten_complex(N, b1, b2):
    """U(N) integral with S = -(N/2)(b1 Tr U + b2 Tr U^-1): <tr U>, <tr U^-1>, tr = Tr/N.

    Raises ValueError where rounding errors spoil the result (complex b1 b2 with large N or large |b1 b2|).
    """
    from scipy.special import ive

    b1, b2 = complex(b1), complex(b2)
    if b1 * b2 == 0:
        return {"trU": b2 / 2, "trUinv": b1 / 2}
    root = np.sqrt(b1 * b2)  # Z depends on b1 b2 only
    if abs(root.imag) < 1e-15 * abs(root):
        value = gross_witten(N, 2 / abs(root.real))
        return {"trU": complex(value * abs(root.real) / b1), "trUinv": complex(value * abs(root.real) / b2)}

    j = np.arange(N)
    k = j[:, None] - j

    def ratio(shift):  # <Tr U> from the Toeplitz determinant det I_{j-k}(z), z = N sqrt(b1 b2)
        z = N * np.sqrt(complex(b1 * b2))
        T = ive(k, z)
        dT = (ive(k - 1, z) + ive(k + 1, z)) / 2
        if not np.isfinite(T).all() or np.linalg.cond(T) > 1e8:
            raise ValueError("the determinants of Bessel functions lose too many digits for these parameters")
        return np.trace(np.linalg.solve(T, dT)) * shift

    # d log Z / d b1 = (N/2) <Tr U>
    return {"trU": complex(ratio(root / b1) / N), "trUinv": complex(ratio(root / b2) / N)}


def yang_mills_su2_complex(D, c0, c1, m0, m1, points=60):
    """SU(2) Yang-Mills integral with one special matrix: <tr X_1^2> and sum_{a>1} <tr X_a^2>, tr = Tr/N, D >= 4.

    S = 2 Tr(-1/4 sum c_ab [Xa,Xb]^2 + 1/2 m_a Xa^2) with c = c0 for pairs with X_1 and c1 for the others, masses m0 and m1.
    Done as an integral over the eigenvalues of the 3 x 3 matrix sum_{a>1} x_a x_a^T, on a rotated contour, with two numbers
    of points. Raises ValueError if they differ by more than 1e-4: weights that oscillate strongly need another method.
    """
    if D < 4:
        raise ValueError("needs D >= 4")
    c0, c1, m0, m1 = map(complex, (c0, c1, m0, m1))
    if not (m0 and m1 and c1):
        raise ValueError("needs m0, m1 and c1 different from zero")
    a, b = (_su2_complex(D, c0, c1, m0, m1, p) for p in (points, points * 4 // 3))
    if not np.isfinite(b).all() or abs(np.subtract(a, b)).max() > 1e-4 * max(abs(b[0]), abs(b[1])):
        raise ValueError("the numerical integral has not converged for these couplings")
    return b


def _su2_complex(D, c0, c1, m0, m1, points):
    d = D - 1
    # rays x e^{i t} on which the quadratic and the quartic part both decay and the Gaussian integral over X_1 has no zero
    best = None
    for t in np.linspace(-np.pi / 2, np.pi / 2, 721):
        r = np.exp(1j * t)
        q, l = (c1 * r * r).real / abs(c1), (m1 * r).real / abs(m1)
        gap = np.pi - abs(np.angle(c0 * r / m0))
        # the contour must be reachable from t = 0 with decaying weight
        path = np.exp(1j * np.linspace(0, t, 50))
        ok = ((c1 * path**2).real >= -1e-12 * abs(c1)).all() and ((m1 * path).real >= -1e-12 * abs(m1)).all() \
            and (abs(np.angle(c0 * path / m0)) < np.pi - 1e-3).all()
        s = min(q, l, gap)
        if ok and (best is None or s > best[0]):
            best = s, t
    if best is None or best[0] <= 0:
        raise ValueError("no convergent contour for these couplings")
    rot = np.exp(1j * best[1])
    m, c = (m1 * rot).real, (c1 * rot * rot).real
    x, w = np.polynomial.legendre.leggauss(points)
    x, w = (x + 1) / 2, w / 2
    top = (40 / m) ** 0.5
    # s = u^2, u = top x^2: many points at small u, where the quartic term cuts the integral off if the masses are small
    u, wu = top * x**2, top * 2 * x * w * 2 * top * x**2
    s1, s2, s3 = np.meshgrid(u**2, u**2, u**2, indexing="ij")
    W = wu[:, None, None] * wu[:, None] * wu
    l3, l2, l1 = s3, s3 + s2, s3 + s2 + s1
    tr = rot * (l1 + l2 + l3)
    logw = np.log((l1 * l2 * l3)) * (d - 4) / 2 + np.log(s1 * s2 * (s1 + s2)) \
        - 2 * (c1 * rot * rot * (l1 * l2 + l2 * l3 + l1 * l3) + m1 * tr / 2)
    g = [m0 + 2 * c0 * (tr - rot * l) for l in (l1, l2, l3)]
    logw = logw - sum(np.log(q / m0) for q in g) / 2
    f = W * np.exp(logw)
    z = f.sum()
    # X_1 is Gaussian with precision 2 g_k in direction k
    return complex((f * sum(1 / (2 * q) for q in g)).sum() / z / 2), complex((f * tr).sum() / z / 2)


def eguchi_kawai_su2_adjoint(lam, kappa, flavors=1, twist=0, points=24):
    """Average plaquette of :class:`~matrixmc.AdjointEguchiKawai` for N = 2 and D = 2, by numerical integration.

    Raises ValueError if ``points`` is not enough, as for small lam.
    """
    a, b = (_adjoint(lam, kappa, flavors, twist, p) for p in (points, points * 4 // 3))
    if not abs(a - b) < 1e-5:
        raise ValueError("the numerical integral has not converged; use more points")
    return b


def _adjoint(lam, kappa, flavors, twist, points):
    from .fermions import WilsonFermion

    x, w = np.polynomial.legendre.leggauss(points)
    t, wt = np.pi * (x + 1) / 2, w
    # U1 = exp(i t1 s3), U2 = exp(i t2 (cos b s3 + sin b s1)), Haar measure sin^2 t1 sin^2 t2 d cos b
    a, b, c = (q.ravel() for q in np.meshgrid(t, t, x, indexing="ij"))
    W = (wt[:, None, None] * wt[:, None] * w).ravel() * np.sin(a) ** 2 * np.sin(b) ** 2
    s1, s3, one = np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.eye(2)
    f = lambda q: q[:, None, None]
    U1 = f(np.cos(a)) * one + 1j * f(np.sin(a)) * s3
    U2 = f(np.cos(b)) * one + 1j * f(np.sin(b)) * (f(c) * s3 + f(np.sqrt(1 - c**2)) * s1)
    U = np.stack([U1, U2], 1)
    P = (-1) ** twist * np.einsum("cij,cjk,clk,cil->c", U1, U2, U1.conj(), U2.conj()).real / 2
    logdet = np.linalg.slogdet(WilsonFermion(2, kappa).dense(U))[1]
    W = W * np.exp(8 / lam * (P - 1) + flavors * logdet)
    return float((W * P).sum() / W.sum())
