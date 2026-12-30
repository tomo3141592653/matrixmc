/* Included by matrixmc.c once for double and once for single precision: REAL is the type, FN(x) the name of x for it.
 *
 * W systems (sites of one time lattice, or independent chains) are worked on at once. An entry of a matrix is stored as
 * W real parts followed by W imaginary parts, a field as [block][spinor][i][j]. Unused lanes hold zeros. */

/* 32 bytes, one or two registers; an extension that gcc and clang have in common */
typedef REAL FN(vec) __attribute__((vector_size(32), aligned(sizeof(REAL)), may_alias));
#define AT(p) (*(FN(vec) *)(p))
#define GET(p) (*(const FN(vec) *)(p))

/* C += s A B. Two entries at a time keep both multipliers of the processor busy. */
static void FN(mul)(int N, REAL s, const REAL *restrict A, const REAL *restrict B, REAL *restrict C)
{
    const int lanes = 32 / sizeof(REAL), row = 2 * W * N;
    for (int l = 0; l < W; l += lanes)
        for (int i = 0; i < N; i++) {
            int j = 0;
            for (; j + 1 < N; j += 2) {
                FN(vec) r = {0}, q = {0}, r1 = {0}, q1 = {0};
                const REAL *a = A + row * i + l, *b = B + 2 * W * j + l;
                for (int k = 0; k < N; k++, a += 2 * W, b += row) {
                    const FN(vec) x = GET(a), y = GET(a + W);
                    r += x * GET(b), q += x * GET(b + W), r1 += x * GET(b + 2 * W), q1 += x * GET(b + 3 * W);
                    r -= y * GET(b + W), q += y * GET(b), r1 -= y * GET(b + 3 * W), q1 += y * GET(b + 2 * W);
                }
                REAL *c = C + row * i + 2 * W * j + l;
                AT(c) += s * r, AT(c + W) += s * q, AT(c + 2 * W) += s * r1, AT(c + 3 * W) += s * q1;
            }
            if (j < N) {
                FN(vec) r = {0}, q = {0};
                const REAL *a = A + row * i + l, *b = B + 2 * W * j + l;
                for (int k = 0; k < N; k++, a += 2 * W, b += row) {
                    const FN(vec) x = GET(a), y = GET(a + W);
                    r += x * GET(b) - y * GET(b + W), q += x * GET(b + W) + y * GET(b);
                }
                REAL *c = C + row * i + 2 * W * j + l;
                AT(c) += s * r, AT(c + W) += s * q;
            }
        }
}
#undef AT
#undef GET

/* B = s A^+ */
static void FN(dag)(int N, REAL s, const REAL *restrict A, REAL *restrict B)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            const REAL *a = A + 2 * W * (i * N + j);
            REAL *b = B + 2 * W * (j * N + i);
#pragma omp simd
            for (int l = 0; l < W; l++) b[l] = s * a[l], b[W + l] = -s * a[W + l];
        }
}

/* B += (re + i im) A */
static void FN(axpy)(int N, REAL re, REAL im, const REAL *restrict A, REAL *restrict B)
{
    for (int i = 0; i < N * N; i++) {
        const REAL *a = A + 2 * W * i;
        REAL *b = B + 2 * W * i;
#pragma omp simd
        for (int l = 0; l < W; l++) b[l] += re * a[l] - im * a[W + l], b[W + l] += re * a[W + l] + im * a[l];
    }
}

typedef struct {
    const mmc_fermion *op;
    int lanes, blocks;   /* lanes in use */
    int np, npd;         /* pairs of spinor components that the matrices X couple in M and in M^+ */
    pair p[MMC_MAX_PAIRS], pd[MMC_MAX_PAIRS];
    size_t nm, nf, len; /* numbers in one matrix, one block of a field, one field */
    REAL *V, *Vd;        /* links: [block], or [link] for Wilson fermions; the start of the allocated memory */
    REAL *H, *Hd;        /* [block][pair]: a sum_a gamma_a X_a */
    REAL *t1;            /* 3 blocks + 3 matrices */
} FN(work);

/* one matrix per lane from complex numbers `stride` doubles apart */
static void FN(gather)(int N, int lanes, const double *A, size_t stride, REAL *B)
{
    for (int l = 0; l < lanes; l++)
        for (int i = 0; i < N * N; i++) B[2 * W * i + l] = (REAL)A[l * stride + 2 * i], B[2 * W * i + W + l] = (REAL)A[l * stride + 2 * i + 1];
}

static void FN(scatter)(int N, int lanes, const REAL *A, size_t stride, double *B)
{
    for (int l = 0; l < lanes; l++)
        for (int i = 0; i < N * N; i++) B[l * stride + 2 * i] = A[2 * W * i + l], B[l * stride + 2 * i + 1] = A[2 * W * i + W + l];
}

/* a field from [lane][spinor][N][N], the lanes `stride` numbers apart */
static void FN(load)(const FN(work) *w, const double *f, size_t stride, REAL *g)
{
    const mmc_fermion *op = w->op;
    const size_t n2 = 2 * (size_t)op->N * op->N;
    memset(g, 0, w->len * sizeof *g);
    for (int b = 0; b < w->blocks; b++)
        for (int s = 0; s < op->n; s++)
            FN(gather)(op->N, w->lanes - b * W < W ? w->lanes - b * W : W, f + stride * W * b + n2 * s, stride, g + w->nf * b + w->nm * s);
}

static void FN(store)(const FN(work) *w, const REAL *g, size_t stride, double *f)
{
    const mmc_fermion *op = w->op;
    const size_t n2 = 2 * (size_t)op->N * op->N;
    for (int b = 0; b < w->blocks; b++)
        for (int s = 0; s < op->n; s++)
            FN(scatter)(op->N, w->lanes - b * W < W ? w->lanes - b * W : W, g + w->nf * b + w->nm * s, stride, f + stride * W * b + n2 * s);
}

/* g(t) = sign f(t + 1) (up) or g(t + 1) = sign f(t) for one matrix per site; blocks lie sf and sg numbers apart */
static void FN(shift)(const FN(work) *w, int up, const REAL *f, size_t sf, REAL *g, size_t sg)
{
    const int L = w->lanes;
    for (int b = 0; b < w->blocks; b++) memset(g + sg * b, 0, w->nm * sizeof *g);
    for (int t = 0; t < L; t++) {
        const int u = t + 1 < L ? t + 1 : 0, from = up ? u : t, to = up ? t : u;
        const REAL e = (REAL)w->op->sign[t], *a = f + sf * (from / W) + from % W;
        REAL *b = g + sg * (to / W) + to % W;
        for (size_t i = 0; i < w->nm; i += W) b[i] = e * a[i];
    }
}

/* G(t) = V(t) F(t+1) V(t)^+ (up) or its adjoint for one matrix per site; tmp has room for blocks + 1 matrices */
static void FN(hop)(const FN(work) *w, int up, const REAL *F, size_t sf, REAL *G, size_t sg, REAL *tmp)
{
    const int N = w->op->N;
    const size_t nm = w->nm;
    const REAL *V = up ? w->V : w->Vd, *Vd = up ? w->Vd : w->V;
    REAL *q = tmp + nm * w->blocks;
    if (up) FN(shift)(w, 1, F, sf, tmp, nm);
    for (int b = 0; b < w->blocks; b++) {
        const REAL *y = up ? tmp + nm * b : F + sf * b;
        REAL *to = up ? G + sg * b : tmp + nm * b;
        memset(q, 0, nm * sizeof *q);
        FN(mul)(N, 1, V + nm * b, y, q);
        memset(to, 0, nm * sizeof *to);
        FN(mul)(N, 1, q, Vd + nm * b, to);
    }
    if (!up) FN(shift)(w, 0, tmp, nm, G, sg);
}

/* g = M f or M^+ f. Uses w->t1. */
static void FN(apply)(const FN(work) *w, int dagger, const REAL *f, REAL *g)
{
    const mmc_fermion *op = w->op;
    const int N = op->N, n = op->n;
    const size_t nm = w->nm, nf = w->nf;
    REAL *F = w->t1, *FF = F + nm * w->blocks, *tmp = FF + nm * w->blocks;
    if (op->kind == MMC_WILSON) {
        memcpy(g, f, w->len * sizeof *g);
        for (int a = 0; a < op->D; a++)
            for (int s = 0; s < n; s++) {
                /* F = U f U^+, FF = U^+ f U */
                const REAL *V = w->V + nm * a, *Vd = w->Vd + nm * a, *y = f + nm * s;
                memset(F, 0, 3 * nm * sizeof *F);
                FN(mul)(N, 1, V, y, tmp), FN(mul)(N, 1, tmp, Vd, F);
                memset(tmp, 0, nm * sizeof *tmp);
                FN(mul)(N, 1, Vd, y, tmp), FN(mul)(N, 1, tmp, V, FF);
                FN(axpy)(N, (REAL)-op->a, 0, F, g + nm * s), FN(axpy)(N, (REAL)-op->a, 0, FF, g + nm * s);
                for (size_t i = 0; i < nm; i++) F[i] -= FF[i];
                for (int r = 0; r < n; r++) {
                    const double *c = op->gamma + 2 * ((a * n + r) * n + s), e = dagger ? -op->a : op->a;
                    if (c[0] != 0 || c[1] != 0) FN(axpy)(N, (REAL)(e * c[0]), (REAL)(e * c[1]), F, g + nm * r);
                }
            }
        return;
    }
    memset(g, 0, w->len * sizeof *g);
    if (op->kind == MMC_TIME)
        for (int s = 0; s < n; s++) {
            const int up = (op->A[s] > 0) != dagger;
            const REAL e = op->A[s] > 0 ? 1 : -1;
            FN(hop)(w, up, f + nm * s, nf, F, nm, tmp);
            if (op->c[2] != 0) FN(hop)(w, up, F, nm, FF, nm, tmp);
            for (int b = 0; b < w->blocks; b++) {
                REAL *to = g + nf * b + nm * s;
                FN(axpy)(N, e * (REAL)op->c[0], 0, f + nf * b + nm * s, to);
                FN(axpy)(N, e * (REAL)op->c[1], 0, F + nm * b, to);
                if (op->c[2] != 0) FN(axpy)(N, e * (REAL)op->c[2], 0, FF + nm * b, to);
            }
        }
    const pair *p = dagger ? w->pd : w->p;
    const int np = dagger ? w->npd : w->np;
    const REAL *H = dagger ? w->Hd : w->H;
    for (int b = 0; b < w->blocks; b++)
        for (int k = 0; k < np; k++) {
            const REAL *h = H + nm * ((size_t)b * np + k), *y = f + nf * b + nm * p[k].s;
            REAL *to = g + nf * b + nm * p[k].r;
            FN(mul)(N, 1, h, y, to);
            FN(mul)(N, -1, y, h, to);
        }
    if (op->mass)
        for (int r = 0; r < n; r++)
            for (int s = 0; s < n; s++) {
                const double *c = op->mass + 2 * (r * n + s); /* Hermitian */
                if (c[0] != 0 || c[1] != 0)
                    for (int b = 0; b < w->blocks; b++) FN(axpy)(N, (REAL)(op->a * c[0]), (REAL)(op->a * c[1]), f + nf * b + nm * s, g + nf * b + nm * r);
            }
}

/* w for the systems starting at X and U, `lanes` of them (sites or chains); m fields besides the two of w->t1 */
static REAL *FN(setup)(FN(work) *w, const mmc_fermion *op, int lanes, const double *X, const double *U, int m)
{
    const int N = op->N, n = op->n, D = op->D, wilson = op->kind == MMC_WILSON;
    const size_t n2 = 2 * (size_t)N * N;
    w->op = op, w->lanes = lanes, w->blocks = (lanes + W - 1) / W;
    w->nm = n2 * W, w->nf = w->nm * n, w->len = w->nf * w->blocks;
    w->np = w->npd = 0;
    if (!wilson) w->np = pairs(op, 0, w->p), w->npd = pairs(op, 1, w->pd);
    const size_t links = w->nm * (wilson ? D : w->blocks), nh = w->nm * w->blocks * w->np, nhd = w->nm * w->blocks * w->npd;
    REAL *mem = malloc((2 * links + nh + nhd + w->nm * (3 * (size_t)w->blocks + 3) + m * w->len) * sizeof *mem);
    if (!mem) return NULL;
    w->V = mem, w->Vd = w->V + links, w->H = w->Vd + links, w->Hd = w->H + nh, w->t1 = w->Hd + nhd;
    memset(mem, 0, (2 * links + nh + nhd) * sizeof *mem);
    if (wilson)
        for (int a = 0; a < D; a++) FN(gather)(N, lanes, U + n2 * a, n2 * D, w->V + w->nm * a);
    for (int b = 0; b < w->blocks; b++) {
        const int in = lanes - b * W < W ? lanes - b * W : W;
        if (op->kind == MMC_TIME) FN(gather)(N, in, U + n2 * W * b, n2, w->V + w->nm * b);
        for (int a = 0; a < D && !wilson; a++) {
            REAL *x = w->t1;
            memset(x, 0, w->nm * sizeof *x);
            FN(gather)(N, in, X + n2 * (D * W * (size_t)b + a), n2 * D, x);
            for (int d = 0; d < 2; d++) {
                const pair *p = d ? w->pd : w->p;
                for (int k = 0; k < (d ? w->npd : w->np); k++) {
                    const double *c = op->gamma + 2 * ((a * n + (d ? p[k].s : p[k].r)) * n + (d ? p[k].r : p[k].s));
                    if (c[0] != 0 || c[1] != 0)
                        FN(axpy)(N, (REAL)(op->a * c[0]), (REAL)(op->a * (d ? -c[1] : c[1])), x, (d ? w->Hd : w->H) + w->nm * ((size_t)b * (d ? w->npd : w->np) + k));
                }
            }
        }
    }
    if (op->kind != MMC_POINT)
        for (size_t i = 0; i < links; i += w->nm) FN(dag)(N, 1, w->V + i, w->Vd + i);
    return w->t1 + w->nm * (3 * (size_t)w->blocks + 3);
}

/* Re <a, b> for each lane; the sites of a time lattice are one system */
static void FN(dots)(const FN(work) *w, const REAL *a, const REAL *b, double *out)
{
    double s[W] = {0};
    const size_t chunk = w->nm;
    for (size_t i = 0; i < w->len; i += chunk) {
        REAL q[W] = {0};
        for (size_t j = i; j < i + chunk; j += W)
#pragma omp simd
            for (int l = 0; l < W; l++) q[l] += a[j + l] * b[j + l];
        for (int l = 0; l < W; l++) s[l] += q[l];
    }
    if (w->op->kind == MMC_TIME) {
        double all = 0;
        for (int l = 0; l < W; l++) all += s[l];
        for (int l = 0; l < W; l++) s[l] = all;
    }
    memcpy(out, s, sizeof s);
}

/* (M^+ M + shift_k) x_k = rhs for the systems of w; shifts ascending. mem has room for 2 m + 3 fields; field 2 m holds rhs, the solutions are the first m.
 * status of each lane: iterations, or -1 without convergence, or -2 for fields that are not finite. */
static void FN(cg)(const FN(work) *w, int m, const double *shift, double tol, int max_iter, REAL *mem, int32_t *status)
{
    const size_t len = w->len;
    REAL *x = mem, *p = x + m * len, *r = p + m * len, *v = r + len, *q = v + len;
    double rr[W], rr0[W], old[W], be[W], z[MMC_MAX_SHIFTS][W], z0[MMC_MAX_SHIFTS][W], now[W], pkp[W], al[W];
    int live = m, it, bad[W];
    memset(x, 0, m * len * sizeof *x);
    for (int k = 0; k < m; k++) memcpy(p + k * len, r, len * sizeof *p);
    FN(dots)(w, r, r, rr);
    for (int l = 0; l < W; l++) {
        rr0[l] = rr[l] > 0 ? rr[l] : 1, old[l] = 1, be[l] = 0, bad[l] = !isfinite(rr[l]);
        for (int k = 0; k < m; k++) z[k][l] = z0[k][l] = 1;
    }
    for (it = 1; it <= max_iter; it++) {
        FN(apply)(w, 0, p, v);
        FN(apply)(w, 1, v, q);
        FN(dots)(w, p, p, pkp), FN(dots)(w, v, v, now);
        int worst = 0;
        for (int l = 0; l < W; l++) {
            const double e = now[l] + shift[0] * pkp[l];
            al[l] = e > 0 ? rr[l] / e : 0;
        }
        for (size_t i = 0; i < len; i += W)
#pragma omp simd
            for (int l = 0; l < W; l++) r[i + l] -= (REAL)al[l] * (q[i + l] + (REAL)shift[0] * p[i + l]);
        FN(dots)(w, r, r, now);
        double fresh[W];
        for (int l = 0; l < W; l++) {
            fresh[l] = rr[l] > 0 ? now[l] / rr[l] : 0;
            bad[l] |= !isfinite(now[l]);
        }
        for (int k = 0; k < live; k++) {
            REAL c1[W], c2[W], c3[W], *xk = x + k * len, *pk = p + k * len;
            for (int l = 0; l < W; l++) {
                const double Z = z[k][l], Y = z0[k][l], s = shift[k] - shift[0];
                double n = Z * Y * old[l] / (al[l] * be[l] * (Y - Z) + Y * old[l] * (1 + s * al[l]));
                if (!isfinite(n)) n = 0; /* underflow in a system that finished long before the others */
                if (sqrt(now[l] / rr0[l]) * fabs(n) > tol && !bad[l]) worst = k + 1; /* residual of shift k */
                const double q1 = Z != 0 ? n / Z : 0;
                c1[l] = (REAL)(al[l] * q1), c2[l] = (REAL)n, c3[l] = (REAL)(fresh[l] * q1 * q1);
                z0[k][l] = Z, z[k][l] = n;
            }
            for (size_t i = 0; i < len; i += W)
#pragma omp simd
                for (int l = 0; l < W; l++) {
                    xk[i + l] += c1[l] * pk[i + l];
                    pk[i + l] = c2[l] * r[i + l] + c3[l] * pk[i + l];
                }
        }
        for (int l = 0; l < W; l++) be[l] = fresh[l], old[l] = al[l] > 0 ? al[l] : 1, rr[l] = now[l];
        live = worst;
        if (!live) break;
    }
    for (int l = 0; l < W; l++) status[l] = bad[l] ? -2 : it <= max_iter ? it : sqrt(rr[l] / rr0[l]) <= tol ? max_iter : -1;
}

/* Adds sum_k c_k F to FX and FU, where Re <M x_k, dM x_k> = Tr(F_X dX) + Tr(F_U p). x_k starts at xs + next k. */
static void FN(force)(const FN(work) *w, int m, const double *c, const double *xs, size_t next, size_t stride, double *FX, double *FU, REAL *mem)
{
    const mmc_fermion *op = w->op;
    const int N = op->N, n = op->n, D = op->D, B = w->blocks;
    const size_t nm = w->nm, nf = w->nf, n2 = 2 * (size_t)N * N;
    REAL *x = mem, *y = x + w->len, *ld = y + w->len, *f = ld + w->len, *K = f + nm * D * B, *u = K + nm * B, *v = u + nm * B, *Z = v + nm * B;
    memset(f, 0, nm * (D + 1) * B * sizeof *f);
    for (int k = 0; k < m; k++) {
        FN(load)(w, xs + next * k, stride, x);
        FN(apply)(w, 0, x, y);
        for (size_t i = 0; i < w->len; i++) y[i] *= (REAL)c[k];
        for (size_t i = 0; i < w->len; i += nm) FN(dag)(N, 1, y + i, ld + i);
        for (int b = 0; b < B; b++)
            for (int i = 0; i < w->np; i++) {
                const REAL *r = x + nf * b + nm * w->p[i].s, *l = ld + nf * b + nm * w->p[i].r;
                memset(Z, 0, nm * sizeof *Z);
                FN(mul)(N, 1, r, l, Z), FN(mul)(N, -1, l, r, Z);
                for (int a = 0; a < D; a++) {
                    const double *e = op->gamma + 2 * ((a * n + w->p[i].r) * n + w->p[i].s);
                    if (e[0] != 0 || e[1] != 0) FN(axpy)(N, (REAL)(op->a * e[0]), (REAL)(op->a * e[1]), Z, f + nm * (D * (size_t)b + a));
                }
            }
        if (op->kind == MMC_TIME)
            for (int s = 0; s < n; s++) {
                /* sum of Y l^+ - l^+ Y over the terms <l, F r>, F the transport, of the two halves of the spinor */
                const REAL *l = (op->A[s] > 0 ? y : x) + nm * s, *r = (op->A[s] > 0 ? x : y) + nm * s;
                const double e = op->A[s] > 0 ? 1 : -1;
                FN(hop)(w, 1, r, nf, u, nm, w->t1);
                for (int part = 0; part < (op->c[2] != 0 ? 3 : 1); part++) {
                    if (part == 1) FN(hop)(w, 1, u, nm, v, nm, w->t1);
                    if (part == 2) FN(hop)(w, 0, l, nf, v, nm, w->t1);
                    for (int b = 0; b < B; b++) {
                        FN(dag)(N, (REAL)(e * op->c[part ? 2 : 1]), part == 2 ? v + nm * b : l + nf * b, Z);
                        const REAL *Y = (part == 1 ? v : u) + nm * b;
                        FN(mul)(N, 1, Y, Z, K + nm * b), FN(mul)(N, -1, Z, Y, K + nm * b);
                    }
                }
            }
    }
    /* Hermitian parts of f and of i K */
    for (int b = 0; b < B; b++) {
        const int in = w->lanes - b * W < W ? w->lanes - b * W : W;
        for (int a = 0; a < D; a++) {
            REAL *g = f + nm * (D * (size_t)b + a);
            FN(dag)(N, 1, g, Z), FN(axpy)(N, 1, 0, g, Z);
            for (size_t i = 0; i < nm; i++) Z[i] /= 2;
            FN(scatter)(N, in, Z, n2 * D, FX + n2 * (D * W * (size_t)b + a));
        }
        if (op->kind == MMC_TIME) {
            FN(dag)(N, -1, K + nm * b, Z), FN(axpy)(N, 1, 0, K + nm * b, Z);
            memset(u, 0, nm * sizeof *u);
            FN(axpy)(N, 0, (REAL)0.5, Z, u);
            FN(scatter)(N, in, u, n2, FU + n2 * W * b);
        }
    }
}

/* one group of lanes: chain c, or the chains c, ..., c + g - 1 */
static int FN(solve_group)(const mmc_fermion *op, int g, const double *X, const double *U, const double *rhs, int m, const double *shift,
                           double tol, int max_iter, double *x, int32_t *status)
{
    FN(work) w;
    const int time = op->kind == MMC_TIME, lanes = time ? op->sites : g;
    REAL *mem = FN(setup)(&w, op, lanes, X, U, 2 * m + 3);
    if (!mem) return 0;
    int32_t st[W];
    const size_t field = 2 * (size_t)op->N * op->N * op->n, system = field * (time ? op->sites : 1);
    const int systems = time ? 1 : g;
    /* right-hand sides of length one, for the range of single precision */
    double size[W], *unit = malloc(system * systems * sizeof *unit);
    if (!unit) {
        free(w.V);
        return 0;
    }
    for (int i = 0; i < systems; i++) {
        double big = 0, s = 0;
        for (size_t j = 0; j < system; j++) big = fmax(big, fabs(rhs[system * i + j]));
        if (!(big > 0) || !isfinite(big)) big = 1;
        for (size_t j = 0; j < system; j++) s += rhs[system * i + j] / big * (rhs[system * i + j] / big);
        size[i] = s > 0 && isfinite(s) ? big * sqrt(s) : 1;
        for (size_t j = 0; j < system; j++) unit[system * i + j] = rhs[system * i + j] / size[i];
    }
    FN(load)(&w, unit, field, mem + 2 * m * w.len);
    free(unit);
    FN(cg)(&w, m, shift, tol, max_iter, mem, st);
    for (int k = 0; k < m; k++) FN(store)(&w, mem + k * w.len, time ? field : field * m, x + system * k);
    for (int i = 0; i < systems; i++)
        for (size_t j = 0; j < system * m; j++) x[system * m * i + j] *= size[i];
    memcpy(status, st, (time ? 1 : g) * sizeof *st);
    free(w.V);
    return 1;
}

static int FN(force_group)(const mmc_fermion *op, int g, const double *X, const double *U, int m, const double *c, const double *x, double *FX, double *FU)
{
    FN(work) w;
    const int time = op->kind == MMC_TIME, lanes = time ? op->sites : g;
    REAL *mem = FN(setup)(&w, op, lanes, X, U, 4 + (op->D + 4) / op->n);
    if (!mem) return 0;
    const size_t field = 2 * (size_t)op->N * op->N * op->n;
    FN(force)(&w, m, c, x, field * (time ? op->sites : 1), time ? field : field * m, FX, FU, mem);
    free(w.V);
    return 1;
}
