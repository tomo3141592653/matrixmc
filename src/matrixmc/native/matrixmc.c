#include "matrixmc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define RE(A, i, j) (A)[2 * ((i) * N + (j))]
#define IM(A, i, j) (A)[2 * ((i) * N + (j)) + 1]

/* C = beta C + alpha A B */
static void mul(int N, double alpha, const double *restrict A, const double *restrict B, double beta, double *restrict C)
{
    for (int i = 0; i < N; i++) {
        double *c = C + 2 * i * N;
        for (int j = 0; j < 2 * N; j++) c[j] = beta == 0 ? 0 : beta * c[j];
        for (int k = 0; k < N; k++) {
            const double r = alpha * RE(A, i, k), s = alpha * IM(A, i, k), *b = B + 2 * k * N;
            for (int j = 0; j < N; j++) {
                c[2 * j] += r * b[2 * j] - s * b[2 * j + 1];
                c[2 * j + 1] += r * b[2 * j + 1] + s * b[2 * j];
            }
        }
    }
}

static void dagger(int N, const double *A, double *B)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            RE(B, j, i) = RE(A, i, j);
            IM(B, j, i) = -IM(A, i, j);
        }
}

/* Re Tr(A B^+) */
static double dot(int len, const double *A, const double *B)
{
    double s = 0;
    for (int i = 0; i < 2 * len; i++) s += A[i] * B[i];
    return s;
}

static void remove_trace(int N, double *A)
{
    double r = 0, s = 0;
    for (int i = 0; i < N; i++) r += RE(A, i, i), s += IM(A, i, i);
    for (int i = 0; i < N; i++) RE(A, i, i) -= r / N, IM(A, i, i) -= s / N;
}

/* E = exp(i h P), P Hermitian; w has room for 3 matrices */
static void expi(int N, double h, const double *P, double *E, double *w)
{
    const int n2 = 2 * N * N;
    double *x = w, *t = w + n2, *u = w + 2 * n2, size = fabs(h) * sqrt(dot(N * N, P, P));
    int k = 0;
    if (!isfinite(size)) {
        for (int i = 0; i < n2; i++) E[i] = NAN;
        return;
    }
    while (size > 0.5) size /= 2, k++;
    const double q = ldexp(h, -k);
    for (int i = 0; i < N * N; i++) x[2 * i] = -q * P[2 * i + 1], x[2 * i + 1] = q * P[2 * i];
    int order = 1;
    for (double term = size; term > 1e-17 && order < 20; order++) term *= size / (order + 1);
    memset(E, 0, n2 * sizeof *E);
    for (int i = 0; i < N; i++) RE(E, i, i) = 1;
    for (int j = order; j > 0; j--) {
        mul(N, 1.0 / j, x, E, 0, t);
        for (int i = 0; i < N; i++) RE(t, i, i) += 1;
        memcpy(E, t, n2 * sizeof *E);
    }
    for (; k > 0; k--) {
        mul(N, 1, E, E, 0, u);
        memcpy(E, u, n2 * sizeof *E);
    }
}

/* internally sites = -k means k independent Yang-Mills systems, so that they can share the vector registers */
static int volume(const mmc_model *m) { return m->sites > 0 ? m->sites : m->sites < 0 ? -m->sites : 1; }

static size_t workspace(const mmc_model *m)
{
    const size_t n2 = 2 * (size_t)m->N * m->N, D = m->D, L = volume(m);
    return n2 * (4 * D * L + L + 8 * (D + D * (D - 1) / 2 + 2) + 16);
}

enum { W = 8 };

enum { MMC_MAX_PAIRS = 256 };
typedef struct { int r, s; } pair;

/* the pairs of spinor components (r, s) that sum_a gamma_a X_a, or its adjoint, connects */
static int pairs(const mmc_fermion *op, int dagger, pair *p)
{
    int k = 0;
    for (int r = 0; r < op->n; r++)
        for (int s = 0; s < op->n; s++)
            for (int a = 0; a < op->D; a++) {
                const double *c = op->gamma + 2 * ((a * op->n + (dagger ? s : r)) * op->n + (dagger ? r : s));
                if (c[0] != 0 || c[1] != 0) {
                    p[k].r = r, p[k++].s = s;
                    break;
                }
            }
    return k;
}

#define REAL double
#define FN(x) x##_f64
#include "fermion.inc"
#undef REAL
#undef FN
#define REAL float
#define FN(x) x##_f32
#include "fermion.inc"
#undef REAL
#undef FN

/* Yang-Mills part of `count` <= W sites: adds c dV/dX to F and the terms of degree 2, 3, 4 to part */
static void potential(const mmc_model *m, int count, const double *X, double c, double *F, double *part, double *w)
{
    const int N = m->N, D = m->D, n2 = 2 * N * N;
    const size_t nw = (size_t)n2 * W;
    double *Y = w, *P = Y + nw * D, *G = P + nw * D * (D - 1) / 2, *T = G + nw;
    double p2 = 0, p3 = 0, p4 = 0;
#define PAIR(a, b) (P + nw * ((size_t)(a) * (2 * D - (a) - 1) / 2 + (b) - (a) - 1))
    memset(Y, 0, nw * D * sizeof *Y);
    for (int l = 0; l < count; l++)
        for (int i = 0; i < D * N * N; i++) {
            Y[2 * W * i + l] = X[(size_t)l * n2 * D + 2 * i];
            Y[2 * W * i + W + l] = X[(size_t)l * n2 * D + 2 * i + 1];
        }
    for (int a = 0; a < D; a++)
        for (int b = a + 1; b < D; b++) {
            /* C = [Xa, Xb] = Q - Q^+, Q = Xa Xb */
            double *C = PAIR(a, b), sum = 0;
            memset(T, 0, nw * sizeof *T);
            mul_f64(N, 1, Y + nw * a, Y + nw * b, T);
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++) {
                    const double *q = T + 2 * W * (i * N + j), *z = T + 2 * W * (j * N + i);
                    double *e = C + 2 * W * (i * N + j);
#pragma omp simd reduction(+ : sum)
                    for (int l = 0; l < W; l++) {
                        e[l] = q[l] - z[l];
                        e[W + l] = q[W + l] + z[W + l];
                        sum += e[l] * e[l] + e[W + l] * e[W + l];
                    }
                }
            p4 += sum / 2;
        }
    for (int a = 0; a < D; a++) {
        /* F_a = - sum_b [Xb, [Xa, Xb]] = H + H^+ with H = sum_b [Xa, Xb] Xb */
        memset(G, 0, nw * sizeof *G);
        for (int b = 0; b < D; b++)
            if (b != a) mul_f64(N, a < b ? 1 : -1, a < b ? PAIR(a, b) : PAIR(b, a), Y + nw * b, G);
        const double *y = Y + nw * a, q = m->mass2[a];
        if (m->myers != 0 && a < 3) {
            const int b = (a + 1) % 3, d = (a + 2) % 3;
            const double *C = b < d ? PAIR(b, d) : PAIR(d, b), s = (b < d ? 1 : -1) * m->myers;
            /* 2 i myers [Xb, Xd] is Hermitian; H gets one half of it */
            double sum = 0;
            for (int i = 0; i < N * N; i++)
#pragma omp simd reduction(+ : sum)
                for (int l = 0; l < W; l++) {
                    const double r = -s * C[2 * W * i + W + l], t = s * C[2 * W * i + l];
                    sum += y[2 * W * i + l] * r + y[2 * W * i + W + l] * t;
                    G[2 * W * i + l] += r;
                    G[2 * W * i + W + l] += t;
                }
            p3 += 2 * sum / 3;
        }
        if (q != 0) p2 += q * dot(N * N * W, y, y) / 2;
        for (int l = 0; l < count; l++) {
            double *f = F + (size_t)l * n2 * D + (size_t)n2 * a;
            const double *x = X + (size_t)l * n2 * D + (size_t)n2 * a;
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++) {
                    const double *g = G + 2 * W * (i * N + j) + l, *h = G + 2 * W * (j * N + i) + l;
                    RE(f, i, j) += c * (g[0] + h[0] + q * RE(x, i, j));
                    IM(f, i, j) += c * (g[W] - h[W] + q * IM(x, i, j));
                }
        }
    }
#undef PAIR
    part[0] += p2, part[1] += p3, part[2] += p4;
}

/* R = V Y V^+ (or V^+ Y V) */
static void transport(int N, const double *V, const double *Vd, const double *Y, double *R, double *t)
{
    mul(N, 1, V, Y, 0, t);
    mul(N, 1, t, Vd, 0, R);
}

static double action_force(const mmc_model *m, const double *X, const double *U, double *FX, double *FU, double *w, double *part)
{
    const int N = m->N, D = m->D, L = volume(m);
    const size_t n2 = 2 * (size_t)N * N, nx = n2 * D;
    double sum[3] = {0, 0, 0}, S = 0;
    memset(FX, 0, nx * L * sizeof *FX);
    if (m->sites <= 0) {
        for (int t = 0; t < L; t += W) potential(m, L - t < W ? L - t : W, X + nx * t, N, FX + nx * t, sum, w);
        if (part) memcpy(part, sum, sizeof sum);
        if (m->traceless) for (int i = 0; i < D * L; i++) remove_trace(N, FX + n2 * i);
        return N * (sum[0] + sum[1] + sum[2]);
    }
    /* R(t) = U(t) X(t+a) U(t)^+,  B(t) = U(t-a)^+ X(t-a) U(t-a),  and the same applied twice */
    double *R = w, *B = R + nx * L, *RR = B + nx * L, *BB = RR + nx * L, *Ud = BB + nx * L, *rest = Ud + n2 * L;
    const int two = m->g2 != 0;
    for (int t = 0; t < L && m->gauged; t++) dagger(N, U + n2 * t, Ud + n2 * t);
    for (int pass = 0; pass < 1 + two; pass++) {
        const double *src = pass ? R : X, *bsrc = pass ? B : X;
        double *f = pass ? RR : R, *b = pass ? BB : B;
        for (int t = 0; t < L; t++) {
            const int up = (t + 1) % L;
            for (int a = 0; a < D; a++) {
                double *to = f + nx * t + n2 * a, *bto = b + nx * up + n2 * a;
                const double *y = src + nx * up + n2 * a, *z = bsrc + nx * t + n2 * a;
                if (m->gauged) {
                    transport(N, U + n2 * t, Ud + n2 * t, y, to, rest);
                    transport(N, Ud + n2 * t, U + n2 * t, z, bto, rest);
                } else {
                    memcpy(to, y, n2 * sizeof *to);
                    memcpy(bto, z, n2 * sizeof *bto);
                }
            }
        }
    }
    const double k = N / m->a;
    for (int t = 0; t < L; t++) {
        const double *x = X + nx * t, *r = R + nx * t, *b = B + nx * t, *rr = RR + nx * t, *bb = BB + nx * t;
        double *f = FX + nx * t;
        for (size_t i = 0; i < nx; i++)
            f[i] = k * (m->g0 * x[i] + m->g1 * (r[i] + b[i]) + (two ? m->g2 * (rr[i] + bb[i]) : 0));
        S += dot(N * N * D, x, f) / 2;
        if (FU && m->gauged) {
            double *J = rest, *g = FU + n2 * t;
            memset(J, 0, n2 * sizeof *J);
            for (int a = 0; a < D; a++) {
                mul(N, 2 * m->g1, r + n2 * a, x + n2 * a, 1, J);
                if (two) {
                    mul(N, 2 * m->g2, rr + n2 * a, x + n2 * a, 1, J);
                    mul(N, 2 * m->g2, r + n2 * a, b + n2 * a, 1, J);
                }
            }
            /* i k/2 (J - J^+) */
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++) {
                    RE(g, i, j) = -k / 2 * (IM(J, i, j) + IM(J, j, i));
                    IM(g, i, j) = k / 2 * (RE(J, i, j) - RE(J, j, i));
                }
            remove_trace(N, g);
        }
    }
    for (int t = 0; t < L; t += W) potential(m, L - t < W ? L - t : W, X + nx * t, N * m->a, FX + nx * t, sum, rest);
    if (m->traceless) for (int i = 0; i < D * L; i++) remove_trace(N, FX + n2 * i);
    if (part) memcpy(part, sum, sizeof sum);
    return S + N * m->a * (sum[0] + sum[1] + sum[2]);
}

double mmc_action_force(const mmc_model *m, const double *X, const double *U, double *FX, double *FU)
{
    const size_t nx = 2 * (size_t)m->N * m->N * m->D * volume(m);
    double *w = malloc((workspace(m) + nx) * sizeof *w);
    if (!w) return NAN;
    const double S = action_force(m, X, U, FX ? FX : w + workspace(m), FU, w, NULL);
    free(w);
    return S;
}

static void kick(const mmc_model *m, double *PX, double *PU, const double *FX, const double *FU, double eps)
{
    const size_t n2 = 2 * (size_t)m->N * m->N, L = volume(m);
    for (size_t i = 0; i < n2 * m->D * L; i++) PX[i] -= eps * m->scale_x * FX[i];
    if (m->sites > 0 && m->gauged) for (size_t i = 0; i < n2 * L; i++) PU[i] -= eps * m->scale_u * FU[i];
}

static void drift(const mmc_model *m, double *X, double *U, const double *PX, const double *PU, double eps, double *w)
{
    const int N = m->N;
    const size_t n2 = 2 * (size_t)N * N, L = volume(m);
    for (size_t i = 0; i < n2 * m->D * L; i++) X[i] += eps * m->scale_x * PX[i];
    if (m->sites > 0 && m->gauged)
        for (size_t t = 0; t < L; t++) {
            expi(N, eps * m->scale_u, PU + n2 * t, w, w + 2 * n2);
            mul(N, 1, w, U + n2 * t, 0, w + n2);
            memcpy(U + n2 * t, w + n2, n2 * sizeof *U);
        }
}

/* FX, FU: the forces at the start, replaced by those at the end */
static double integrate(const mmc_model *m, double *X, double *U, double *PX, double *PU, double *FX, double *FU,
                        double eps, int steps, double *w)
{
    const double lam = 0.1931833275037836;
    double S = NAN;
    if (steps <= 0) return action_force(m, X, U, FX, FU, w, NULL);
    for (int s = 0; s < steps; s++) {
        kick(m, PX, PU, FX, FU, (s ? 2 : 1) * lam * eps);
        drift(m, X, U, PX, PU, eps / 2, w);
        action_force(m, X, U, FX, FU, w, NULL);
        kick(m, PX, PU, FX, FU, (1 - 2 * lam) * eps);
        drift(m, X, U, PX, PU, eps / 2, w);
        S = action_force(m, X, U, FX, FU, w, NULL);
    }
    kick(m, PX, PU, FX, FU, lam * eps);
    return S;
}

double mmc_integrate(const mmc_model *m, double *X, double *U, double *PX, double *PU, double eps, int32_t steps)
{
    double S = NAN;
    mmc_integrate_chains(m, 1, X, U, PX, PU, eps, steps, &S, NULL, NULL);
    return S;
}

void mmc_integrate_chains(const mmc_model *m, int32_t chains, double *X, double *U, double *PX, double *PU, double eps, int32_t steps,
                          double *S, double *FX, double *FU)
{
    const size_t nu = 2 * (size_t)m->N * m->N * volume(m), nx = nu * m->D;
    if (m->sites == 0) {
#pragma omp parallel for schedule(dynamic)
        for (int32_t c = 0; c < chains; c += W) {
            mmc_model k = *m;
            const int g = chains - c < W ? chains - c : W;
            k.sites = -g;
            double *w = malloc((workspace(&k) + nx * g) * sizeof *w), *fx = w + workspace(&k), *x = X + nx * c;
            for (int i = 0; i < g; i++) S[c + i] = NAN;
            if (!w) continue;
            action_force(&k, x, NULL, fx, NULL, w, NULL);
            integrate(&k, x, NULL, PX + nx * c, NULL, fx, NULL, eps, steps, w);
            if (FX) memcpy(FX + nx * c, fx, nx * g * sizeof *fx);
            for (int i = 0; i < g; i++) S[c + i] = action_force(m, x + nx * i, NULL, fx, NULL, w, NULL);
            free(w);
        }
        return;
    }
#pragma omp parallel for schedule(dynamic)
    for (int32_t c = 0; c < chains; c++) {
        double *w = malloc((workspace(m) + nx + nu) * sizeof *w), *fx = w + workspace(m), *fu = fx + nx;
        S[c] = NAN;
        if (!w) continue;
        double *u = U ? U + nu * c : NULL, *pu = PU ? PU + nu * c : NULL;
        action_force(m, X + nx * c, u, fx, fu, w, NULL);
        S[c] = integrate(m, X + nx * c, u, PX + nx * c, pu, fx, fu, eps, steps, w);
        if (FX) memcpy(FX + nx * c, fx, nx * sizeof *fx);
        if (FU && m->sites > 0 && m->gauged) memcpy(FU + nu * c, fu, nu * sizeof *fu);
        free(w);
    }
}

/* xoshiro256+ (Blackman and Vigna, public domain algorithm), seeded with splitmix64 */
void mmc_seed(uint64_t *s, uint64_t seed)
{
    for (int i = 0; i < 4; i++) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        s[i] = z ^ (z >> 31);
    }
}

static double uniform(uint64_t *s)
{
    const uint64_t r = s[0] + s[3], t = s[1] << 17;
    s[2] ^= s[0], s[3] ^= s[1], s[1] ^= s[2], s[0] ^= s[3], s[2] ^= t;
    s[3] = (s[3] << 45) | (s[3] >> 19);
    return ((r >> 11) + 0.5) * 0x1.0p-53;
}

/* weight exp(-Tr P^2 / 2) */
static void momentum(int N, int zero_trace, double *P, uint64_t *s)
{
    for (int i = 0; i < N; i++)
        for (int j = i; j < N; j++) {
            const double r = sqrt(-2 * log(uniform(s))), q = 6.283185307179586 * uniform(s), h = sqrt(0.5);
            if (i == j) {
                RE(P, i, i) = r * cos(q), IM(P, i, i) = 0;
            } else {
                RE(P, i, j) = RE(P, j, i) = h * r * cos(q);
                IM(P, i, j) = h * r * sin(q), IM(P, j, i) = -IM(P, i, j);
            }
        }
    if (zero_trace) remove_trace(N, P);
}

/* one Newton step towards the unitary group */
static void unitarize(int N, double *U, double *w)
{
    const int n2 = 2 * N * N;
    double *d = w, *q = w + n2, *r = w + 2 * n2;
    dagger(N, U, d);
    mul(N, -0.5, d, U, 0, q);
    for (int i = 0; i < N; i++) RE(q, i, i) += 1.5;
    mul(N, 1, U, q, 0, r);
    memcpy(U, r, n2 * sizeof *U);
}

int32_t mmc_hmc(const mmc_model *m, double *X, double *U, double eps, int32_t steps, int32_t n, uint64_t *state, double *obs)
{
    const int N = m->N, D = m->D, L = volume(m), links = m->sites > 0 && m->gauged;
    const size_t n2 = 2 * (size_t)N * N, nu = n2 * L, nx = nu * D;
    double *w = malloc((workspace(m) + 4 * (nx + nu)) * sizeof *w);
    if (!w) return -1;
    double *x = w + workspace(m), *p = x + nx, *f = p + nx, *f0 = f + nx, *u = f0 + nx, *q = u + nu, *g = q + nu, *g0 = g + nu, part[3];
    int32_t accepted = 0;
    double S = action_force(m, X, U, f0, g0, w, part);
    for (int32_t it = 0; it < n; it++) {
        for (int i = 0; i < L * D; i++) momentum(N, m->traceless, p + n2 * i, state);
        double H = S + dot(N * N * D * L, p, p) / 2;
        memcpy(x, X, nx * sizeof *x), memcpy(f, f0, nx * sizeof *f);
        if (links) {
            for (int t = 0; t < L; t++) momentum(N, 1, q + n2 * t, state);
            H += dot(N * N * L, q, q) / 2;
            memcpy(u, U, nu * sizeof *u), memcpy(g, g0, nu * sizeof *g);
        }
        const double e = eps * (0.8 + 0.4 * uniform(state)), S1 = integrate(m, x, u, p, q, f, g, e, steps, w);
        double dH = S1 + dot(N * N * D * L, p, p) / 2 - H;
        if (links) dH += dot(N * N * L, q, q) / 2;
        const double r = uniform(state);
        if (r < exp(-dH)) { /* false for NaN: an overflowed trajectory is rejected */
            memcpy(X, x, nx * sizeof *x), memcpy(f0, f, nx * sizeof *f);
            if (links) {
                for (int t = 0; t < L; t++) unitarize(N, u + n2 * t, w);
                memcpy(U, u, nu * sizeof *u), memcpy(g0, g, nu * sizeof *g);
            }
            S = S1, accepted++;
        }
        if (obs) {
            double *o = obs + 4 * it;
            action_force(m, X, U, f, NULL, w, part);
            o[0] = m->sites ? (3 * part[2] + 2.5 * part[1] + 2 * part[0]) / N / L : (part[0] + part[1] + part[2]) / N;
            o[1] = dot(N * N * D * L, X, X) / N / L;
            o[2] = 4 * part[2] / N / L;
            o[3] = 1;
            if (links) {
                memcpy(w, U, n2 * sizeof *w);
                for (int t = 1; t < L; t++) mul(N, 1, w, U + n2 * t, 0, w + n2), memcpy(w, w + n2, n2 * sizeof *w);
                double a = 0, b = 0;
                for (int i = 0; i < N; i++) a += RE(w, i, i), b += IM(w, i, i);
                o[3] = sqrt(a * a + b * b) / N;
            }
        }
    }
    free(w);
    return accepted;
}

/* ---- fermions ---- */

int32_t mmc_fermion_solve(const mmc_fermion *op, int32_t chains, const double *X, const double *U, const double *rhs, int32_t m,
                          const double *shift, double tol, int32_t max_iter, int32_t single, double *x, int32_t *status)
{
    const int time = op->kind == MMC_TIME, step = time ? 1 : W;
    const size_t n2 = 2 * (size_t)op->N * op->N, nu = n2 * (time ? op->sites : op->D), nx = n2 * op->D * op->sites, nf = n2 * op->n * op->sites;
    if (op->n > 16 || m > MMC_MAX_SHIFTS || op->kind < MMC_POINT || op->kind > MMC_WILSON || (op->kind != MMC_TIME && op->sites != 1)) return -2;
    int failed = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : failed)
    for (int32_t c = 0; c < chains; c += step) {
        const int g = chains - c < step ? chains - c : step;
        const double *x0 = X ? X + nx * c : NULL, *u = U ? U + nu * c : NULL;
        failed += !(single ? solve_group_f32 : solve_group_f64)(op, g, x0, u, rhs + nf * c, m, shift, tol, max_iter, x + nf * m * c, status + c);
    }
    return failed ? -1 : 0;
}

int32_t mmc_fermion_force(const mmc_fermion *op, int32_t chains, const double *X, const double *U, int32_t m, const double *c,
                          const double *x, int32_t single, double *FX, double *FU)
{
    const int time = op->kind == MMC_TIME, step = time ? 1 : W;
    const size_t n2 = 2 * (size_t)op->N * op->N, nu = n2 * op->sites, nx = nu * op->D, nf = nu * op->n;
    if (op->n > 16 || op->kind < MMC_POINT || op->kind >= MMC_WILSON || (op->kind != MMC_TIME && op->sites != 1)) return -2;
    int failed = 0;
#pragma omp parallel for schedule(dynamic) reduction(+ : failed)
    for (int32_t i = 0; i < chains; i += step) {
        const int g = chains - i < step ? chains - i : step;
        failed += !(single ? force_group_f32 : force_group_f64)(op, g, X + nx * i, time ? U + nu * i : NULL, m, c, x + nf * m * i, FX + nx * i, time ? FU + nu * i : NULL);
    }
    return failed ? -1 : 0;
}
