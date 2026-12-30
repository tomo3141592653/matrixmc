/* matrixmc: molecular dynamics for bosonic matrix models in C99, callable from C, Fortran and Python.
 *
 * Yang-Mills matrix model (sites = 0) or gauged matrix quantum mechanics on a periodic time lattice (sites >= 3):
 *
 *   S = N sum_t [ (1/2a) Tr |stencil|^2 + a Tr( -1/4 [Xa,Xb]^2 + 1/2 mass2_a Xa^2 + (2i myers/3) eps_abc Xa Xb Xc ) ]
 *
 * and without the first term and a = 1 for sites = 0. (g0, g1, g2) describes the time difference: (2, -1, 0) for
 * x(t+a) - x(t), (6.5, -4, 0.75) for 2x(t) - x(t+a)/2 - 3x(t-a)/2.
 *
 * Matrices are stored row by row as (real, imaginary) pairs of doubles. X has the shape [sites][D][N][N] and U [sites][N][N].
 * A Fortran array complex(c_double_complex) :: X(N, N, D, sites) has the same layout with the two matrix indices
 * exchanged, that is, it holds the transposed matrices. See matrixmc.f90 for what this means for U and the cubic term.
 */
#ifndef MATRIXMC_H
#define MATRIXMC_H
#include <stdint.h>

typedef struct {
    int32_t N, D, sites;
    int32_t gauged;      /* 1: with the link matrices U, 0: without (U is ignored) */
    int32_t traceless;   /* 1: SU(N) matrices X */
    double a, g0, g1, g2, myers;
    double scale_x, scale_u; /* step of each field in units of the common step */
    const double *mass2;     /* D numbers */
} mmc_model;

/* Action; forces with dS = Tr(FX dX) + eps Tr(FU p) for U -> exp(i eps p) U. FX and FU may be NULL. */
double mmc_action_force(const mmc_model *m, const double *X, const double *U, double *FX, double *FU);

/* Omelyan integrator, `steps` steps of size eps. X, U and the momenta PX, PU are overwritten. Returns the final action. */
double mmc_integrate(const mmc_model *m, double *X, double *U, double *PX, double *PU, double eps, int32_t steps);

/* The same for `chains` independent systems stored one after the other, in parallel with OpenMP if compiled with it.
 * FX and FU return the forces at the end, S the actions. */
void mmc_integrate_chains(const mmc_model *m, int32_t chains, double *X, double *U, double *PX, double *PU,
                          double eps, int32_t steps, double *S, double *FX, double *FU);

/* Hybrid Monte Carlo with its own random numbers. state: 4 numbers, set by mmc_seed.
 * Runs n trajectories and returns the number accepted. obs may be NULL or have room for 4 n numbers:
 * energy/N^2 (sites > 0) or action/N^2 (sites = 0), tr X^2, tr F^2, |tr P|, with tr = Tr/N. */
void mmc_seed(uint64_t *state, uint64_t seed);
int32_t mmc_hmc(const mmc_model *m, double *X, double *U, double eps, int32_t steps, int32_t n, uint64_t *state, double *obs);

/* Fermions in the adjoint representation, coupled to matrices X_1, ..., X_D or to links:
 *
 * MMC_POINT   M f = a (sum_a gamma_a [X_a, f] + mass f)
 * MMC_TIME    M f = (1+A)/2 D_+ f + (1-A)/2 D_- f + a (sum_a gamma_a [X_a, f] + mass f)   on a time lattice, where
 *             D_+ f = c0 f(t) + c1 F f + c2 F F f,  (F f)(t) = sign(t) U(t) f(t+a) U(t)^+,  D_- = -(D_+)^+
 * MMC_WILSON  M f = f - a sum_a [ (1 - gamma_a) U_a f U_a^+ + (1 + gamma_a) U_a^+ f U_a ],  a = kappa, U_a in place of X_a
 *
 * for the matrices f_1, ..., f_n of n spinor components. X, U have the shapes given above with a chain index in front;
 * for MMC_POINT and MMC_WILSON there is no site index. Fields f have the shape [chains][sites][n][N][N]. */
enum { MMC_POINT = 0, MMC_TIME = 1, MMC_WILSON = 2, MMC_MAX_SHIFTS = 32 };
typedef struct {
    int32_t kind, N, D, n, sites; /* sites = 1 except for MMC_TIME; n <= 16 */
    double a, c[3];
    const double *gamma;   /* [D][n][n], complex */
    const double *mass;    /* [n][n], complex and Hermitian, or NULL */
    const double *A;       /* n numbers +1 or -1 (MMC_TIME) */
    const double *sign;    /* one number for each site: -1 at the last for antiperiodic fermions, else 1 (MMC_TIME) */
} mmc_fermion;

/* Solves (M^+ M + shift_k) x_k = rhs for m <= MMC_MAX_SHIFTS ascending shifts to |residual| <= tol |rhs|, in parallel
 * over the chains. x: [chains][m][sites][n][N][N]. status[chain] is the number of iterations, -1 if max_iter were not enough,
 * or -2 if the fields are not finite. single = 1: in single precision. Returns 0, -1 without memory, or -2 if op or m is outside the limits given here. */
int32_t mmc_fermion_solve(const mmc_fermion *op, int32_t chains, const double *X, const double *U, const double *rhs, int32_t m,
                          const double *shift, double tol, int32_t max_iter, int32_t single, double *x, int32_t *status);

/* FX, FU with sum_k c_k Re <M x_k, dM x_k> = Tr(FX dX) + eps Tr(FU p) for U -> exp(i eps p) U. Not for MMC_WILSON.
 * Returns the same as mmc_fermion_solve. */
int32_t mmc_fermion_force(const mmc_fermion *op, int32_t chains, const double *X, const double *U, int32_t m, const double *c,
                          const double *x, int32_t single, double *FX, double *FU);
#endif
