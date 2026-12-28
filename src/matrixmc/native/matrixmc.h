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
#endif
