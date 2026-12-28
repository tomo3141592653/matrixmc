/* Bosonic BFSS model, N = 4, D = 9, T = 1, 8 sites. Compare: mm.sample(mm.BFSS(4, T=1.0, sites=8)) */
#include <math.h>
#include <stdio.h>
#include "matrixmc.h"
enum { N = 4, D = 9, L = 8, WARM = 500, MEAS = 4000, BLOCKS = 20 };

int main(void)
{
    static double X[L * D * N * N * 2], U[L * N * N * 2], obs[MEAS][4], mass2[D];
    const double T = 1.0, a = 1 / (T * L);
    const mmc_model m = {.N = N, .D = D, .sites = L, .gauged = 1, .traceless = 1, .a = a, .g0 = 2, .g1 = -1,
                         .scale_x = 1 / sqrt(N * a), .scale_u = sqrt(a / N), .mass2 = mass2};
    const char *name[4] = {"energy", "trX2", "trF2", "polyakov"};
    uint64_t state[4];
    for (int t = 0; t < L; t++)
        for (int i = 0; i < N; i++) U[2 * (t * N * N + i * N + i)] = 1;
    mmc_seed(state, 1);
    mmc_hmc(&m, X, U, 0.1, 10, WARM, state, NULL);
    printf("acceptance %.2f\n", mmc_hmc(&m, X, U, 0.1, 10, MEAS, state, obs[0]) / (double)MEAS);
    for (int i = 0; i < 4; i++) {
        double mean = 0, var = 0;
        for (int b = 0; b < BLOCKS; b++) {
            double s = 0;
            for (int k = 0; k < MEAS / BLOCKS; k++) s += obs[b * (MEAS / BLOCKS) + k][i] / (MEAS / BLOCKS);
            mean += s / BLOCKS, var += s * s / BLOCKS;
        }
        printf("%-8s %10.5f +- %.5f\n", name[i], mean, sqrt((var - mean * mean) / (BLOCKS - 1)));
    }
    return 0;
}
