# Fermions

```python
import matrixmc as mm

bfss = mm.BFSS(N=3, T=2.0, sites=4, fermions="rational")
bmn = mm.BMN(N=2, mu=2.0, T=2.0, sites=4, fermions="rational")
ikkt = mm.PolarizedIKKT(N=2, omega=4.0)
s = mm.sample(bmn, n=10, chains=4, warmup=10, seed=1)
```

**Status.** The integrals (`SuperYangMills`, `PolarizedIKKT`) have been compared with exact results. BFSS
agrees with published values at N = 16, T = 0.7 and 1.0; at T = 0.5 the energy is 2.2 standard errors low in a short run. BMN with fermions has been checked only in the free limit. See [Validation](validation.md).

## What is computed

The fermions are in the adjoint representation with 2(d−1) real components for d = 2, 3, 5, 9 matrices in quantum mechanics.
Integrating them out gives the Pfaffian of

M = D_t + Σ γ_a [X_a, · ] + mass term.

The program uses the weight |Pf M| = |det M|^{1/2} and **leaves out the phase**.

* D = 4 integral: the determinant is positive and nothing is lost.
* `PolarizedIKKT` with N = 2: the Pfaffian is positive (arXiv:2507.18472).
* `AdjointEguchiKawai`: positive for D = 4, real for D = 2, complex for D = 3; see [Models](models.md).
* Other cases: the phase is an approximation that you have to justify. In BFSS and BMN it is usually assumed to be harmless at the
  temperatures studied; for the IKKT model with N ≥ 3 it is known to matter. For small systems you can compute the phase of det M:

```python
X, U = s.state["X"], s.state["U"]
log_abs, phase, *_ = bmn.fermion.log_det(X, U)
```

  This is the phase of the determinant, the square of the Pfaffian. The matrix has size 2(d−1)·sites·N².

## Algorithm

`fermions="rational"` is the rational hybrid Monte Carlo algorithm: |det M|^{1/2} = det(M⁺M)^{1/4} becomes a Gaussian integral
over pseudofermions with the kernel (M⁺M)^{−1/4}, which is approximated by a sum of poles and applied with a multi-shift conjugate
gradient solver. The bosonic force, which is cheap, is integrated with a smaller step than the fermionic one.

| option | |
|---|---|
| `condition` | ratio of the largest to the smallest eigenvalue of M⁺M that the approximation covers, default 10⁵. The run prints a warning when it is not enough |
| `single=True` | single precision in the forces. The accept step stays in double precision, so results do not change |
| `fermions="exact"` | determinant of the full matrix. Slow; for tests |

On the time lattice D_t is a forward difference for half of the components and a backward difference for the other half. This removes
the doublers. It treats the last two matrices differently from the others at finite lattice spacing.

**The BMN energy has an error of first order in the lattice spacing a**, because the fermion mass m = 3μ/4 and the term that
removes the doublers act in the same spinor components: at X = 0 half of the components have the energy ln(1 + am)/a and half
-ln(1 - am)/a, and their zero-point energies do not cancel as in the continuum. In the free limit with N = 2, μ = 10 and T = 5
the exact E/N² is 26.84, 24.56 and 23.01 for 4, 8 and 16 sites, and 21.11 in the continuum. Extrapolate in a before you
compare a BMN energy with a continuum result.

## Flat directions

Supersymmetry removes the force that holds commuting matrices together. In the supersymmetric integrals without masses the
distribution of R = (Tr X²)^{1/2} falls as R^{−2(D−3)−1} for every N, so ⟨Tr X²⟩ is infinite for D = 4. In BFSS the eigenvalues
escape after some time, sooner for small N and low T. BMN with μ > 0 has no flat directions.
