# Validation

`pytest` compares every force with numerical derivatives, checks reversibility, step-size scaling, gauge invariance and the
agreement of the NumPy and PyTorch code, and compares short simulations with exact finite-N results. The tables below are longer runs
against numbers that do not come from this package. Errors are statistical, in units of the last digits.

## Bosonic models

| quantity | matrixmc | reference |
|---|---|---|
| two matrices, g = h = 1: ⟨Tr A²⟩/N at N=32 | 0.42152(31) | 0.421784 (large N, arXiv:2108.04830) |
| the same: ⟨Tr A⁴⟩/N at N=32 | 0.33326(51) | 0.333342 (large N, arXiv:2108.04830) |
| SU(2), two matrices, mass 1: ground-state energy at λ=0.5 | 3.289(11) | 3.297 (Hamiltonian truncation, arXiv:2108.02942) |
| the same at λ=2 | 3.873(17) | 3.854 (Hamiltonian truncation, arXiv:2108.02942) |
| quantum mechanics of two matrices, mass 1: ⟨Tr X²⟩/N, extrapolated from N = 6, 12 and 16, 32 sites at T = 0.25 | 0.77833(60) | 0.778009 (large-N bootstrap, arXiv:2507.21007) |
| the same: energy E/N² | 1.1728(12) | 1.172098 (large-N bootstrap, arXiv:2507.21007) |
| (1,0) Dirac ensemble, g = −3: ⟨Tr H²⟩/N at N=32 | 0.40058(25) | 0.40039 (large-N saddle point) |
| Yang–Mills, D=4, N=48: action | 0.9998(11) | 0.99957 (exact) |

![Comparison with arXiv:0901.4073](branes.png)

Lines: figures of arXiv:0901.4073. Points: matrixmc.

## Integrals with fermions

Polarized IKKT model, N = 2, 32 chains of 3000 trajectories (12000 for Ω = 7), d log Z/dΩ. The exact values come from supersymmetric localization
(arXiv:2411.18678) and are implemented in `matrixmc.exact.polarized_ikkt`.

| Ω | matrixmc | exact |
|---|---|---|
| 2 | −0.833(25) | −0.8407 |
| 4 | −0.091(11) | −0.0847 |
| 7 | 2.194(26) | 2.2307 |

At Ω = 7 the chains stay in the fuzzy sphere and leave it rarely, about 15 times in 32 × 12000 trajectories, once for more than 3000 trajectories.
The autocorrelation method does not see such rare moves and gave an error of 0.005. We therefore changed the package: when chains disagree
the error now comes from the scatter of their means. This was done after seeing the discrepancy. It helps only if some chain visits the other state: in an artificial example with rare moves the exact value was within three errors in 33 of 40 cases, 30 before the change. The chains at Ω = 2 had not mixed completely in Tr F² either.

## Quantum mechanics with fermions

Done: free fermions on the lattice have no doublers; constant commuting matrices give the determinant (2 cosh(x/2T))^n in the continuum
limit; C·M is antisymmetric for a charge conjugation matrix C; the zero-point energies of bosons and fermions cancel around the
fuzzy-sphere vacua of the BMN model.

BFSS with fermions against the lattice tables of arXiv:1606.04951 (N = 16, 8 sites, phase of the Pfaffian ignored in both; 8 chains, the
first 30 trajectories discarded). The kinetic term is `forward2` at T = 0.5 and 0.7 and `simple` at T = 1.0:

| T (trajectories per chain) | | matrixmc | 1606.04951 |
|---|---|---|---|
| 0.5 (840) | E/N² | 1.209(13) | 1.229(4) |
| | Polyakov loop | 0.78917(33) | 0.78847(31) |
| | R² = Tr X²/N | 3.1096(23) | 3.1104(26) |
| | F² | 13.075(6) | 13.068(3) |
| 0.7 (115) | E/N² | 1.984(52) | 1.959(5) |
| | Polyakov loop | 0.86634(60) | 0.86564(13) |
| | R² | 3.1912(28) | 3.1941(6) |
| | F² | 14.368(22) | 14.377(3) |
| 1.0 (365) | E/N² | 4.719(46) | 4.719(11) |
| | Polyakov loop | 0.91742(23) | 0.91705(7) |
| | R² | 3.5132(19) | 3.5139(10) |
| | F² | 18.238(16) | 18.245(6) |

All twelve values agree within two standard errors of the difference. The energy at T = 0.5 was 2.5 standard errors low after 445
trajectories; the next 395 alone give 1.238(17), and all together are 1.5 low. The Polyakov loop is 0.04 to 0.09% above the paper at
all three temperatures, by 1.1 to 1.6 standard errors each and about 2.4 together. We have not explained this.
R² includes 0.0033, 0.0024 and 0.0029 that we added for the trace part of X, which the paper keeps and matrixmc removes.

Free limit of BMN (N = 2, μ = 10, T = 5): E/N² is 27.5(14) for 4 sites and 27.9(24) for 6, exact on the same lattices 26.84 and 25.43.
The errors are 5 to 9%, so this is a rough check. At X = 0 the determinant agrees with the closed formula to 11 digits (a test).

Pseudofermions against the full determinant (N = 2, three matrices with mass 2, T = 1, 3 sites, two pairs of runs combined):

| | rational | exact determinant |
|---|---|---|
| energy | 2.268(14) | 2.281(18) |
| trX2 | 0.6100(12) | 0.6097(13) |
| trF2 | 0.5899(25) | 0.5868(30) |
| polyakov | 0.7655(11) | 0.7665(12) |

Not finished: BMN with fermions against published values.

## Lattice gauge theory and partial reduction

| `LatticeGauge` | matrixmc | reference |
|---|---|---|
| SU(2), D = 2, lattices 1×1, 3×1, 3×2, with and without a twist | agrees (a test) | exact sum over characters |
| all directions reduced | same action and force as `EguchiKawai` (a test) | |
| SU(2), 4⁴ sites, β = 1: plaquette | 0.24336(33) | 0.24339, strong coupling u + 4u⁵, u = I₂(1)/I₁(1) |

A partially reduced model in three or four dimensions has not been compared with published values.

## Fuzzy onion

Without interaction ⟨Psi²⟩ agrees with the inverse of the quadratic form, and fields that depend only on the radius have the eigenvalues of the
Laplace operator on a radial lattice (tests). With interaction only the virial identity has been checked. The phase diagram of arXiv:2608.08855 has not been reproduced.

## Eguchi–Kawai with adjoint fermions

For SU(2), D = 2 the integral can be done numerically (`exact.eguchi_kawai_su2_adjoint`); `fermions="exact"` and `"rational"` both agree with it
within errors (a test). There is no comparison with published values yet.

## Complex Langevin

| model | result |
|---|---|
| Gross–Witten with complex couplings, against determinants of Bessel functions | real and imaginary parts agree within about one standard error |
| SU(2) Yang–Mills with complex coupling and mass, D = 5 | agrees; the error of the step size is of second order: −0.084, −0.017, −0.006(4) for steps 0.08, 0.04, 0.02 |
| SU(2) Lorentzian model, D = 10, γ = 4, ε = 0.8 | agrees |
| the same with γ = 2, ε = 0.6 | **wrong**, and the program warns |
| Gross–Witten with b1 = 1 + 0.5i, b2 = 0.8 + 0.1i | **wrong**, and the program warns |
| polarized IKKT, N = 3, Ω = 4: d log Z/dΩ | **not settled**; exact 0.514. Langevin time 40 gives −0.12(19) from small random matrices and 0.74(20) from configurations equilibrated with hybrid Monte Carlo. The two starts disagree, so these runs are too short, and the program warns in both. Hybrid Monte Carlo without the phase gives 0.68(18) and 0.59(18) |

## Hamiltonian and bootstrap

Ground-state energy of two SU(2) matrices with mass 1 against arXiv:2108.02942:

| λ | `lowest_states`, cutoff 14 | published |
|---|---|---|
| 0.2 | 3.13393 | 3.134 |
| 0.5 | 3.29694 | 3.297 |
| 1.0 | 3.51565 | 3.516 |
| 2.0 | 3.85364 | 3.854 |

The ground state of minimal BMN at λ = 0.5, mass 1, has the energy 5·10⁻⁵ at cutoff 8 and 9·10⁻⁷ at cutoff 12; the exact value is zero.
Three SU(2) matrices with mass² = 1.5 and myers = 1.2 at T = 0.4: E/N² = 1.5992 from the levels, 1.5902(56) from Monte Carlo extrapolated from 8 and 16 sites.

`quartic_bounds` encloses the exact planar value for four choices of the couplings, with a width below 10⁻⁴ at size 7. `word_bounds` for the two-matrix model
g = h = 1 encloses the published 0.421784: (0.41996, 0.42853) at length 5 and (0.42037, 0.42238) at length 6.

## C, Fortran and several processes

The C code follows the same chains as NumPy up to rounding, for fermions up to the tolerance of the solver, and the C and Fortran example programs give equal numbers. Two processes that share
the time lattice give the chains of one process, for bosons and for BMN with fermions (CPU only).
