# A tour of the models

[日本語](ja/physics.md)

What each model is, what is known about it, and what to look out for in a simulation. The statements come from the papers named
next to them; where no paper is named they are properties of the action or of this package.

| model | matrices | why people study it | known phases |
|---|---|---|---|
| [Bosonic Yang–Mills](#bosonic-yangmills-integral) | D, no time | testing ground for IKKT; eigenvalues as space-time | none as a function of a parameter; convergence depends on D and N |
| [Yang–Mills with a cubic term](#yangmills-with-a-cubic-term) | 3 or more | geometry that condenses and evaporates | matrix phase and fuzzy sphere, first order |
| [IKKT](#ikkt) | 10 + fermions | nonperturbative superstring theory | breaking of SO(10) |
| [Polarized IKKT](#polarized-ikkt) | 10 + fermions + masses | holography with a known gravity dual | fuzzy sphere and separated D-instantons |
| [Bosonic BFSS](#bosonic-bfss) | 9, thermal | high-temperature limit of 2d super Yang–Mills; black hole and black string | confined, partially deconfined, deconfined |
| [BFSS](#bfss) | 9 + fermions, thermal | D0-branes, black holes, M-theory | black hole; confined phase at strong coupling |
| [BMN](#bmn) | 9 + fermions + masses, thermal | BFSS without flat directions; membranes and five-branes | deconfinement; many vacua |
| [Eguchi–Kawai](#eguchikawai) | unitary, no time | large-N QCD on one site | centre-symmetric and broken |
| [Gross–Witten–Wadia](#grosswittenwadia) | one unitary | exactly solvable; appears in most deconfinement problems | third order at λ = 2 |
| [Two-matrix and noncommutative models](#two-matrix-and-noncommutative-models) | 1–3 | random geometry, field theory on noncommutative spaces | one-cut, two-cut and more |

## Bosonic Yang–Mills integral

`YangMills(N, D)`

**What it is.** Take the gluon field of Yang–Mills theory in D dimensions and forget that it depends on position. What is left are D
Hermitian N×N matrices and the energy −¼ Tr[X_a,X_b]², which vanishes when all matrices commute. Commuting matrices can be diagonalised
together, and the N sets of D eigenvalues are then N points in D-dimensional space. In general the matrices do not commute and the
points are smeared out.

**What is known.** The integral has flat directions, commuting matrices, and it is not obvious
that it exists: it converges for D = 3 with N ≥ 4, D = 4 with N ≥ 3 and D ≥ 5 (Austing and Wheater, hep-th/0103159). The eigenvalues
of the matrices play the role of space-time coordinates. Hotta, Nishimura and Tsuchiya (hep-th/9811220) found that their extent follows
the bound from perturbation theory, that the matrices are far from commuting, and that the rotational symmetry is not broken.

**Look out for** the power-law tail of Tr X² at small N and D. **Try** the positions of the D-branes:

```python
import matrixmc as mm

s = mm.sample(mm.YangMills(6, 4), n=40, chains=4, keep_every=20, seed=1)
b = mm.maximally_diagonalize(s.flat("X")[0])
```

This is the prescription of Azeyanagi, Hanada, Hirata and Shimada (arXiv:0901.4073), who used it to follow the change of topology of
a bound state of D-branes.

## Yang–Mills with a cubic term

`YangMills(N, 3, myers=alpha)`

**What it is.** The same model with D = 3 and one more term that favours [X_a,X_b] ∝ i ε_abc X_c, the algebra of angular momentum. Angular
momentum matrices of size N describe a sphere with a resolution of N cells, the *fuzzy sphere*. The model thus decides by itself whether its
matrices form a smooth surface or not. Expanding around the sphere gives a gauge theory on a noncommutative space.

**What is known.** Three matrices with the cubic (Chern–Simons or Myers) term have fuzzy spheres X_i = r J_i as classical solutions. There is a first-order
transition in α: for small α the system behaves like the pure Yang–Mills model, for large α a single fuzzy sphere forms. Concentric
spheres are metastable (Azuma, Bal, Nagao and Nishimura, hep-th/0401038). Seen from the low-temperature side the specific heat diverges
although there is a latent heat, which is unusual (Delgadillo-Blando, O'Connor and Ydri, arXiv:0806.0558).

**Look out for** hysteresis: the answer depends on the start over a range of α. `fuzzy_spheres(model, [n1, n2, ...])` gives all starts.

## IKKT

`SuperYangMills(N, D=10)`; the smaller relatives are D = 4 and 6

**What it is.** Ten-dimensional super Yang–Mills theory reduced to a point: ten Hermitian matrices and sixteen fermionic ones, with no
space and no time. It is also the theory of N D-instantons. The question that drives the field is why we see four large dimensions:
if the ten-dimensional cloud of eigenvalues collapsed to a lower-dimensional one, the dimension of space-time would be a prediction.

**What is known.** Proposed by Ishibashi, Kawai, Kitazawa and Tsuchiya (hep-th/9612115) as a nonperturbative definition of type IIB superstring theory.
Space-time is not put in; it should emerge from the eigenvalues. The integral converges for D = 4, 6 and 10 (hep-th/0103159). Krauth,
Nicolai and Staudacher (hep-th/9803117) computed the partition functions for SU(2) and SU(3) by Monte Carlo. The density of eigenvalues
falls as λ⁻³, λ⁻⁷ and λ⁻¹⁵ for D = 4, 6, 10 at every N (Krauth and Staudacher, hep-th/9902113).

The Pfaffian is complex for D = 10, and its phase is believed to drive the breaking of SO(10). With the complex Langevin method
Anagnostopoulos et al. (arXiv:2002.07410) concluded that the Euclidean model has an SO(3)-symmetric vacuum.

**Look out for** exactly this: matrixmc leaves out the phase, so **it cannot show that breaking**. D = 4 has no sign problem, and large-N
results exist to compare with (Ambjørn et al., hep-th/0003208).

## Polarized IKKT

`PolarizedIKKT(N, omega)`

**What it is.** The IKKT model in a background flux of strength Ω, which gives masses to the matrices and a cubic term for three of them. D-instantons
in such a flux puff up into spheres, as in the Myers effect. Z depends only on N and Ω and can be read as a partition function with inverse
temperature Ω⁴ (arXiv:2504.06481).

**What is known.** Masses and a cubic term that keep supersymmetry. The partition function is known exactly from localization (Komatsu et al.,
arXiv:2411.18678). For large Ω a fuzzy sphere dominates. Hartnoll and Liu (arXiv:2504.06481) found a first-order transition at a critical
value of Ω²N to well-separated D-instantons. The limit Ω → 0 is not the original IKKT model (arXiv:2411.18678). Chou, Nishimura and Wang
(arXiv:2507.18472) simulated N = 2, where the Pfaffian is positive.

**Look out for** slow exchange between the sphere and separated eigenvalues. **Try** N = 2, where `print(s)` shows the exact `dlogZ`.

## Bosonic BFSS

`BFSS(N, T)`

**What it is.** Nine matrices that move in time, coupled to an SU(N) gauge field, at temperature T. The gauge field has one job: it allows only states
that are invariant under SU(N). At low temperature the theory is confined and the Polyakov loop P vanishes at large N; at high temperature
it is deconfined.

**What is known.** It is the high-temperature limit of two-dimensional maximally supersymmetric
Yang–Mills theory, and its deconfinement transition corresponds to the change between black strings and black holes. The order of the
transition was debated: Kawahara, Nishimura and Takeuchi (arXiv:0706.3517) found a third-order and a second-order transition close to
each other with N up to 32; Bergner et al. (arXiv:1909.04592), with larger N and smaller lattice spacing, found one first-order
transition with a partially deconfined phase.

**Look out for** the lesson of that debate: near the transition large N and small lattice spacing are both needed. **Measure** `polyakov`
and the eigenvalues of `mm.holonomy(U)`; the energy does not depend on T in the confined phase.

## BFSS

`BFSS(N, T, fermions="rational")`

**What it is.** The bosonic model with sixteen fermionic matrices, so that it is supersymmetric. It has three lives. In the 1980s it appeared as a
regularisation of the supermembrane in eleven dimensions, later as the theory of N D0-branes, then as a proposal for M-theory
(history in arXiv:2110.01312). Diagonal matrices are N particles; the off-diagonal elements are strings between them. When all of them
are excited, the bound state is a black hole.

**What is known.** The quantum mechanics of N D0-branes, conjectured by Banks, Fischler, Shenker and Susskind (hep-th/9610043) to describe M-theory. At
finite temperature it is dual to a black hole. The first simulations (Anagnostopoulos et al., arXiv:0707.4454; Catterall and Wiseman,
arXiv:0803.4273) saw the energy approach the prediction of supergravity. Berkowitz et al. (arXiv:1606.04951) took the large-N and
continuum limits for 0.4 ≤ T ≤ 1 and reproduced E/N² = 7.41 T^{14/5}. Finite N gives quantum gravity corrections (Hanada et al.,
arXiv:1311.5607). In contrast to the first simulations, Bergner et al. (arXiv:2110.01312) observed a confined phase, as M-theory suggests.

**Look out for** eigenvalues that escape at small N and low T, and for the lattice spacing: at T = 1 and N = 16, E/N² is 4.72 with 8 sites
and 3.11 in the combined limit (arXiv:1606.04951).

## BMN

`BMN(N, mu, T)`; with fermions `BMN(N, mu, T, fermions="rational")`

**What it is.** BFSS in a gravitational plane wave. Every matrix gets a mass proportional to μ and three of them the cubic term of the fuzzy sphere.
μ → 0 gives back BFSS; for large μ the coupling is weak and perturbation theory applies.

**What is known.** The deformation of BFSS by Berenstein, Maldacena and Nastase (hep-th/0202021), related to M-theory on a plane wave. The masses remove
the flat directions. There is one classical vacuum for every way to write N as a sum, a set of concentric fuzzy spheres; they represent
membranes and five-branes. At weak coupling there is a deconfinement transition (Furuuchi, Schreiber and Semenoff, hep-th/0310286).
For small μ the energy is close to that of BFSS, and smaller N is enough because nothing escapes: this gave the energy down to T = 0.25
(Pateloudis et al., arXiv:2210.04881).

**Look out for** the vacuum the run is in: `myers` is zero around X = 0 and large on a sphere. Compare papers with care, as μ is
often defined with an extra factor of three.

## Eguchi–Kawai

`EguchiKawai(N, D, lam, twist)`

**What it is.** Lattice gauge theory in D dimensions on a lattice with one site: D unitary matrices. At large N the size of the lattice can be traded for
the size of the matrices, so a single site may be enough.

**What is known.** Lattice gauge theory on a single site agrees with the infinite lattice at large N as long as the centre symmetry is unbroken. For D > 2 it
breaks at weak coupling. Twisted boundary conditions can prevent this, but the twist must be scaled with N in a suitable way
(González-Arroyo and Okawa, arXiv:1005.1981).

**Look out for** a non-zero trace of the link matrices: then the result says nothing about the infinite lattice.

## Gross–Witten–Wadia

`GrossWitten(N, lam)`

**What it is.** The simplest model of one unitary matrix: the N eigenvalues are charges on a circle that repel each other and are pulled towards
1 with a strength 1/λ. For strong pull they leave part of the circle empty.

**What is known.** It comes from two-dimensional lattice gauge theory. The gap in the eigenvalue density opens at λ = 2 with a third-order
transition at large N. Finite-N values are known exactly and appear in `print(s)`. The holonomy of the thermal models above goes
through transitions of the same kind (hep-th/0310286).

## Two-matrix and noncommutative models

`WordModel(N, {...})`, `OneMatrix(N, coeffs)`

**What it is.** Random Hermitian matrices with a polynomial action. For one matrix the eigenvalues behave like charges on a line in a potential.
Two matrices that do not commute are already unsolvable in general.

**What is known.** One-matrix models are solvable. The model with g(A⁴+B⁴) and h[A,B]² is not, but its moments are known to many digits from the
bootstrap (Kazakov and Zheng, arXiv:2108.04830), which makes it a good benchmark; the same holds for several matrices in quantum mechanics
(Lin and Zheng, arXiv:2507.21007). Scalar field theory on a fuzzy sphere is a one-matrix model with constant matrices, see
[Your own model](extending.md).

**Look out for** couplings beyond the critical one: at finite N the integral diverges, and a run may take a long time to show it.
