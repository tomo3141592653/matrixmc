# Reference

Generated from the docstrings by `docs/make_reference.py`.

## Running

### `sample(model, n=1000, chains=8, warmup=None, seed=None, start=None, *, length=None, step_size=None, target=None, integrator=None, keep_every=None, backend=None, device=None, progress=False)`

```text
Draw `n` trajectories in each of `chains` independent chains.

`step_size` (0.1 if not given) is only the first guess: it is tuned during `warmup` (default n//4, at
least 100) to the acceptance `target` (default 0.8, or 0.97 where the matrices have heavy tails, because a
larger step cannot enter the tail, and 0.95 for super Yang-Mills integrals) and then frozen; with `warmup=0` it is used as it is.
`length` is the mean trajectory length (default 1); each trajectory is up to 20% shorter or longer, which
avoids periodic orbits. `integrator` is "omelyan" (default) or "leapfrog", `backend` "numpy", "c" or "torch",
`device` "cpu" (default) or "cuda". "c" gives the same chains as "numpy" up to rounding and is faster for small N; it
supports Yang-Mills models and matrix quantum mechanics, both also with rational fermions, and `AdjointEguchiKawai`, and
compiles a C file on first use.

`start` is "cold" (default for most models), "hot", a dictionary of arrays with a chain axis in front, or a previous `Samples` to
continue from. Then warmup defaults to 0, the settings and the random stream are taken over, and the result
holds only the new trajectories.
```

### `Samples(model, data, configs, acceptance, exp_dH, step_size, steps, state, rng_state = None, length = 1.0, integrator = omelyan, backend = numpy, longest_rejection = 0)`

```text
Result of `sample`. `samples["trX2"]` is an `Estimate`.
```

### `load(path, model)`

```text
Read a file written by `save`.
```

## Models

### `AdjointEguchiKawai(N, D, lam, kappa, flavors=1, twist=0, fermions=rational, condition=100000.0, single=False)`

```text
Eguchi-Kawai model with Wilson fermions in the adjoint representation, D = 2, 3 or 4.

    S = S_gauge(N, D, lam, twist) - flavors log |det M(kappa)|,  M from `WilsonFermion`.

`flavors` counts Dirac flavors; 1/2 is one Majorana flavor. For D = 2 and 4 the determinant is real, and
positive for D = 4; its sign is not included. For D = 3 it is complex and the phase is left out. `fermions`, `condition` and `single` are as in `SuperQM`.
```

### `CustomModel(N, fields, action, observables=None)`

```text
Any action you can write with PyTorch operations; forces come from autograd.

`action(**fields)` receives tensors of shape `(chains, *shape, N, N)` and returns one
real number per chain. `observables` maps names to functions of the same arguments.

>>> two = CustomModel(8, {"A": Hermitian(), "B": Hermitian()},
...     lambda A, B: 8 * trace(A @ A / 2 + B @ B / 2 - 0.3 * A @ B).real)
```

### `EguchiKawai(N, D, lam, twist=0)`

```text
Eguchi-Kawai reduced model of lattice Yang-Mills theory, optionally twisted.

    S = -N/lam * sum_{a<b} 2 Re( z_ab Tr Ua Ub Ua^+ Ub^+ ),   z_ab = exp(2 pi i twist_ab / N)

`lam` is the lattice 't Hooft coupling g^2 N, i.e. 1/lam = beta/(2N^2).
`twist` is an antisymmetric integer matrix, or an integer used for every a<b.
```

### `FuzzyOnion(M, a=1.0, b=0.0, c=0.0, spacing=1.0)`

```text
A Hermitian scalar field on a ball made of M concentric fuzzy spheres (arXiv:2309.00576).

The layer at radius r = N spacing is an N x N matrix, N = 1, ..., M, called `X1`, ..., `XM`. With Psi the block-diagonal matrix of all,

    S = 4 pi spacing^2 Tr r ( a Psi K Psi + b Psi^2 + c Psi^4 ),    K = [L_i, [L_i, .]] / r^2 - d^2/dr^2 - (2/r) d/dr.

K is minus the Laplace operator. The radial derivatives compare neighbouring layers through the coefficients of the same Y_lm,
and the field vanishes outside the ball. The quadratic part must be positive if c = 0.

Observables: `action`, divided by the number of variables; `virial`, exactly 1; `phi2`, the average of Psi^2 over the ball;
`phi`, |average of Psi| over the ball; `phi_outer` = |Tr X_M|/M. Both are large in the uniformly ordered phase.
```

### `GaugedQM(N, D=9, T=1.0, sites=16, mass2=0.0, myers=0.0, kinetic=simple, commutator=True, potential=None, fixed=None, gauged=True, traceless=None)`

```text
Gauged matrix quantum mechanics at temperature T: the bosonic BFSS and BMN models.

    S = N int_0^{1/T} dt Tr( 1/2 (D_t Xa)^2 - 1/4 [Xa,Xb]^2 + 1/2 mass2_a Xa^2
                             + (2i myers/3) eps_abc Xa Xb Xc )

in units where the 't Hooft coupling is one. The gauge field lives on the links of a
periodic time lattice. `kinetic="simple"` has O(a^2) errors. `"forward2"` is the difference
2x(t) - x(t+a)/2 - 3x(t-a)/2 used in some codes; in this bosonic model it gives <Tr X^2> an O(a)
error, so use it for comparisons.
`commutator=False` drops the quartic term: gauged harmonic oscillators, solvable exactly.

`potential` adds N^2 sum c prod Tr(w)/N to the Lagrangian, in the notation of `WordModel` with
A, B, C, ... for the first, second, third matrix. With `D=1` or `commutator=False` it can be the whole
potential. `gauged=False` removes the gauge field, so that all representations of SU(N) contribute.
`traceless=False` keeps the trace of each matrix (the default when `potential` is given); then every matrix
needs a mass or an even power of its own in the potential.
```

### `GrossWitten(N, lam)`

```text
One unitary matrix, S = -(N/lam) Tr(U + U^+) (Gross-Witten-Wadia); transition at lam = 2.
```

### `Model()`

```text
Base class. Subclasses set `N` and `fields` and implement `action_and_force`.
```

### `OneMatrix(N, coeffs=(0, 0, 0.5))`

```text
One Hermitian matrix, S = N Tr V(M) with V(x) = sum_k coeffs[k] x^k (coeffs[0] is x^0).
```

### `PolarizedIKKT(N, omega, **options)`

```text
IKKT model with the mass deformation that keeps 16 supersymmetries, in the normalisation of arXiv:2411.18678:

    S = Tr( -1/4 [X,X]^2 + 3 omega^2/64 X_i^2 + omega^2/64 X_p^2 + i omega/3 eps_ijk X_i X_j X_k + fermions ),

i = 1, 2, 3 and p = 4, ..., 10, for traceless X. Observables other than `dlogZ` = d log Z / d omega are those of
`SuperYangMills`, in terms of X / N^(1/4). The phase of the Pfaffian, left out here, is one only for N = 2.
```

### `SuperQM(N, D=9, T=1.0, sites=8, kinetic=simple, antiperiodic=True, fermions=rational, condition=100000.0, single=False, mass2=0.0, myers=0.0, fermion_mass=0.0)`

```text
Gauged matrix quantum mechanics with fermions: super Yang-Mills theory with D = 2, 3, 5 or 9 matrices.

S = N int dt Tr( 1/2 (D_t Xa)^2 - 1/4 [Xa,Xb]^2 ) - 1/2 log |det M|, with M from `AdjointFermion`.
D = 9 is the BFSS model. The phase of the Pfaffian is left out. `fermions="rational"` uses pseudofermions and a
rational approximation (RHMC); `condition` is the ratio of the largest to the smallest eigenvalue of M^+ M it
covers. `single=True` computes the forces in single precision, much faster on a GPU and still exact (the
accept step uses double precision).
`fermions="exact"` computes the determinant of the full matrix, of size 2(D-1) sites N^2: slow, for small
systems and for checks.

For D = 9, `mass2`, `myers` (see `GaugedQM`) and `fermion_mass` give the BMN model; `BMN` sets them.

The matrices can escape along commuting directions at finite N; watch `trX2`.
```

### `SuperYangMills(N, D=10, mass2=0.0, myers=0.0, fermion_mass=0.0, fermions=rational, condition=100000.0, single=False)`

```text
Super Yang-Mills matrix model with D = 4, 6 or 10 matrices (D = 10: IKKT, or IIB matrix model), Euclidean.

    S = N Tr( -1/4 [Xa,Xb]^2 + 1/2 mass2_a Xa^2 + (2i myers/3) eps_abc Xa Xb Xc ) - 1/2 log |det M|,

with M from `PointFermion`. D = 3 needs masses. The phase of the Pfaffian is left out; it
is one for D = 4, and for N = 2. `fermions`, `condition` and `single` are as in `SuperQM`.
Without masses Tr X^2 has a power-law tail that does not become steeper with N: `tail = 2(D - 3)` (hep-th/9902113).
```

### `WordModel(N, action, observe=(), fixed=None, traceless=False)`

```text
Hermitian matrices with a polynomial action written as words.

`WordModel(N, {"AA": 1/2, "BB": 1/2, "ABAB": -h, "AABB": h})` is
S = N Tr( A^2/2 + B^2/2 - h ABAB + h A^2 B^2 ). Each letter is one matrix. `|` separates traces:
`"AA|BB": c` adds c Tr(A^2) Tr(B^2), so that every term is of order N^2. In general
S = N^2 sum_terms c prod_i Tr(w_i)/N. Coefficients are real and the real part is taken.

`fixed` gives constant matrices, e.g. `fixed={"L": L}` for the action {"AALL": c}.
`observe` lists further words to record. Convergence of the integral is up to you.
```

### `YangMills(N, D, mass2=0.0, myers=0.0)`

```text
D-matrix Yang-Mills model (the bosonic part of IKKT for D=10).

    S = N Tr( -1/4 [Xa,Xb]^2 + 1/2 mass2_a Xa^2 + (2i myers/3) eps_abc Xa Xb Xc )

`mass2` is one number or one per matrix. `myers` acts on the first three matrices;
with it concentric fuzzy spheres are classical solutions, see `fuzzy_spheres`.

Without a mass the distribution of Tr X^2 has a power-law tail, P(R) ~ R^(-tail-1) for R^2 = Tr X^2, from
configurations with some eigenvalues far away. The integral exists only for tail > 0, <Tr X^2> for
tail > 2, and its error bar for tail > 4. `model.tail` holds the number.
```

### `LatticeGauge(N, shape, lam, twist=0)`

```text
SU(N) lattice gauge theory on a periodic lattice of `shape` sites, optionally twisted.

    S = -sum_x sum_{a<b} N/lam_ab 2 Re( z_ab Tr U_a(x) U_b(x+a) U_a(x+b)^+ U_b(x)^+ ),   z_ab = exp(2 pi i twist_ab / N)

A direction of length 1 is reduced: `shape=(1, 1, 1, 1)` is the model of `EguchiKawai`, `(8, 8, 1, 1)` keeps
two directions, and `(8, 8, 8, 4)` is the usual Wilson action, with lam = 2 N^2 / beta.

`lam` is the lattice 't Hooft coupling, one number or a symmetric D x D matrix with one value for each plane (for
different lattice spacings in different directions). `twist` is an integer or an antisymmetric integer matrix;
the factor z_ab stands at every plaquette of the plane.

Observables: `plaquette`, the average of Re(z Tr P)/N over all planes; `plaquette_ab` for each plane if they are not all
equivalent; `loop_a`, the average of |Tr W|/N over the closed straight lines W in direction a = 1, ..., D. It is of order
1/N as long as the center symmetry is not broken, which reduction needs.
```

### `BFSS(N, T=1.0, sites=16, D=9, kinetic=simple, fermions=None, **options)`

```text
BFSS model. Bosonic (`GaugedQM`) unless `fermions` is "rational" or "exact" (`SuperQM`).
```

### `BMN(N, mu, T=1.0, sites=16, kinetic=simple, fermions=None, **options)`

```text
BMN (plane-wave) model. Bosonic unless `fermions` is "rational" or "exact" (`SuperQM`).

Masses mu (three matrices), mu/2 (six) and 3 mu/4 (fermions), cubic term i mu eps_abc Tr Xa Xb Xc.
```

## Complex actions

### `langevin(model, time=100.0, chains=8, warmup=None, *, step=0.01, interval=0.1, cooling=1, max_change=0.1, seed=None, start=None)`

```text
Complex Langevin run. Records the observables `time / interval` times in each chain.

Time is measured in units in which a typical matrix element forgets its value after a time of order one.
`step` is the largest step; it is reduced, for each chain separately, where the drift would change the fields by more
than `max_change`. The integrator is of second order, but compare two values of `step`. `cooling` is the number of
gauge cooling steps after each step. `warmup` (default time/4) is dropped. `start` is a previous result or a state
with a chain axis in front; without it a run starts from small random Hermitian or from unit matrices.
```

### `LangevinSamples(model, data, drift, norm, step, interval, mean_step, state, rng_state = None)`

```text
Result of `langevin`. `s["trX2"]` is a `ComplexEstimate`; `s.data` holds the series.
```

### `ComplexModel()`

```text
Base class. Subclasses set `N` and `fields` and implement `drift` and `observables`.

`drift(state)` returns the force, defined as in `Model` by dS = Tr(F dX) or, for U -> exp(i eps p) U,
by dS = eps Tr(F p). It must be a holomorphic function: no conjugate and no U^+, only the inverse of U.
```

### `ComplexYangMills(N, D, coupling=1.0, mass2=0.0, myers=0.0, fermions=False, fermion_mass=0.0)`

```text
Yang-Mills matrix model with complex couplings, with or without fermions.

    S = N Tr( -1/4 sum_ab coupling_ab [Xa,Xb]^2 + 1/2 sum_a mass2_a Xa^2 + (2i myers/3) eps_abc Xa Xb Xc ) - log Pf M

`coupling` is a number or a symmetric D x D matrix, `mass2` a number or one per matrix. With `fermions=True`
(D = 4, 6, 10) M is the operator of `PointFermion`, and the Pfaffian keeps its phase; the
cost grows like N^6. `fermion_mass` may be a number, multiplying -i gamma_1 gamma_2 gamma_3 (D = 10).
```

### `LorentzianYangMills(N, D=10, gamma=1.0, eps=0.1)`

```text
Yang-Mills matrix model with one timelike matrix, weight exp(iS). The first matrix is the time A0.

    S = N Tr( 1/2 [A0,Ai]^2 - 1/4 [Ai,Aj]^2 + gamma/2 ( e^{i eps} A0^2 - e^{-i eps} Ai^2 ) )

`gamma` > 0 is a Lorentz-invariant mass and 0 < `eps` < pi a rotation that makes the integral converge; the model is the
limit eps -> 0, then gamma -> 0. D = 10 is the bosonic part of the Lorentzian IKKT (type IIB) model. `exact()` knows
<tr X^2> for N = 2 where the weight does not oscillate too strongly, for example gamma = 4, eps = 0.8.
```

### `ComplexPolarizedIKKT(N, omega)`

```text
`PolarizedIKKT` with the phase of the Pfaffian, for `langevin`.
```

### `ComplexGrossWitten(N, b1, b2)`

```text
One unitary matrix, S = -(N/2) ( b1 Tr U + b2 Tr U^-1 ), real only for b2 = conj(b1). U(N).

b1 = b2 = 2/lam is `GrossWitten`.
```

## Hamiltonian and bootstrap

### `lowest_states(N, D, mass2=0.0, myers=0.0, *, cutoff=10, levels=4, fermions=False, omega=None, seed=0)`

```text
Lowest gauge-invariant states of H = Tr( 1/2 P^2 + 1/2 mass2_a X^2 - 1/4N [X,X]^2 + ... ), the model `GaugedQM`.

Meant for N = 2 with D = 2 or 3 and N = 3 with D = 2. `cutoff` limits the number of oscillator quanta; compare two values.
`omega` is the frequency of the basis (default: a rough guess of the best one).

`fermions=True` (D = 2, mass2 = mu^2 > 0) is the supersymmetric model with two supercharges called minimal BMN (Eq. 6.3 of
hep-th/0601063 as written in arXiv:2108.02942): a complex fermion of energy 3 mu / 2 with a Yukawa coupling. Its zero-point
energy is subtracted, so that the lowest energy is zero.
```

### `States(energy, trX2, casimir, cutoff, size)`

```text
Result of `lowest_states`, lowest energy first.
```

### `quartic_bounds(m2, g, size=8, tol=1e-10)`

```text
(lower, upper) bound on tr M^2 for S = N Tr( m2/2 M^2 + g M^4 ), g > 0, in the symmetric phase at N = infinity.

`size` is the size of the matrix of moments tr M^(i+j) that must be positive. All moments follow from tr M^2.
When rounding errors set in at a smaller size, at weak coupling, the bounds from the last size that works are returned.
```

### `word_bounds(action, observable, length=3, sense=both, solver=CLARABEL, **options)`

```text
Bounds on tr(w) = Tr(w)/N at N = infinity for S = N^2 sum_w c_w tr(w), in the notation of `WordModel`.

`action` is a dictionary such as `{"AA": 0.5, "BB": 0.5, "AAAA": 0.25, "BBBB": 0.25, "AABB": 1, "ABAB": -1}` with real
coefficients, single traces only. `length` is the largest length of the words in the positive matrix; the size of the
problem grows exponentially with it. Expectation values odd in a letter are taken as zero if the action is even in it, and
letters that can be exchanged are treated alike: bounds for the symmetric phase.

Needs cvxpy (`pip install matrixmc[bootstrap]`). Returns (lower, upper), or one of them for `sense` "lower" or "upper".
The numbers are as accurate as the solver, about 1e-6.
```

## Fields

### `Hermitian(shape = (), traceless = False, scale = 1.0, N: int | None = None)`

```text
A set of Hermitian matrices. `shape` holds the labels, e.g. `(D,)` or `(sites, D)`. `N` is for models with
matrices of different sizes.
```

### `Unitary(shape = (), special = False, scale = 1.0)`

```text
A set of unitary matrices (`special=True` keeps the determinant fixed).
```

## Analysis

### `Estimate(value, error, tau, n)`

```text
Mean, standard error and integrated autocorrelation time (in recorded steps; 0.5 = none).
```

### `estimate(data, c=5.0)`

```text
Mean and error of a time series of shape `(steps,)` or `(steps, chains)`.

Gamma method (Wolff, hep-lat/0306017) with the window W >= c tau (Madras and Sokal). It misses rare
transitions between long-lived states. If the chains disagree, the error is therefore taken from the scatter
of their means, and tau is the value that corresponds to it.
The error comes out too small if the series is shorter than about 50 tau.
```

### `jackknife(f, *data, blocks=20)`

```text
Error of `f(mean of data1, mean of data2, ...)` by a blocked jackknife over time.
```

### `Branes(X, V, spread)`

```text
Matrices in the maximally diagonal gauge.
```

### `maximally_diagonalize(X, restarts=2, tol=1e-09, max_sweeps=2000, seed=0)`

```text
Rotate each configuration to maximise sum_a sum_i (Xa_ii)^2.

`X` has shape `(configs, D, N, N)` or `(D, N, N)`. The search starts from the given gauge
and from `restarts - 1` random ones; the best maximum is kept and `Branes.spread` tells how well they agreed.
Each search stops when a sweep over all pairs increases the sum by less than `tol` of its value.
```

### `radial_density(r, D, bins)`

```text
rho(r) normalised so that its integral over R^D is one. Returns bin centres and rho.
```

### `time_correlator(state)`

```text
Two-point function (1/N) Tr X(t0) W X(t0 + k a) W^+, averaged over t0.

W is the product of the k links from t0 to t0 + k a. In a gauged model the result is gauge invariant but
not periodic in k, because the way back around the circle is a different path.

`state` is a dictionary with "X" of shape `(chains, sites, D, N, N)` and, for a gauged model, "U".
Returns an array of shape `(chains, sites, D)` for k = 0, 1, ..., sites - 1.
```

### `holonomy(U)`

```text
Ordered product of the links around the time circle, shape `(chains, N, N)`.
```

## Tools

### `split_sites(backend=None)`

```text
Let `sample` share the time lattice among the processes started by torchrun. Returns the rank.

`seed` and `start` of the first process are used by all.

It applies to `GaugedQM` and to `SuperQM` with `fermions="rational"`, with
`backend="torch"`. `backend` is passed to torch.distributed; by default nccl is used for `device="cuda"` and gloo for the CPU.
```

### `fuzzy_spheres(model, sizes, chains=1)`

```text
Start for `sample`: concentric fuzzy spheres, the block-diagonal classical solution of a model with a Myers term.

`sizes` lists the dimensions of the blocks and must add up to N, e.g. `[N]` for one sphere, `[N-1, 1]`.
```

### `spin_matrices(N)`

```text
The three generators J_a of the spin (N-1)/2 representation, [J_a, J_b] = i eps_abc J_c.
```

## Exact results, `matrixmc.exact`

### `exact.one_matrix(N, coeffs, kmax=6)`

```text
<Tr M^k>/N for k = 0..kmax in the model S = N Tr V(M), from orthogonal polynomials.
```

### `exact.one_matrix_density(N, coeffs)`

```text
Exact eigenvalue density of the one-matrix model: returns (x, rho) with integral one.
```

### `exact.gross_witten(N, lam)`

```text
<Tr U>/N in the Gross-Witten-Wadia model at finite N, from orthogonal polynomials on the circle.
```

### `exact.gross_witten_planar(lam)`

```text
Large-N limit of `gross_witten`.
```

### `exact.eguchi_kawai_su2(lam, twist=0)`

```text
Mean plaquette of the D=2 Eguchi-Kawai model for N = 2.

Characters integrate to int dU dV chi_r(U V U^+ V^+) = 1/d_r, so Z(k) = sum_n I_n(4k)/(2k) with k = 2/lam.
```

### `exact.lattice_gauge_su2(lam, plaquettes, twist=0)`

```text
Mean plaquette of SU(2) lattice gauge theory in two dimensions on a periodic lattice with this number of plaquettes.

The weight of a plaquette is sum_n n a_n chi_n with a_n = 2 I_n(x)/x and x = 8/lam, and gluing the plaquettes to a torus
leaves Z = sum_n a_n^plaquettes.
```

### `exact.gauged_oscillator(N, D, T, sites, mass, kinetic=simple, grid=None)`

```text
D gauged harmonic oscillators in the adjoint of SU(N), N = 2 or 3, on the time lattice.

The matrices are integrated out by hand; what is left is the integral over the
holonomy eigenvalues, done here by quadrature. Exact at finite lattice spacing.
```

### `exact.yang_mills_su2(D)`

```text
<Tr X^2>/N of the massless Yang-Mills model for N = 2 and D >= 7 (it is infinite for D = 5, 6).

X_a = x_a . sigma/2; the integral depends only on the eigenvalues a > b > c of the 3x3 matrix sum_a x_a x_a^T.
The overall scale is integrated by hand, the two ratios numerically.
```

### `exact.one_matrix_qm(N, coeffs, T, sites, points=500)`

```text
Gauged quantum mechanics of one Hermitian matrix, L = N Tr( M'^2/2 + V(M) ), on the time lattice.

After integrating out the gauge field the eigenvalues are N free fermions, so everything follows from the
one-particle transfer matrix. Exact at finite N, temperature and lattice spacing.
```

### `exact.polarized_ikkt(N, omega)`

```text
d log Z / d omega of the polarized IKKT model for traceless matrices, N = 2 or 3.

Z is the sum over representations of SU(2) from supersymmetric localization, arXiv:2411.18678. It includes the phase
of the Pfaffian.
```

### `exact.gross_witten_complex(N, b1, b2)`

```text
U(N) integral with S = -(N/2)(b1 Tr U + b2 Tr U^-1): <tr U>, <tr U^-1>, tr = Tr/N.

Raises ValueError where rounding errors spoil the result (complex b1 b2 with large N or large |b1 b2|).
```

### `exact.yang_mills_su2_complex(D, c0, c1, m0, m1, points=60)`

```text
SU(2) Yang-Mills integral with one special matrix: <tr X_1^2> and sum_{a>1} <tr X_a^2>, tr = Tr/N, D >= 4.

S = 2 Tr(-1/4 sum c_ab [Xa,Xb]^2 + 1/2 m_a Xa^2) with c = c0 for pairs with X_1 and c1 for the others, masses m0 and m1.
Done as an integral over the eigenvalues of the 3 x 3 matrix sum_{a>1} x_a x_a^T, on a rotated contour, with two numbers
of points. Raises ValueError if they differ by more than 1e-4: weights that oscillate strongly need another method.
```

### `exact.eguchi_kawai_su2_adjoint(lam, kappa, flavors=1, twist=0, points=24)`

```text
Average plaquette of `AdjointEguchiKawai` for N = 2 and D = 2, by numerical integration.

Raises ValueError if `points` is not enough, as for small lam.
```
