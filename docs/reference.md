# Reference

Generated from the docstrings by `docs/make_reference.py`.

## Running

### `sample(model, n=1000, chains=8, warmup=None, seed=None, start=None, *, length=None, step_size=None, target=None, integrator=None, keep_every=None, backend=None, device=None, progress=False)`

```text
Draw `n` trajectories in each of `chains` independent chains.

`step_size` (0.1 if not given) is only the first guess: it is tuned during `warmup` (default n//4, at
least 100) to the acceptance `target` (default 0.8, or 0.97 where the matrices have heavy tails, because a
larger step cannot enter the tail) and then frozen; with `warmup=0` it is used as it is.
`length` is the mean trajectory length (default 1); each trajectory is up to 20% shorter or longer, which
avoids periodic orbits. `integrator` is "omelyan" (default) or "leapfrog", `backend` "numpy" or "torch",
`device` "cpu" (default) or "cuda".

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

### `BFSS(N, T=1.0, sites=16, D=9, kinetic=simple, fermions=None, **options)`

```text
BFSS model. Bosonic (`GaugedQM`) unless `fermions` is "rational" or "exact" (`SuperQM`).
```

### `BMN(N, mu, T=1.0, sites=16, kinetic=simple, fermions=None, **options)`

```text
BMN (plane-wave) model. Bosonic unless `fermions` is "rational" or "exact" (`SuperQM`).

Masses mu (three matrices), mu/2 (six) and 3 mu/4 (fermions), cubic term i mu eps_abc Tr Xa Xb Xc.
```

## Fields

### `Hermitian(shape = (), traceless = False, scale = 1.0)`

```text
A set of Hermitian matrices. `shape` holds the labels, e.g. `(D,)` or `(sites, D)`.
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
