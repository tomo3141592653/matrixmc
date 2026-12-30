# matrixmc

Matrix models in Python: Monte Carlo for Yang–Mills and IKKT integrals, BFSS and BMN at finite temperature and Eguchi–Kawai,
with and without fermions, for fuzzy spheres, and for one-, two- and many-matrix models. Complex Langevin for complex actions, energy levels
from the Hamiltonian and bootstrap bounds are included. [What it can and cannot do](#what-it-can-and-cannot-do) is listed below.

```python
import matrixmc as mm

s = mm.sample(mm.YangMills(N=8, D=4), n=1000, chains=16, seed=1)
print(s)
```

```
                        mean     tau         exact   pull
action            0.9828(15)     1.2      0.984375   -1.0
trF2              3.9310(62)     1.2
virial            0.9984(16)     1.2             1   -1.0
trX2              2.2065(28)     1.5
16 chains x 1000 trajectories, acceptance 0.84, <exp(-dH)> = 1.0005(41)
```

You get many chains at once, a tuned step size, error bars that include autocorrelation, and the exact
finite-*N* value wherever one is known.

The [guide](docs/index.md) has [a tour of the models](docs/physics.md) with their physics and the papers to read, and explains how to read the results, fermions, and how to add a model of your own.

## Install

```
pip install "git+https://github.com/tomo3141592653/matrixmc"
pip install "matrixmc[torch] @ git+https://github.com/tomo3141592653/matrixmc"   # adds automatic differentiation and GPUs
```

## Models

| | |
|---|---|
| `YangMills(N, D, mass2, myers)` | S = N Tr(−¼[X,X]² + ½m²X² + (2iα/3) ε XXX); fuzzy spheres with `myers` |
| `BFSS(N, T, sites)`, `BMN(N, mu, T, sites)` | bosonic parts, gauge field on a periodic time lattice |
| `GaugedQM(N, D, T, sites, mass2, myers, potential, gauged)` | any number of matrices and masses, any polynomial potential, with or without the gauge field |
| `BFSS(..., fermions="rational")`, `BMN(..., fermions="rational")` | the supersymmetric models (RHMC, without the phase of the Pfaffian); [what has been compared](docs/validation.md#quantum-mechanics-with-fermions) |
| `SuperYangMills(N, D)`, `PolarizedIKKT(N, omega)` | super Yang–Mills integrals with D = 4, 6, 10 (IKKT) and the polarized IKKT model |
| `EguchiKawai(N, D, lam, twist)` | reduced lattice gauge theory, unitary matrices, twisted or not |
| `LatticeGauge(N, shape, lam, twist)` | the same with only some directions reduced: `(8, 8, 1, 1)`; also the usual Wilson action on a small lattice |
| `AdjointEguchiKawai(N, D, lam, kappa, flavors)` | Eguchi–Kawai with adjoint Wilson fermions, D = 2, 3, 4 |
| `ComplexYangMills`, `LorentzianYangMills`, `ComplexPolarizedIKKT`, `ComplexGrossWitten` | complex actions, sampled with `mm.langevin` |
| `FuzzyOnion(M, a, b, c)` | scalar field on a ball of concentric fuzzy spheres, matrices of sizes 1 to M |
| `OneMatrix(N, coeffs)`, `GrossWitten(N, lam)` | exactly solvable; good for learning and testing |
| `WordModel(N, {"AA": 0.5, "BB": 0.5, "ABAB": -h, "AABB": h})` | any polynomial in Hermitian matrices, no derivatives to work out; `"AA\|BB"` is a product of traces, `fixed=` adds constant matrices |
| `CustomModel(N, fields, action)` | any action of Hermitian and unitary matrices written in PyTorch |

```python
s["trX2"]                                # value, error, autocorrelation time
s.data["trX2"]                           # the raw series, shape (trajectories, chains)
s = mm.sample(model, n=1000, start=s)    # continue
s.save("run.npz"); s = mm.load("run.npz", model)
s = mm.sample(model, keep_every=10)      # keep configurations: s.flat("X")
s = mm.sample(model, backend="torch", device="cuda")
```

`mm.maximally_diagonalize` finds D-brane positions from non-commuting matrices (arXiv:0901.4073).
`mm.lowest_states` gives energy levels of small systems from the Hamiltonian, `mm.quartic_bounds` and `mm.word_bounds` give bootstrap bounds at N = ∞, and
`backend="c"` runs Yang–Mills models and quantum mechanics in C, with and without fermions; C and Fortran programs can call the same code. See [Other methods](docs/methods.md).
`mm.fuzzy_spheres` starts a run from concentric fuzzy spheres, `mm.time_correlator` gives two-point functions in time.

The notebooks in `examples/` cover each area in a few cells: a [quick start](examples/01_quickstart.ipynb),
[brane positions](examples/02_brane_positions.ipynb), [BFSS and BMN](examples/03_bfss.ipynb), and
[models from papers of 2025–26](examples/04_recent_papers.ipynb).

## Checks

`pytest` compares every force with numerical derivatives and simulations with exact finite-*N* results. Longer runs against published
numbers, bosonic and with fermions, are in [docs/validation.md](docs/validation.md).

![Comparison with arXiv:0901.4073](docs/branes.png)

Lines: figures of arXiv:0901.4073. Points: matrixmc.

## Things to know

* **Look at `virial`, `<exp(-dH)>` and lines starting with `!`.** The first two must be 1 within errors. `print(s)` adds a
  line with `!` when the series is short, chains disagree or a chain was stuck. None of this proves that a run is right.
* **Lattice spacing.** The default time derivative has O(a²) errors. `kinetic="forward2"` is there to compare with codes
  that use the difference 2x(t) − ½x(t+a) − 3⁄2 x(t−a); in the bosonic model it gives ⟨Tr X²⟩ an O(a) error.
* **Heavy tails.** Yang–Mills integrals without a mass converge only for D=3 with N≥4, D=4 with N≥3, D≥5 with N≥2.
  Close to that limit Tr X² has a power-law tail (`model.tail`): its mean or variance can be infinite, and too large a step
  never enters the tail while `virial` still looks fine. The package then tunes to 97% acceptance, leaves out infinite
  means and says so.
* **Metastability.** Fuzzy spheres and first-order transitions can trap a chain. Compare `start="cold"`, `"hot"` and
  a state of your own.

## Speed

One force evaluation of the bosonic BFSS model, D=9, 8 sites, milliseconds (`benchmarks/force.py`;
one core of a Ryzen 5 3600, GeForce RTX 2060, double precision, on a machine that was also doing other work):

| N | NumPy, one chain | GPU, per chain |
|---|---|---|
| 4 | 0.3 | 0.22 (many chains at once) |
| 8 | 0.7 | 0.64 (many chains at once) |
| 16 | 4.4 | 2.2 |
| 32 | 23–33 | 3.5 |

## What it can and cannot do

| | |
|---|---|
| bosonic matrix integrals and quantum mechanics | yes |
| fermions in the adjoint representation, weight \|Pf M\| | yes |
| phase of the Pfaffian | only for small matrices, as a measurement |
| complex actions (complex Langevin) | yes, where the method converges; it can fail, and the program tests for it |
| Lorentzian IKKT | bosonic part, with a mass and a rotation angle; not the limits without them |
| Eguchi–Kawai with adjoint fermions | yes; not yet compared with published values |
| partial reduction (some directions on a lattice) | yes, without fermions |
| energy levels from the Hamiltonian | N = 2, and N = 3 with two matrices |
| bootstrap bounds | one matrix with a quartic potential; several matrices with single-trace actions; no quantum mechanics |
| C and Fortran | Yang–Mills and quantum mechanics; the solver and the forces of fermions |
| one system spread over several GPUs or machines | written and tested with two CPU processes, not yet on several GPUs |

Other programs: [SYM1DMMMT](https://github.com/gbergner/SYM1DMMMT) (Fortran, BFSS/BMN on clusters and GPUs),
[susy](https://github.com/daschaich/susy) (C, supersymmetric lattice theories in 0+1 and more dimensions),
[matrix-hmc](https://github.com/harish02murali/matrix-hmc) (PyTorch, IKKT and polarised deformations). R. G. Jha's
[lectures](https://arxiv.org/abs/2111.02410) are a good introduction with short scripts.

## References

The code was written from the formulas in these papers.

* T. Hotta, J. Nishimura, A. Tsuchiya, *Dynamical aspects of large N reduced models*, hep-th/9811220
* T. Azeyanagi, M. Hanada, T. Hirata, H. Shimada, *On the shape of a D-brane bound state and its topology change*, arXiv:0901.4073
* N. Kawahara, J. Nishimura, S. Takeuchi, *Phase structure of matrix quantum mechanics at finite temperature*, arXiv:0706.3517
* E. Rinaldi et al., *Matrix model simulations using quantum computing, deep learning, and lattice Monte Carlo*, arXiv:2108.02942
* V. Kazakov, Z. Zheng, *Analytic and numerical bootstrap for one-matrix model and "unsolvable" two-matrix model*, arXiv:2108.04830
* E. Berkowitz et al., *Precision lattice test of the gauge/gravity duality at large-N*, arXiv:1606.04951
* S. Pateloudis et al., *Precision test of gauge/gravity duality in D0-brane matrix model at low temperature*, arXiv:2210.04881
* S. Komatsu, A. Martina, J. Penedones, A. Vuignier, X. Zhao, *Einstein gravity from a matrix integral, Part II*, arXiv:2411.18678
* K. Nagata, J. Nishimura, S. Shimasaki, *Argument for justification of the complex Langevin method and the condition for correct convergence*, arXiv:1606.07627
* P. D. Anderson, M. Kruczenski, *Loop equations and bootstrap methods in the lattice*, arXiv:1612.08140
* H. W. Lin, *Bootstraps to strings: solving random matrix models with positivity*, arXiv:2002.08387
* S. Kováčik, J. Tekel, *Fuzzy onion as a matrix model*, arXiv:2309.00576
* U. Wolff, *Monte Carlo errors with less errors*, hep-lat/0306017

We compared results with M. Hanada's public
[bosonic matrix model code](https://github.com/masanorihanada/bosonic_matrix_model); no code was taken from it.

MIT license.
