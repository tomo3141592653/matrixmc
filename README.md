# matrixmc

Monte Carlo for matrix models in Python: Yang–Mills (bosonic IKKT), BFSS and BMN at finite temperature,
Eguchi–Kawai, fuzzy spheres, and one-, two- and many-matrix models.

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
| `EguchiKawai(N, D, lam, twist)` | reduced lattice gauge theory, unitary matrices, twisted or not |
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
`mm.fuzzy_spheres` starts a run from concentric fuzzy spheres, `mm.time_correlator` gives two-point functions in time.

The notebooks in `examples/` cover each area in a few cells: a [quick start](examples/01_quickstart.ipynb),
[brane positions](examples/02_brane_positions.ipynb), [BFSS and BMN](examples/03_bfss.ipynb), and
[models from papers of 2025–26](examples/04_recent_papers.ipynb).

## Checks

`pytest` runs in about a minute. It compares every force with numerical derivatives, checks reversibility, step-size
scaling, gauge invariance and agreement of the NumPy and PyTorch code, and compares simulations with exact finite-*N*
results. Against published numbers:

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

## Not included, and where to find it

There are no fermions here. For the IKKT model with fermions and its polarised deformations use
[matrix-hmc](https://github.com/harish02murali/matrix-hmc) (PyTorch). For supersymmetric BFSS/BMN use
[SYM1DMMMT](https://github.com/gbergner/SYM1DMMMT) (Fortran) or [susy](https://github.com/daschaich/susy) (C), which also covers
higher-dimensional theories. R. G. Jha's [lectures](https://arxiv.org/abs/2111.02410) are a good introduction with short scripts.

## References

The code was written from the formulas in these papers.

* T. Hotta, J. Nishimura, A. Tsuchiya, *Dynamical aspects of large N reduced models*, hep-th/9811220
* T. Azeyanagi, M. Hanada, T. Hirata, H. Shimada, *On the shape of a D-brane bound state and its topology change*, arXiv:0901.4073
* N. Kawahara, J. Nishimura, S. Takeuchi, *Phase structure of matrix quantum mechanics at finite temperature*, arXiv:0706.3517
* E. Rinaldi et al., *Matrix model simulations using quantum computing, deep learning, and lattice Monte Carlo*, arXiv:2108.02942
* V. Kazakov, Z. Zheng, *Analytic and numerical bootstrap for one-matrix model and "unsolvable" two-matrix model*, arXiv:2108.04830
* U. Wolff, *Monte Carlo errors with less errors*, hep-lat/0306017

We compared results with M. Hanada's public
[bosonic matrix model code](https://github.com/masanorihanada/bosonic_matrix_model); no code was taken from it.

MIT license.
