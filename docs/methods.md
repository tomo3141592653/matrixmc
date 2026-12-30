# Other methods

Hybrid Monte Carlo needs a positive weight and gives thermal averages. This page describes the other methods in the package:
[complex Langevin](#complex-actions) for complex weights, [diagonalisation](#states-from-the-hamiltonian) for energy levels and
[bootstrap bounds](#bootstrap-bounds) for N = ∞. It ends with the [C and Fortran code](#c-and-fortran) and
[several GPUs](#several-gpus-or-computers).

## Complex actions

`langevin` samples models whose weight exp(−S) is not positive, by a stochastic process in complexified matrices.

```python
import matrixmc as mm

m = mm.ComplexGrossWitten(4, b1=0.6 + 0.2j, b2=0.6)
s = mm.langevin(m, time=20, chains=50, step=0.02, seed=1)
print(s)
```

| model | |
|---|---|
| `ComplexYangMills(N, D, coupling, mass2, myers, fermions, fermion_mass)` | Yang–Mills with complex couplings; the fermions keep the phase of the Pfaffian |
| `LorentzianYangMills(N, D, gamma, eps)` | weight exp(iS), one timelike matrix; D = 10 is the bosonic part of the Lorentzian IKKT model |
| `ComplexPolarizedIKKT(N, omega)` | polarized IKKT with the phase |
| `ComplexGrossWitten(N, b1, b2)` | one unitary matrix with a complex potential |

**The method can converge to a wrong answer.** Do not use a result when `print(s)` shows a line with `!`. The program tests whether large drifts are
rarer than any power of their size, the criterion of Nagata, Nishimura and Shimasaki (arXiv:1606.07627), whether the virial theorem holds, and whether the
matrices keep moving away from Hermitian or unitary ones. In our tests on solvable models, wrong results came with a warning. That is no guarantee for other models. The step size gives an error of second order: compare two values
of `step`.

For a model of your own, subclass `mm.ComplexModel` and give `drift(state)`. It must be holomorphic: use the inverse of U, never U⁺ or a
complex conjugate.

Known limit: `ComplexPolarizedIKKT` at N = 3 is not confirmed: short runs depend on the starting point, and the program warns. See [Validation](validation.md).

## States from the Hamiltonian

`lowest_states` diagonalises the Hamiltonian of small matrix quantum mechanics in a truncated oscillator basis and returns the
gauge-invariant states.

```python
a = mm.lowest_states(N=2, D=2, mass2=1.0, cutoff=8)
b = mm.lowest_states(N=2, D=2, mass2=1.0, cutoff=10)
b.energy, b.trX2            # E, not divided by N^2, and <Tr X^2>/N
b.thermal_energy(T=0.3)     # to compare with GaugedQM at low temperature: energy = E/N^2
```

Without fermions the energies are upper bounds that fall as `cutoff` grows, so the difference between two cutoffs shows the
accuracy. The basis grows quickly: N = 2 with D = 2 or 3 is comfortable, N = 3 with D = 2 works up to `cutoff` = 7, and BFSS with nine matrices is out of reach.

`fermions=True` with D = 2 is the minimal BMN model with two supercharges, whose ground state has zero energy:

```python
susy = mm.lowest_states(2, 2, mass2=1.0, cutoff=6, fermions=True)
```

## Bootstrap bounds

Loop equations and the positivity of ⟨tr O⁺O⟩ give lower and upper bounds at N = ∞. They are rigorous up to the accuracy of the numerics.

```python
mm.quartic_bounds(m2=1.0, g=1.0)        # tr M^2 for S = N Tr( M^2/2 + M^4 ); exact 0.3125
```

`word_bounds` treats several matrices, in the notation of `WordModel`. It needs `pip install cvxpy`.

```
action = {"AA": 0.5, "BB": 0.5, "AAAA": 0.25, "BBBB": 0.25, "AABB": 1, "ABAB": -1}
mm.word_bounds(action, "AA", length=5)     # (0.41996, 0.42853); published value 0.421784
```

`length` = 6 gives (0.42037, 0.42238) in 15 seconds. `length` = 7 needs several gigabytes. For one matrix use `quartic_bounds`: it
solves the quadratic loop equations exactly, while `word_bounds` relaxes them and stays far from the exact value.

Both assume the symmetric phase: averages that are odd under a symmetry of the action are set to zero.

## C and Fortran

`backend="c"` runs the molecular dynamics of `YangMills` and `GaugedQM` models (including `BFSS` and `BMN`) in C. With fermions
(`SuperQM`, `SuperYangMills`, `PolarizedIKKT`, `AdjointEguchiKawai`, all with `fermions="rational"`) it runs the conjugate gradient solver and the forces in C:

```
s = mm.sample(mm.BFSS(8, T=1.0, sites=8), n=1000, backend="c")
```

The chains are those of `backend="numpy"` until rounding errors, which grow along the chain, become visible. The source is compiled on first use, so a C compiler must be installed.
`OMP_NUM_THREADS` sets the number of threads. Models with a `potential`, with `commutator=False` or with `fermions="exact"` are not supported.
The threads share the chains. For the models without time, up to 8 chains run together on one thread, so use more than 8 chains with several threads.
The compiled file is kept in `~/.cache/matrixmc`; if you set `MATRIXMC_CACHE`, choose a directory that only you can write to.

Time per force evaluation compared with NumPy (BFSS, 8 sites, 8 chains, Ryzen 5 3600 that was also doing other work):

| N | 1 thread | 4 threads |
|---|---|---|
| 2 | 4.8 times faster | 15 |
| 3 | 6.8 | 16 |
| 4 | 6.5 | 17 |
| 8 | 3.9 | 9 |
| 16 | 1.5 | 4 |

With fermions, time per trajectory on one thread of the same machine, double precision:

| model | chains | faster than NumPy |
|---|---|---|
| BFSS with a mass, N = 3, 8 sites | 1 | 15 times |
| polarized IKKT, N = 4 | 8 | 6 |
| Eguchi–Kawai with adjoint fermions, D = 4, N = 6 | 4 | 3 |

`single=True` in the model runs the forces in single precision, where the solver is about twice as fast.

The same source works without Python. `matrixmc.h` declares the action, the forces, the integrator, a small hybrid Monte Carlo
program for bosons, and the solver and forces for fermions (there is no complete C program with fermions), and `matrixmc.f90` is a Fortran module for it. Fortran sees the transposed matrices; the comment at the top of the module says what this means. `python -c "import matrixmc.native as n; print(n.source())"` prints where they are.
`examples/native` has a complete BFSS program in each language and a Makefile.

## Several GPUs or computers

For one large system the time lattice can be shared among processes, each of which holds a part of the sites:

```
# run.py
import matrixmc as mm
rank = mm.split_sites()
model = mm.BFSS(16, T=0.5, sites=32, fermions="rational", single=True)
s = mm.sample(model, n=1000, seed=1, backend="torch", device="cuda")
if rank == 0:
    print(s)
```

```
torchrun --nproc-per-node 4 run.py
```

The number of sites must be a multiple of the number of processes. It works for `GaugedQM` and, with `fermions="rational"`, for supersymmetric
quantum mechanics. Two CPU processes reproduce the chains of one process in the tests. All processes use the `seed` and `start` of the first. **It has not been run on several GPUs yet**, and we have
no timings. For many independent chains, start separate runs with different seeds instead.
