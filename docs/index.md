# matrixmc guide

| page | |
|---|---|
| this page | first run, choosing the run parameters |
| [A tour of the models](physics.md) | what each model is for, known phases, pitfalls, papers |
| [Models](models.md) | actions, normalisations, observables, which model to use |
| [Reading the results](results.md) | error bars, warnings, how a wrong run looks |
| [Fermions](fermions.md) | supersymmetric BFSS, BMN and IKKT: algorithm, sign problem, flat directions |
| [Other methods](methods.md) | complex actions, energy levels, bootstrap bounds, C and Fortran, several GPUs |
| [Your own model](extending.md) | polynomial actions, any action in PyTorch, writing a model class |
| [Validation](validation.md) | every comparison with an exact or published number |
| [Reference](reference.md) | all public classes and functions |

The code blocks on these pages are run by the test suite.

## First run

```python
import matrixmc as mm

model = mm.YangMills(N=4, D=4)
s = mm.sample(model, n=300, chains=8, seed=1)
print(s)
```

`n` is the number of trajectories recorded in each chain. All chains run at the same time as one array operation, so 8 chains
cost much less than 8 runs. Their agreement is also a check, which one long chain cannot give.

```python
e = s["trX2"]
e.value, e.error, e.tau      # mean, standard error, autocorrelation time in trajectories
s.data["trX2"]               # the series, shape (trajectories, chains)
```

For a function of several averages, such as a susceptibility, use the jackknife:

```python
import numpy as np

x = s.data["trX2"]
chi = mm.jackknife(lambda a, b: a - b**2, x**2, x)
```

## Continue, save, keep configurations

```python
s = mm.sample(model, n=100, start=s)          # continues the chains; the result holds only the new part
s.save("run.npz")
s = mm.load("run.npz", model)
s = mm.sample(model, n=100, start=s, keep_every=20)
X = s.flat("X")                               # shape (configurations, D, N, N)
```

## Run parameters

| argument | default | when to change it |
|---|---|---|
| `chains` | 8 | more on a GPU, where a larger batch costs little |
| `warmup` | n//4, at least 100 | longer if the start is far from equilibrium: plot `s.data` |
| `length` | 1 | mean trajectory length. Try 2 or 3 if `tau` is much larger than 1 |
| `step_size` | tuned | the tuning happens during warmup and then stops, so that the recorded part is a valid Markov chain |
| `target` | 0.8 (0.97 with heavy tails) | raise it if a chain gets stuck |
| `start` | `"cold"` | `"hot"`, a dictionary of arrays, or an earlier result. Two different starts must give the same answer |

On a GPU:

```
s = mm.sample(model, n=1000, chains=64, backend="torch", device="cuda")
```

Small matrices on few chains are faster on the CPU.
