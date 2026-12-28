# Reading the results

```python
import matrixmc as mm

s = mm.sample(mm.YangMills(6, 4), n=300, chains=8, seed=2)
print(s)
s.problems()      # the lines that start with "!" as a list
```

## What to look at first

1. **`<exp(-dH)>` is 1 within its error.** This holds for any correct program in equilibrium. A deviation means that the run has
   not equilibrated, that a chain is stuck, or that force and action do not belong together (in a model of your own).
2. **`virial` is 1 within its error.** It is an exact identity from rescaling the matrices. It reacts to a missing warmup. It does
   *not* notice a region of the integral that was never visited.
3. **`pull`** is (value − exact)/error where an exact value is known. Values between −2 and 2 are normal.
4. **Lines with `!`.**

| message | meaning | what helps |
|---|---|---|
| series shorter than 50 autocorrelation times | the error bar itself is uncertain, often too small | larger `n`, longer `length` |
| the chains disagree with each other | they have not forgotten their starts, or sit in different phases; the error is then taken from their scatter | longer run; compare starts |
| one chain was stuck | a trajectory entered a region where the step is too large | `target=0.95` |
| Tr X^2 has a heavy tail | rare large matrices dominate the mean | larger N or D, or a mass |
| eigenvalues ... left the range | the rational approximation for the fermions is not valid | larger `condition` |

## Runs that look fine and are wrong

* **Two phases.** A chain that starts in a fuzzy sphere may never leave it. Start half of the chains there and half at random:

```python
import numpy as np

m = mm.YangMills(4, 3, myers=1.0)
sphere = mm.fuzzy_spheres(m, [4], chains=4)["X"]
random = mm.sample(m, n=4, chains=4, start="hot", seed=1).state["X"]
s = mm.sample(m, n=100, warmup=100, start={"X": np.concatenate([sphere, random])}, seed=2)
s.data["trX2"].mean(0)      # one number per chain
```

* **Lattice spacing.** Error bars do not include it.
* **Finite N.** Differences from the planar limit are typically of relative size 1/N², but larger near a transition.
* **Escaping eigenvalues.** Without masses the eigenvalues of commuting matrices can move apart without limit. In BFSS with fermions
  the state at finite N is only metastable. If `trX2` keeps growing, the averages have no meaning.
