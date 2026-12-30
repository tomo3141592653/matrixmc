# Your own model

## A polynomial in Hermitian matrices

Use `WordModel`; forces are derived for you and no PyTorch is needed.

```python
import matrixmc as mm

three = mm.WordModel(6, {"AA": 0.5, "BB": 0.5, "CC": 0.5, "ABC": 0.1, "AAAA": 0.25, "BBBB": 0.25, "CCCC": 0.25})
s = mm.sample(three, n=50, chains=4, seed=1)
```

Constant matrices are allowed, for example a kinetic term made of angular momenta on the fuzzy sphere:

```python
J = mm.spin_matrices(6)
phi4 = {"AA": 1.0, "AAAA": 1.0}
for name, L in zip("XYZ", J):          # -Tr [L, A]^2 = 2 Tr( L L A A - L A L A )
    phi4 |= {f"{name}{name}AA": 0.2, f"{name}A{name}A": -0.2}
m = mm.WordModel(6, phi4, fixed=dict(zip("XYZ", J)))
s = mm.sample(m, n=50, chains=4, seed=1)
```

## Any action

`CustomModel` differentiates an action written with PyTorch. Fields arrive with shape `(chains, *shape, N, N)`; return one real number
per chain.

```python
N, k = 6, 0.3
two = mm.CustomModel(
    N,
    {"A": mm.Hermitian(), "U": mm.Unitary()},
    lambda A, U: N * mm.trace(A @ A / 2 - k * A @ U @ A @ mm.dag(U)).real,
    observables={"trA2": lambda A, U: mm.trace(A @ A).real / N},
)
s = mm.sample(two, n=50, chains=4, seed=1)
```

`mm.Hermitian((5,))` is five matrices in one array, `mm.Hermitian(N=7)` a matrix whose size is not that of the model; `traceless=True` and `mm.Unitary(special=True)` do what they say.

## A model class

For speed, subclass `mm.Model` and give the force yourself.

```python
class Quartic(mm.Model):
    """S = N Tr( M^2/2 + g M^4 )"""

    def __init__(self, N, g):
        self.N, self.g = N, g
        self.fields = {"M": mm.Hermitian(scale=N**-0.5)}

    def action_and_force(self, state):
        M = state["M"]
        M2 = M @ M
        S = self.N * (mm.norm2(M) / 2 + self.g * mm.norm2(M2))
        return S, {"M": self.N * (M + 4 * self.g * M @ M2)}

    def observables(self, state):
        return {"trM2": mm.norm2(state["M"]) / self.N}

s = mm.sample(Quartic(6, 0.2), n=50, chains=4, seed=1)
```

* The force F of a Hermitian matrix is defined by dS = Tr(F dM), that of a unitary matrix by dS = Tr(F p) for U → exp(ip) U.
* `scale` is the typical size of a fluctuation. A good value makes a step size near 0.1–0.5 work.
* Check the force: `<exp(-dH)>` must be 1, and the acceptance must go to 1 when you make `step_size` small.
