# Models

All actions are of order N², with the 't Hooft coupling set to one. X are traceless Hermitian matrices unless stated otherwise.
`trX2` is (1/N) Σ_a Tr X_a² and `trF2` is −(1/N) Σ_{ab} Tr [X_a,X_b]², summed over all pairs (a,b) and (b,a).

## Which one?

| you want | use |
|---|---|
| the bosonic IKKT model, commuting or fuzzy phases | `YangMills` |
| IKKT with fermions, D = 4 or 6 super Yang–Mills integrals | `SuperYangMills`, `PolarizedIKKT` |
| D0-branes at finite temperature | `BFSS`, `BMN`; with `fermions="rational"` the supersymmetric models |
| matrix quantum mechanics with a potential, one or more matrices | `GaugedQM` |
| large-N gauge theory on one site | `EguchiKawai` |
| random matrices, two-matrix models, Dirac ensembles | `OneMatrix`, `WordModel` |
| one unitary matrix | `GrossWitten` |
| anything else | [your own model](extending.md) |

## Integrals

**`YangMills(N, D, mass2, myers)`**

S = N Tr( −¼ [X_a,X_b]² + ½ m_a² X_a² + (2iα/3) ε_abc X_a X_b X_c )

The cubic term acts on the first three matrices. For α² ≥ 2m² the classical minima include fuzzy spheres X_i = r J_i with
r = (α + √(α² − 2m²))/2.

```python
import matrixmc as mm

m = mm.YangMills(6, 3, myers=1.5)
s = mm.sample(m, n=50, chains=4, start=mm.fuzzy_spheres(m, [6], chains=4), seed=1)
```

**`SuperYangMills(N, D)`** adds the fermions of super Yang–Mills theory for D = 4, 6, 10. **`PolarizedIKKT(N, omega)`** is the
deformation of the D = 10 model by masses that keeps all 16 supersymmetries. See [Fermions](fermions.md).

**`OneMatrix(N, coeffs)`**, S = N Tr V(M), V(x) = Σ c_k x^k. **`WordModel(N, {...})`**, any polynomial of Hermitian matrices:

```python
h = 1.0
two = mm.WordModel(8, {"AA": 0.5, "BB": 0.5, "ABAB": -h, "AABB": h}, observe=["AABB"])
```

is S = N Tr( A²/2 + B²/2 − h ABAB + h A²B² ). `"AA|BB"` stands for a product of two traces.

**`EguchiKawai(N, D, lam, twist)`** and **`GrossWitten(N, lam)`** are integrals over unitary matrices.

## Quantum mechanics at temperature T

**`GaugedQM(N, D, T, sites, mass2, myers, ...)`**

S = N ∫₀^{1/T} dt Tr( ½ (D_t X_a)² − ¼ [X_a,X_b]² + ½ m_a² X_a² + (2iα/3) ε_abc X_a X_b X_c )

The gauge field lives on the links of a periodic time lattice with spacing 1/(T·sites). `gauged=False` removes it, and all
representations of SU(N) then contribute. `potential` adds words in the notation of `WordModel`:

```python
quartic = mm.GaugedQM(6, D=1, T=0.5, sites=12, mass2=1.0, potential={"AAAA": 0.5})
```

**`BFSS(N, T)`** is D = 9 without masses. **`BMN(N, mu, T)`** has masses μ (three matrices), μ/2 (six) and α = 3μ/2. In the
convention with masses μ/3, μ/6 and μ/4 (fermions), `mu` is μ/3. The fuzzy-sphere vacuum is X_i = `mu` J_i.

| observable | |
|---|---|
| `energy` | E/N², from the virial theorem |
| `polyakov` | \|Tr P\|/N with P the holonomy; small when confined |
| `myers` | (i/3) ε Tr X_a X_b X_c / N |

The results depend on the lattice spacing. Repeat a run with twice the number of sites, or extrapolate.
