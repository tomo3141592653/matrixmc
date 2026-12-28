"""Simulations against exact finite-N results. Seeds are fixed, so a pass is reproducible."""
import numpy as np
import pytest

import matrixmc as mm
from matrixmc._linalg import herm

CASES = {
    "ym-virial": (mm.YangMills(4, 4), 600),
    "ym-su2": (mm.YangMills(2, 9), 1000),
    "ym-mass-myers": (mm.YangMills(3, 3, mass2=0.5, myers=0.5), 600),
    "oscillator-su2": (mm.GaugedQM(2, D=2, T=0.5, sites=5, mass2=1.0, commutator=False), 600),
    "oscillator-forward2": (mm.GaugedQM(2, D=2, T=0.5, sites=5, mass2=1.0, kinetic="forward2", commutator=False), 600),
    "oscillator-su3": (mm.GaugedQM(3, D=2, T=0.6, sites=5, mass2=1.0, commutator=False), 600),
    "bfss-virial": (mm.BFSS(3, T=1.0, sites=6, D=4), 300),
    "one-matrix-qm": (mm.GaugedQM(3, D=1, T=0.4, sites=6, potential={"AA": 0.5, "AAAA": 1.0}), 600),
    "double-well-qm": (mm.GaugedQM(4, D=1, T=0.5, sites=5, potential={"AA": -0.5, "AAAA": 0.5}), 600),
    "multitrace": (mm.WordModel(5, {"AA": 0.5, "AAAA": 0.5, "A|AAA": 0.5, "AA|AA": 0.75}), 600),
    "gaussian": (mm.OneMatrix(4), 600),
    "quartic": (mm.OneMatrix(4, [0, 0, 0.5, 0, 1.0]), 600),
    "gww-strong": (mm.GrossWitten(4, 3.0), 600),
    "ek-su2": (mm.EguchiKawai(2, 2, lam=2.0), 600),
    "tek-su2": (mm.EguchiKawai(2, 2, lam=2.0, twist=1), 600),
    "gww-weak": (mm.GrossWitten(4, 1.0), 600),
}


@pytest.mark.parametrize("name", CASES)
def test_against_exact(name):
    model, n = CASES[name]
    s = mm.sample(model, n=n, chains=16, seed=11)
    exact = model.exact()
    assert exact
    for k, v in exact.items():
        assert abs(s[k].pull(v)) < 4, (k, s[k], v)
    assert abs(s.exp_dH.pull(1)) < 4


def test_exact_references():
    assert np.allclose(mm.exact.one_matrix(5, [0, 0, 0.5])[[2, 4]], [1, 2 + 1 / 25])  # GUE
    assert np.isclose(mm.exact.gross_witten(1, 2.0), 0.4463899658965345)  # I1(1)/I0(1)
    for lam in (0.5, 1.0, 1.5, 3.0):
        errs = [abs(mm.exact.gross_witten(N, lam) - mm.exact.gross_witten_planar(lam)) for N in (8, 32)]
        assert errs[1] < 1e-3 and errs[1] <= errs[0] + 1e-12
    for c, m2 in (([100, -20, 1], 100.5), ([62.5, 0, -5, 0, 0.1], 25.0), ([0, 0, 1e6], 5e-7)):  # wells far out, or narrow
        assert np.isclose(mm.exact.one_matrix(1 if c[1] else 3, c)[2], m2, rtol=1e-2)
    m = mm.exact.one_matrix(400, [0, 0, 0.5, 0, 1.0])
    assert np.isclose(m[2] + 4 * m[4], 1)  # Schwinger-Dyson
    soft = [mm.exact.gauged_oscillator(3, 3, 1.0, 6, 0.03, grid=g)["trX2"] for g in (None, 2000)]
    assert np.isclose(*soft, rtol=1e-6)
    assert np.isclose(mm.exact.yang_mills_su2(9), 2.5094, rtol=1e-4)
    # free fermions in a harmonic well at low temperature: <Tr M^2>/N = 1/2 for V = x^2/2 as a -> 0
    q = mm.exact.one_matrix_qm(4, [0, 0, 0.5], 0.05, 200)
    assert np.isclose(q["trX2"], 0.5, rtol=2e-3) and np.isclose(q["energy"], 0.5, rtol=2e-3)
    for N, T, sites in ((8, 0.1, 30), (12, 0.15, 30), (32, 0.5, 16)):
        # ground state of N lattice oscillators filling levels 0..N-1: <Tr M^2>/N = 1/(2 sqrt(1 + a^2/4)) up to exp(-1/T)
        a = 1 / (T * sites)
        q = mm.exact.one_matrix_qm(N, [0, 0, 0.5], T, sites)["trX2"]
        assert np.isclose(q, 0.5 / (1 + a**2 / 4) ** 0.5, rtol=3e-3), (N, T, q)
    x, rho = mm.exact.one_matrix_density(6, [0, 0, 0.5, 0, 0.3])
    assert np.isclose(np.trapezoid(rho, x) if hasattr(np, "trapezoid") else np.trapz(rho, x), 1, atol=1e-4)


def test_continue_is_identical_to_one_run(tmp_path):
    m = mm.BFSS(2, T=1.0, sites=4, D=2)
    a = mm.sample(m, n=30, chains=2, warmup=20, seed=3)
    b = mm.sample(m, n=10, chains=2, warmup=20, seed=3)
    b.save(tmp_path / "run.npz")
    c = mm.sample(m, n=20, start=mm.load(tmp_path / "run.npz", m))
    assert np.allclose(a.data["energy"][10:], c.data["energy"], rtol=1e-7)


def test_error_bars_on_known_autocorrelation():
    rng = np.random.default_rng(0)
    rho, n = 0.8, 4000
    x = np.zeros((n, 50))
    for t in range(1, n):
        x[t] = rho * x[t - 1] + rng.normal(size=50)
    e = mm.estimate(x[100:])
    assert abs(e.tau / ((1 + rho) / (1 - rho) / 2) - 1) < 0.1
    assert abs(e.pull(0)) < 4


def test_branes_recover_commuting_positions():
    rng = np.random.default_rng(1)
    pos = rng.normal(size=(3, 6))
    q = np.linalg.qr(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))[0]
    X = np.stack([q @ np.diag(p) @ q.conj().T for p in pos])
    b = mm.maximally_diagonalize(X, tol=1e-15)
    found = b.positions[0]
    assert max(min(np.linalg.norm(f - p) for f in found) for p in pos.T) < 1e-8
    assert np.allclose(b.V[0].conj().T @ X @ b.V[0], b.X[0])


def test_branes_longitudinal_strings_vanish():
    s = mm.sample(mm.YangMills(6, 3), n=5, chains=2, seed=0, keep_every=5)
    b = mm.maximally_diagonalize(s.flat(), tol=1e-15)
    p = b.positions
    i, j = np.triu_indices(6, 1)
    r = p[:, i] - p[:, j]
    off = b.X[:, :, i, j].swapaxes(1, 2)
    assert abs((r * off).sum(-1)).max() < 1e-6  # a property of the gauge condition


def test_lattice_spacing_errors():
    e = {k: [mm.exact.gauged_oscillator(2, 2, 0.2, n, 1.0, k, grid=512)["energy"] for n in (32, 64, 4000)]
         for k in ("simple", "forward2")}
    ref = e["simple"][2]
    ratio = {k: (v[0] - ref) / (v[1] - ref) for k, v in e.items()}
    assert 3.8 < ratio["simple"] < 4.2  # O(a^2)
    assert 1.6 < ratio["forward2"] < 2.2  # O(a)


@pytest.mark.parametrize("N, D", [(3, 3), (2, 4), (8, 2)])
def test_divergent_integrals_are_refused(N, D):
    with pytest.raises(ValueError, match="diverges"):
        mm.YangMills(N, D)
    mm.YangMills(N, D, mass2=1.0)


def test_tails_and_partial_masses():
    assert [mm.YangMills(N, D).tail for N, D in ((2, 5), (2, 9), (3, 4), (4, 3), (3, 10))] == [1, 5, 4, 3, 22]
    for D, mass2 in ((3, -1.0), (2, [1, 0]), (3, [1, 0, 0])):
        with pytest.raises(ValueError, match="diverge"):
            mm.YangMills(2, D, mass2=mass2)
    s = mm.sample(mm.YangMills(2, 5), n=20, warmup=20, seed=0)
    assert "trX2" not in s.data and "infinite" in str(s)
    assert "heavy tail" in str(mm.YangMills(2, 9).notes())
    mm.GaugedQM(3, D=2, potential={"AAAA": 1}, traceless=True)
    assert "infinite variance" in str(mm.sample(mm.YangMills(4, 3), n=20, warmup=20, seed=0))


def test_bmn():
    """Energy and virial with the cubic term, against the complete square of the BMN potential."""
    mu, N = 1.5, 4
    m = mm.BMN(N, mu, sites=4)
    rng = np.random.default_rng(0)
    X = herm(rng.normal(size=(1, 4, 9, N, N)) + 1j * rng.normal(size=(1, 4, 9, N, N)))
    X[:, :, 3:] = 0
    J = X[:, :, :3]
    sq = sum(mm.norm2(mu * J[:, :, a] + 1j * mm.comm(J[:, :, b], J[:, :, c])) for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
    p = m._parts(X)
    assert np.allclose(p["S4"] + p["S3"] + p["S2"], sq / 2)
    s = mm.sample(mm.BMN(3, mu, T=1.0, sites=4), n=200, chains=16, seed=5)
    assert abs(s["virial"].pull(1)) < 4


def test_torch_sampling_and_continuation(tmp_path):
    pytest.importorskip("torch")
    m = mm.GaugedQM(2, D=2, T=0.5, sites=4, mass2=1.0, commutator=False)
    s = mm.sample(m, n=150, chains=64, seed=1, backend="torch", length=1.2)
    for k, v in m.exact().items():
        assert abs(s[k].pull(v)) < 4, k
    s.save(tmp_path / "run")
    t = mm.sample(m, n=5, start=mm.load(tmp_path / "run", m))
    assert t.backend == "torch" and t.length == 1.2
    assert np.allclose(t.data["energy"], mm.sample(m, n=5, start=s).data["energy"])
    with pytest.raises(ValueError, match="seed"):
        mm.sample(m, n=5, start=s, backend="numpy")
    mm.sample(m, n=5, start=s, backend="numpy", seed=2)


def test_bad_input_is_refused():
    m = mm.YangMills(3, 4)
    x = mm.sample(m, n=5, warmup=5, seed=0).state["X"]
    for bad, why in ((x + 2 * np.eye(3), "traceless"), (x[0], "shape"), (x + 1j * x, "Hermitian")):
        with pytest.raises(ValueError, match=why):
            mm.sample(m, n=5, start={"X": bad})
    for make in (lambda: mm.BFSS(2, T=0), lambda: mm.BFSS(2, T=-1), lambda: mm.GaugedQM(2, D=1), lambda: mm.EguchiKawai(2, 2, -1),
                 lambda: mm.GaugedQM(2, D=2, mass2=-1), lambda: mm.EguchiKawai(2, 2, 1, twist=0.5), lambda: mm.GrossWitten(2, -1),
                 lambda: mm.YangMills(1, 5), lambda: mm.GaugedQM(3, D=2, potential={"AAAA": 1}),
                 lambda: mm.GaugedQM(3, D=1, potential={"AA": -1}),
                 lambda: mm.WordModel(2, {"AA": 1, "AL": 1}, fixed={"L": np.eye(2)}, observe=["LL"]),
                 lambda: mm.fuzzy_spheres(mm.GaugedQM(3, D=3, mass2=0.1, myers=1, potential={"AA": 1}), [3])):
        with pytest.raises(ValueError):
            make()
    with pytest.raises(ValueError, match="at least 4"):
        mm.sample(m, n=3)


def test_overflow_is_rejected_and_reported():
    s = mm.sample(mm.BFSS(3, sites=4), n=40, chains=2, warmup=0, step_size=1.0, length=20, seed=0, start="hot")
    assert s.acceptance < 0.1 and s.longest_rejection >= 30 and "stuck" in str(s)


def test_estimates_are_readable():
    E = mm.stats.Estimate
    assert [str(E(5.4321, e, 0.5, 9)) for e in (0.0123, 0.0996, 0.996, 9.96, 123.0)] == [
        "5.432(12)", "5.43(10)", "5.4(10)", "5(10)", "5(123)"]
    assert E(1.0, 0.0, 0.5, 9).pull(1) == 0
    x = np.random.default_rng(0).normal(3, 1, (4000, 1))
    j = mm.jackknife(lambda a, b: b - a**2, x, x**2)
    assert abs(j.pull(1)) < 4 and 0.5 < j.error / (2 / 4000) ** 0.5 < 2
