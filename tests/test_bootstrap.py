import pytest

from matrixmc.bootstrap import _canonical, quartic_bounds, word_bounds


@pytest.mark.parametrize("m2, g", [(1, 1.0), (1, 0.05), (0, 1.0), (-1, 0.5)])
def test_one_matrix(m2, g):
    a2 = (-m2 + (m2 * m2 + 48 * g) ** 0.5) / (24 * g)  # Brezin, Itzykson, Parisi, Zuber
    exact = a2 * (4 - m2 * a2) / 3
    wide = quartic_bounds(m2, g, 3)
    lower, upper = quartic_bounds(m2, g, 7)
    assert wide[0] < lower <= exact + 1e-9 and exact - 1e-9 <= upper < wide[1]
    assert upper - lower < 1e-4


def test_canonical_words():
    swap = [str.maketrans("AB", "AB"), str.maketrans("AB", "BA")]
    assert _canonical("BAAB", "AB", swap) == "AABB" == _canonical("ABBA", "AB", swap)
    assert _canonical("ABAB", "AB", swap) == "ABAB" and _canonical("AAB", "AB", swap) is None
    assert _canonical("", "AB", swap) == ""


def test_two_matrices():
    """tr A^2 = 0.421784 and tr A^4 = 0.333342 in arXiv:2108.04830 for g = h = 1."""
    pytest.importorskip("cvxpy")
    action = {"AA": 0.5, "BB": 0.5, "AAAA": 0.25, "BBBB": 0.25, "AABB": 1.0, "ABAB": -1.0}
    old = (0, 1)
    for n in (3, 4, 5):
        lower, upper = word_bounds(action, "AA", n)
        assert old[0] < lower < 0.421784 < upper < old[1]
        old = lower, upper
    assert upper - lower < 0.01
    assert word_bounds(action, "AAAA", 5, sense="lower") < 0.333342 < word_bounds(action, "AAAA", 5, sense="upper")
    assert word_bounds(action, "AB", 3) == (0, 0)
    with pytest.raises(ValueError):
        word_bounds({"AA|AA": 1.0}, "AA")


def test_weak_coupling_and_rescaling():
    for m2, g in ((1, 0.001), (100, 1), (1, 0.01)):
        a2 = (-m2 + (m2 * m2 + 48 * g) ** 0.5) / (24 * g)
        lower, upper = quartic_bounds(m2, g)
        assert lower - 1e-9 <= a2 * (4 - m2 * a2) / 3 <= upper + 1e-9 and upper - lower < 0.01 / m2


def test_word_symmetries():
    pytest.importorskip("cvxpy")
    base = {k + k: 0.5 for k in "ABC"} | {k * 4: 0.25 for k in "ABC"}
    a, b = (word_bounds(base | x, "AA", 3) for x in ({"ABC": 0.1}, {"ABC": 0.05, "ACB": 0.05}))
    assert a == pytest.approx(b, abs=1e-5) and a[0] < a[1]
    action = {"AA": 0.5, "BB": 0.5, "AAAA": 0.25, "BBBB": 0.25, "AABB": 1.0, "ABAB": -1.0}
    big = word_bounds({w: c / 1000 ** (len(w) / 2) for w, c in action.items()}, "AA", 4)
    assert [x / 1000 for x in big] == pytest.approx(word_bounds(action, "AA", 4), abs=1e-5)
    with pytest.raises(ValueError, match="sense"):
        word_bounds(action, "AA", 3, sense="min")
