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
