"""Statistics against hand-computed answers."""
import numpy as np
import pytest

from src.stats import bootstrap_delta, cliffs_delta, holm, mann_whitney


def test_cliffs_delta():
    assert cliffs_delta([4, 5, 6], [1, 2, 3]) == 1
    assert cliffs_delta([1, 2, 3], [4, 5, 6]) == -1
    assert cliffs_delta([1, 3], [2]) == 0


def test_mann_whitney_exact_p_for_full_separation():
    # 3 vs 3 fully separated: 2 of the 20 possible orderings are this extreme.
    assert mann_whitney(np.array([4., 5, 6]), np.array([1., 2, 3])) == (9, pytest.approx(0.1))


def test_holm():
    assert holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert holm([0.04, 0.03]) == pytest.approx([0.06, 0.06])    # never decreasing


def test_bootstrap_contains_the_estimate():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.5, 1, 20), rng.normal(0, 1, 20)
    low, high = bootstrap_delta(a, b, 1000, 0)
    assert low < cliffs_delta(a, b) < high
