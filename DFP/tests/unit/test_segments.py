import numpy as np
import pytest

from dfp.utils.segments import (
    flags_to_keep_segments,
    intersect_many,
    normalize_segments,
    true_runs,
)


def test_flags_to_keep_segments():
    flags = np.zeros(10, dtype=bool)
    flags[[3, 4, 7]] = True
    assert flags_to_keep_segments(flags) == [[0, 3], [5, 7], [8, 10]]


def test_flags_all_true_empty():
    assert flags_to_keep_segments(np.ones(5, dtype=bool)) == []


def test_true_runs_returns_half_open_intervals():
    flags = np.array([False, True, True, False, True, False])
    assert true_runs(flags) == [[1, 3], [4, 5]]


def test_true_runs_handles_empty_and_boundary_runs():
    assert true_runs(np.array([], dtype=bool)) == []
    assert true_runs(np.ones(3, dtype=bool)) == [[0, 3]]


def test_normalize_merges_adjacent_and_overlap():
    assert normalize_segments([[5, 8], [0, 3], [3, 5]], 10) == [[0, 8]]


def test_normalize_rejects_inverted():
    with pytest.raises(ValueError):
        normalize_segments([[5, 5]], 10)


def test_normalize_rejects_out_of_bounds():
    with pytest.raises(ValueError):
        normalize_segments([[5, 15]], 10)
    with pytest.raises(ValueError):
        normalize_segments([[-1, 3]], 10)


def test_intersect_many():
    a = [[0, 10]]
    b = [[2, 5], [7, 12]]
    assert intersect_many([a, b], 12) == [[2, 5], [7, 10]]
    assert intersect_many([], 12) == [[0, 12]]  # Identity element.
    assert intersect_many([a, [[10, 12]]], 12) == []
