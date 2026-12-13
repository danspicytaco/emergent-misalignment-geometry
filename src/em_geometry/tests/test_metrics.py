"""Numerical contracts for the saved-distance protocol."""
import numpy as np
import pytest

from em_geometry.metrics import correlations, equal_count, equal_count_sweep


def test_undefined_correlations_are_not_zero():
    assert np.isnan(correlations([1, 1], [2, 3]).mean_rp)
    assert np.isnan(correlations([], []).mean_rp)
    with pytest.raises(ValueError, match="nonfinite"):
        correlations([1, np.nan], [1, 2])


def test_equal_count_keeps_float32_and_drops_farthest_rows():
    d = np.array([4, 0, 2, 1, 3], dtype=np.float32)
    x, y = equal_count(d, -d, 2)
    assert x.dtype == np.float32
    np.testing.assert_array_equal(x, [.5, 2.5])
    np.testing.assert_array_equal(y, [-.5, -2.5])


def test_equal_count_preserves_default_numpy_tie_order():
    d = np.array([2, 1, 1, 0] * 12, dtype=np.float32)
    scores = np.arange(len(d))
    _, means = equal_count(d, scores, 5)
    np.testing.assert_array_equal(means, scores[np.argsort(d)[:45]].reshape(9, 5).mean(axis=1))


def test_sweep_excludes_embedding_final_norm_and_constant_layers():
    x = np.arange(8)
    d = np.column_stack([x, x, np.ones(8), x[::-1]])
    curve, best = equal_count_sweep(d, -x, 2)
    assert [r["layer"] for r in curve] == [1]
    assert best["mean_rp"] == pytest.approx(-1)
