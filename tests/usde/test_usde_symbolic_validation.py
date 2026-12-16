"""Validation helpers: splits, Pareto fronts and residual diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from usde.validation import pareto_front, residual_diagnostics, split_indices


def _check_partition(n: int, parts: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    allidx = np.concatenate(parts)
    assert sorted(allidx.tolist()) == list(range(n))


def test_random_split_is_seeded_partition() -> None:
    a = split_indices(100, "random", seed=3)
    b = split_indices(100, "random", seed=3)
    c = split_indices(100, "random", seed=4)
    _check_partition(100, a)
    assert [len(p) for p in a] == [60, 20, 20]
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[2], c[2])


def test_blocked_split_is_contiguous_in_row_order() -> None:
    tr, va, te = split_indices(50, "blocked")
    _check_partition(50, (tr, va, te))
    assert tr.max() < va.min() and va.max() < te.min()
    assert np.all(np.diff(tr) == 1) and np.all(np.diff(va) == 1) and np.all(np.diff(te) == 1)


def test_extrapolate_split_holds_out_top_values() -> None:
    rng = np.random.default_rng(0)
    v = rng.normal(size=200)
    tr, va, te = split_indices(200, "extrapolate", seed=1, values=v)
    _check_partition(200, (tr, va, te))
    assert [len(p) for p in (tr, va, te)] == [120, 40, 40]
    assert v[te].min() >= v[np.concatenate([tr, va])].max()


def test_split_errors() -> None:
    with pytest.raises(ValueError):
        split_indices(100, "extrapolate")
    with pytest.raises(ValueError):
        split_indices(2, "random")
    with pytest.raises(ValueError):
        split_indices(100, "random", fractions=(0.5, 0.5, 0.5))


def test_pareto_front_basic_and_ties() -> None:
    pts = [(1.0, 5), (0.5, 7), (2.0, 3), (0.5, 9), (3.0, 3), (float("nan"), 1), (1.0, 5)]
    front = pareto_front(pts)
    # (2,3) simplest; (1,5) better; (0.5,7) better; (0.5,9) dominated; duplicate (1,5) at index 6 dropped
    assert front == [2, 0, 1]
    assert pareto_front([]) == []


def test_residual_diagnostics() -> None:
    rng = np.random.default_rng(0)
    fitted = np.linspace(1, 10, 400)
    white = rng.normal(size=400)
    d = residual_diagnostics(white, fitted, ordered=True)
    assert d.shapiro_p is not None and d.shapiro_p > 0.01
    assert d.lag1_autocorrelation is not None and abs(d.lag1_autocorrelation) < 0.2
    unordered = residual_diagnostics(white, fitted, ordered=False)
    assert unordered.lag1_autocorrelation is None
    # random walk: strongly autocorrelated
    walk = np.cumsum(white)
    assert residual_diagnostics(walk, fitted, ordered=True).lag1_autocorrelation > 0.8  # type: ignore[operator]
    # spread grows with the fitted value
    hetero = white * fitted
    h = residual_diagnostics(hetero, fitted, ordered=False)
    assert h.heteroscedasticity_p is not None and h.heteroscedasticity_p < 0.01
    assert h.heteroscedasticity_rho is not None and h.heteroscedasticity_rho > 0


def test_residual_diagnostics_large_sample_is_subsampled() -> None:
    rng = np.random.default_rng(1)
    r = rng.normal(size=6000)
    d = residual_diagnostics(r, rng.normal(size=6000), ordered=False)
    assert d.shapiro_p is not None
    assert any("subsample" in n for n in d.notes)
