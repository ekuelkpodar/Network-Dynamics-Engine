"""Derivative estimation: exactness, accuracy on sin(t), irregular grids and the noise estimate."""

from __future__ import annotations

import numpy as np
import pytest

from usde.derivatives import (
    DerivativeError,
    estimate_derivative,
    is_uniform,
    noise_estimate,
    tv_available,
)

T = np.linspace(0.0, 10.0, 201)
INNER = slice(5, -5)


def _irregular(n: int = 201, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([[0.0, 10.0], rng.uniform(0.0, 10.0, n - 2)]))


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a * a)))


def test_usde_derivatives_fd_is_exact_on_quadratics() -> None:
    for t in (T, _irregular()):
        x = 3.0 - 2.0 * t + 0.5 * t * t
        est = estimate_derivative(t, x, "fd")
        assert np.allclose(est.values, -2.0 + t, atol=1e-9)
        assert est.method == "fd" and est.parameters["edge_order"] == 2
        assert est.noise_sd < 1e-9 and not est.warnings


@pytest.mark.parametrize("method", ["savgol", "spline", "tv"])
def test_usde_derivatives_smoothers_on_sine(method: str) -> None:
    if method == "tv" and not tv_available()[0]:
        pytest.skip("derivative package not installed")
    clean = estimate_derivative(T, np.sin(T), method)
    assert _rms((clean.values - np.cos(T))[INNER]) < 0.01
    rng = np.random.default_rng(0)
    noisy = estimate_derivative(T, np.sin(T) + 0.01 * rng.normal(size=T.size), method)
    assert _rms((noisy.values - np.cos(T))[INNER]) < (0.1 if method == "tv" else 0.03)
    assert noisy.parameters["selection"] != "given"
    if method == "savgol":
        assert noisy.parameters["window"] > clean.parameters["window"]  # more noise, wider window
    summary = noisy.summary()
    assert summary["method"] == method and "values" not in summary


def test_usde_derivatives_fd_warns_on_noise() -> None:
    rng = np.random.default_rng(1)
    est = estimate_derivative(T, np.sin(T) + 0.01 * rng.normal(size=T.size), "fd")
    assert any(w.startswith("finite differences on noisy data") for w in est.warnings)


def test_usde_derivatives_irregular_grid_rules() -> None:
    t = _irregular()
    assert not is_uniform(t) and is_uniform(T)
    x = np.sin(t)
    with pytest.raises(DerivativeError, match="uniformly spaced"):
        estimate_derivative(t, x, "savgol")
    res = estimate_derivative(t, x, "savgol", resample=True)
    assert res.parameters["resampled"] and any("resampled" in w for w in res.warnings)
    assert _rms((res.values - np.cos(t))[INNER]) < 0.05
    spl = estimate_derivative(t, x, "spline")
    assert not spl.warnings and _rms((spl.values - np.cos(t))[INNER]) < 0.03
    fd = estimate_derivative(t, x, "fd")
    assert _rms(fd.values - np.cos(t)) < 0.01


def test_usde_derivatives_noise_estimate() -> None:
    rng = np.random.default_rng(2)
    for t in (T, _irregular()):
        for sigma in (0.02, 0.1):
            est = noise_estimate(t, np.sin(t) + sigma * rng.normal(size=t.size))
            assert 0.75 * sigma < est < 1.25 * sigma  # the median of 197 correlated values: ~10 % spread
        assert noise_estimate(t, np.sin(t)) < 1e-3


def test_usde_derivatives_refusals() -> None:
    with pytest.raises(DerivativeError, match="unknown"):
        estimate_derivative(T, np.sin(T), "magic")
    with pytest.raises(DerivativeError, match="increasing"):
        estimate_derivative(T[::-1], np.sin(T), "fd")
    with pytest.raises(DerivativeError, match="finite"):
        estimate_derivative(T, np.where(T > 5, np.nan, T), "fd")
    with pytest.raises(DerivativeError, match="five"):
        estimate_derivative(T[:4], T[:4], "fd")
    with pytest.raises(DerivativeError, match="window"):
        estimate_derivative(T, np.sin(T), "savgol", window=4)
    fixed = estimate_derivative(T, np.sin(T), "savgol", window=11)
    assert fixed.parameters["window"] == 11 and fixed.parameters["selection"] == "given"
