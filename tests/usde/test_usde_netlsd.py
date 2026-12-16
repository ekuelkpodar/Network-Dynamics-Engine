"""WP-S1: NetLSD heat-trace signature (Tsitsulin et al., KDD 2018) against closed forms."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from unde.substrates.generators import barabasi_albert, complete, ring, star
from unde.substrates.static import StaticGraph
from usde.structure import netlsd

#: the interpolated trace (150 eigenvalues from each end, Sec. 4.2 of the paper) stays within this
#: relative error of the exact trace on the 3,000-node graph below (measured: 3.1 %)
INTERPOLATION_TOL = 0.05


def test_usde_netlsd_time_grid_is_the_papers() -> None:
    assert netlsd.TIMES.size == 250
    assert netlsd.TIMES[0] == pytest.approx(1e-2) and netlsd.TIMES[-1] == pytest.approx(1e2)
    assert np.allclose(np.diff(np.log(netlsd.TIMES)), np.log(1e4) / 249)
    assert netlsd.DEFAULT_K == 150


@pytest.mark.parametrize("n", [5, 30])
def test_usde_netlsd_closed_forms(n: int) -> None:
    t = netlsd.TIMES
    cases = {
        "complete": (complete(n), 1 + (n - 1) * np.exp(-t * n / (n - 1))),
        "ring": (ring(n), np.exp(-np.outer(t, 1 - np.cos(2 * np.pi * np.arange(n) / n))).sum(axis=1)),
        "star": (star(n), 1 + (n - 2) * np.exp(-t) + np.exp(-2 * t)),
    }
    for name, (g, expected) in cases.items():
        h = netlsd.heat_trace(g)
        assert h.method == "exact" and h.k is None
        assert np.allclose(h.trace, expected, rtol=1e-12, atol=1e-12), name
        assert np.allclose(h.normalised_empty, expected / n, rtol=1e-12), name
        assert np.allclose(h.normalised_complete, expected / (1 + (n - 1) * np.exp(-t)), rtol=1e-12), name


def test_usde_netlsd_empty_and_isolated_nodes() -> None:
    # isolated nodes have a zero Laplacian row: eigenvalue 0 each, h_t = n for the empty part
    g = StaticGraph.from_edges(6, [0], [1])
    h = netlsd.heat_trace(g)
    expected = 5 + np.exp(-2 * netlsd.TIMES)  # one edge: eigenvalues 0 and 2; four isolated nodes: 0
    assert np.allclose(h.trace, expected, rtol=1e-12)
    assert h.n_zero_deflated == 5


def test_usde_netlsd_interpolation_against_exact() -> None:
    g = barabasi_albert(3000, 3, seed=0)
    exact = np.asarray(netlsd.heat_trace(g, exact_max_n=10_000).trace)
    approx = netlsd.heat_trace(g)
    assert approx.method == "interpolated-k=150" and approx.k == 150
    rel = np.abs(np.asarray(approx.trace) - exact) / exact
    assert rel.max() < INTERPOLATION_TOL
    # the two ends are computed, not interpolated: small and large t agree closely
    assert rel[0] < 1e-3 and rel[-1] < 1e-6
    again = netlsd.heat_trace(g)
    assert again.trace == approx.trace  # fixed v0: deterministic


def test_usde_netlsd_spectrum_of_a_disconnected_graph_is_deflated() -> None:
    vals, method, n_zero = netlsd.spectrum(netlsd.undirected_adjacency(StaticGraph.from_edges(
        6, [0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3])))
    assert method == "exact" and n_zero == 2
    assert np.allclose(vals, [0, 0, 1.5, 1.5, 1.5, 1.5])


@pytest.mark.skipif(importlib.util.find_spec("netlsd") is None, reason="the 'structure' extra is not installed")
def test_usde_netlsd_package_backend_equals_builtin() -> None:
    for g in (ring(40), star(25), barabasi_albert(300, 2, seed=1)):
        ours = netlsd.heat_trace(g)
        theirs = netlsd.heat_trace(g, backend="netlsd")
        assert theirs.method.startswith("netlsd-package")
        assert np.allclose(theirs.trace, ours.trace, rtol=1e-10)


def test_usde_netlsd_missing_package_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real = builtins.__import__

    def no_netlsd(name: str, *a: object, **k: object) -> object:
        if name == "netlsd":
            raise ImportError("no netlsd")
        return real(name, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", no_netlsd)
    with pytest.raises(ValueError, match="unavailable"):
        netlsd.heat_trace(ring(10), backend="netlsd")
