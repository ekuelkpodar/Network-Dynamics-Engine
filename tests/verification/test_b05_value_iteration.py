"""Verification of PM-494, Bellman's Markovian decision process (J. Math.
Mech., 1957)."""

from __future__ import annotations

import numpy as np
import pytest

from unde import simulate
from unde.analytic_value_iteration import vi_best_gain, vi_iterate, vi_policy_gain, vi_step
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-494")


def _process(m: int, k: int, d: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Conditions (2.2): b >= 0, a_ij(q) >= d > 0, rows summing to one."""
    rng = np.random.default_rng(seed)
    b = rng.random((m, k))
    w = rng.random((k, m, m)) + d * m
    return b, w / w.sum(axis=2, keepdims=True)


def test_values_grow_like_n_r() -> None:
    """The Theorem (Eq. 2.3): f_N(i) ~ N r with r of Eq. (2.4), and Sec. 5:
    f_N(i) - N r - x_i stays bounded, whatever f_0 = c."""
    for seed in range(4):
        b, a = _process(5, 3, 0.05, seed)
        assert a.min() >= 0.05 / 1.5
        r, x, _ = vi_best_gain(b, a)
        c = np.random.default_rng(seed).normal(0, 5, 5)
        fs = vi_iterate(b, a, c, 400)
        dev = np.array([f - n * r - x for n, f in enumerate(fs)])
        assert np.abs(dev).max() < 50  # bounded (Eq. 5.1)
        assert np.ptp(dev[-50:], axis=0).max() < 1e-9  # and in fact settles
        assert fs[-1] / 400 == pytest.approx(np.full(5, r), abs=0.05)


def test_gain_and_bias_solve_the_optimality_equation() -> None:
    """Sec. 4: with q-bar the best fixed decisions, r + x_i = b_i(q-bar) +
    sum_j a_ij(q-bar) x_j (Eq. 4.1) also solves the non-linear system
    r + x_i = max_q [b_i(q) + sum_j a_ij(q) x_j] (Eq. 4.2)."""
    for seed in range(6):
        b, a = _process(4, 3, 0.1, seed)
        r, x, pol = vi_best_gain(b, a)
        rr, xx = vi_policy_gain(b, a, pol)
        assert rr == pytest.approx(r) and xx == pytest.approx(x)
        f, choice = vi_step(b, a, x)
        assert f == pytest.approx(r + x, abs=1e-10)
        assert vi_policy_gain(b, a, choice)[0] == pytest.approx(r)


def test_engine_on_a_network() -> None:
    """On a connected network (the relaxed condition of Sec. 6), the engine's
    values follow Eq. (1.1); the one-stage increases close in on the best
    gain r of Eq. (2.4), and the final decisions earn r."""
    ring = StaticGraph.from_edges(6, np.arange(6), (np.arange(6) + 1) % 6)
    res = simulate(M, ring, {"K": 2}, seed=3)
    assert res.stop_reason == "absorbed"
    ev = res.events
    bb = ev["rewards"].reshape(6, 2)
    a = np.zeros((2, 6, 6))
    a[ev["move_decision"], ev["move_from"], ev["move_to"]] = ev["move_probability"]
    assert np.allclose(a.sum(axis=2), 1.0)
    for i in range(6):  # moves only to the node itself and its two neighbours
        assert set(np.nonzero(a[0, i])[0]) <= {i, (i + 1) % 6, (i - 1) % 6}
    r, _x, _ = vi_best_gain(bb, a)
    fs = vi_iterate(bb, a, np.zeros(6), int(res.scalars["stages"]))
    assert res.node["value"] == pytest.approx(fs[-1])
    assert res.scalars["largest_increase"] == pytest.approx(r, abs=1e-9)
    assert res.scalars["smallest_increase"] == pytest.approx(r, abs=1e-9)
    assert res.scalars["policy_gain"] == pytest.approx(r, abs=1e-9)


def test_separate_systems_have_separate_rates() -> None:
    """Secs. 6-7: the result needs one interlinked system; two separate
    systems keep their own rates, so f_N(i) / N differs between them."""
    g = StaticGraph.from_edges(6, np.array([0, 1, 2, 3, 4, 5]), np.array([1, 2, 0, 4, 5, 3]))
    res = simulate(M, g, {"K": 2}, seed=1, max_steps=3000)
    assert res.stop_reason == "step-limit"
    rate = res.node["value"] / 3000
    assert abs(rate[:3].mean() - rate[3:].mean()) > 1e-3
    assert np.ptp(rate[:3]) < 1e-3 and np.ptp(rate[3:]) < 1e-3
