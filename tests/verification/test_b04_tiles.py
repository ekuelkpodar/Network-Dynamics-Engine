"""Verification of PM-523, Rothemund and Winfree's Tile Assembly Model
(Proc. 32nd ACM STOC, 459-468, 2000)."""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_tiles import (
    ta_assemble,
    ta_binary_counter,
    ta_comb_square,
    ta_counter_value,
    ta_free_energy,
    ta_is_square,
    ta_square_2n,
    ta_square_n2,
    ta_terminal,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-523")


def test_binary_counter_counts_at_temperature_two() -> None:
    """Fig. 1: seven tiles at tau = 2; the n-th row above the origin
    represents n in binary, and the same pattern forms whatever the order of
    additions (Prod is a lattice); rule tiles join only once both their east
    and south neighbours are in place."""
    ts = ta_binary_counter()
    assert len(ts.tiles) == 7 and ts.tau == 2
    window = (-6, 0, 0, 40)
    grids = [ta_assemble(ts, np.random.default_rng(s), window) for s in range(4)]
    for g in grids:
        assert [ta_counter_value(ts, g, y, 6) for y in range(1, 41)] == list(range(1, 41))
        assert ta_terminal(ts, g, window) and len(g) == 7 * 41
    assert all(g == grids[0] for g in grids[1:])
    r = simulate(M, None, {"N": 5}, seed=3)
    assert r.scalars["counter_rows_correct"] == r.scalars["counter_rows"] == 31
    assert r.stop_reason == "absorbed" and r.scalars["terminal"]


def test_counter_tiles_are_disordered_at_temperature_one() -> None:
    """Sec. 2: 'For the same tile set at tau = 1 ... tiles may be added even
    when one of two neighbors is a mismatch, and thus many disordered
    assemblies are produced.'"""
    wrong = 0
    shapes = set()
    for s in range(6):
        r = simulate(M, None, {"N": 4}, seed=s, variant="counter-tau1")
        wrong += r.scalars["counter_rows"] - r.scalars["counter_rows_correct"]
        ev = r.events
        shapes.add(tuple(sorted(zip(ev["x"].tolist(), ev["y"].tolist(), ev["tile"].tolist(), strict=True))))
    assert wrong > 20 and len(shapes) == 6


def test_theorem_one_n_squared_tiles_at_temperature_one() -> None:
    """Theorem 1 and Fig. 2: N^2 tiles with unique side labels uniquely
    produce the full N x N square at tau = 1; the comb of 2N - 1 tiles gives
    an N x N square that is not full; with fewer than N^2 tiles a full square
    is not uniquely produced at tau = 1, e.g. the 2N tiles of Fig. 4a overgrow."""
    for n in (3, 4, 6):
        ts = ta_square_n2(n)
        assert len(ts.tiles) == n * n
        grids = [ta_assemble(ts, np.random.default_rng(s)) for s in range(3)]
        assert all(ta_is_square(ts, g, n, full=True) and ta_terminal(ts, g) for g in grids)
        assert all(g == grids[0] for g in grids)
        assert ta_free_energy(ts, grids[0]) == 2 * n * (n - 1)
        comb = ta_comb_square(n)
        g = ta_assemble(comb, np.random.default_rng(0))
        assert len(comb.tiles) == 2 * n - 1 and ta_is_square(comb, g, n) and not ta_is_square(comb, g, n, full=True)
    r = simulate(M, None, {"N": 5}, seed=0, variant="square-2n-tau1")
    assert not r.scalars["is_square"] and r.scalars["tiles_placed"] > 25


def test_theorem_two_two_n_tiles_at_temperature_two() -> None:
    """Theorem 2 and Fig. 4a: 2N tiles uniquely produce the full N x N square
    at tau = 2 (10 tiles for 5 x 5): borders grow by single strength-2 bonds,
    the blank tile fills in by two cooperative strength-1 bonds."""
    for n in (2, 5, 9):
        ts = ta_square_2n(n)
        assert len(ts.tiles) == 2 * n
        for s in range(3):
            r = simulate(M, None, {"N": n}, seed=s, variant="square-2n")
            assert r.scalars["is_full_square"] and r.scalars["terminal"]
            assert r.scalars["tile_types"] == 2 * n
            # bonds: 2(n - 1) strength-2 border bonds and (n - 1)^2 * 2 strength-1 blank bonds
            assert r.scalars["free_energy"] == 4 * (n - 1) + 2 * (n - 1) ** 2


def test_engine_matches_the_analytic_assembly() -> None:
    """The engine's final assembly is the analytic one for uniquely produced
    patterns, every added tile bonds with strength at least tau, and the free
    energy only grows."""
    r = simulate(M, None, {"N": 4}, seed=1, variant="square-n2")
    ts = ta_square_n2(4)
    ev = r.events
    grid = {(int(x), int(y)): int(t) for x, y, t in zip(ev["x"], ev["y"], ev["tile"], strict=True)}
    assert grid == ta_assemble(ts, np.random.default_rng(0))
    g = np.asarray(r.series["free energy G"])
    assert np.all(np.diff(g) >= 1)
    assert r.scalars["is_full_square"]
