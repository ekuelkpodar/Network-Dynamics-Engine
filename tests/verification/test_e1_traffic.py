"""Verification of the two traffic cellular automata of engine E1.

PM-154 Nagel-Schreckenberg, against Nagel and Schreckenberg, J. Phys. I
France 2, 2221 (1992): an exact Markov-chain calculation on a small ring, the
four update steps applied literally, the exact flow without randomness, the
flows of the source's Fig. 6, and the symmetry it states for v_max = 1.

PM-246 Biham-Middleton-Levine, against Biham, Middleton and Levine, Phys.
Rev. A 46, R6124 (1992), arXiv:cond-mat/9206001: the rule applied to whole
arrays, the one-dimensional case solved in the source, its conservation rules
and the two special configurations of its note 7, and the ensemble-average
velocity of its Fig. 3.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

from unde import analytic, ensemble, models, simulate
from unde.engines import engine_for
from unde.engines.e1_traffic import VehicleCellEngine
from unde.run.config import InitSpec, StopSpec
from unde.substrates.wellmixed import NoGraph


def _start(model: str, params: dict[str, Any], seed: int, variant: str | None = None) -> tuple[Any, Any]:
    """The engine and a freshly initialised run, for tests that follow the cells."""
    spec = models.get(model)
    engine = engine_for(spec.engine, spec.rule_for(variant))
    assert isinstance(engine, VehicleCellEngine)
    compiled = engine.compile(spec, NoGraph(), spec.resolve_params(params), variant)
    return engine, engine.initialise(compiled, InitSpec(), seed)


def _to(engine: Any, state: Any, step: int) -> None:
    engine.advance(state, StopSpec(max_steps=step))


# ------------------------------------------------- Nagel-Schreckenberg
def _ns_outcomes(road: tuple[int, ...], vmax: int, p: float) -> dict[tuple[int, ...], float]:
    """Every result of one update of a ring (``road[i]`` is -1 for an empty
    site, else the speed of the car on it) with its probability, following
    Sec. 2 of the source step by step."""
    n_sites = len(road)
    cars = [i for i in range(n_sites) if road[i] >= 0]
    speeds = []
    for i in cars:
        v = road[i]
        j = next(d for d in range(1, n_sites + 1) if road[(i + d) % n_sites] >= 0)  # next car at i + j
        if v < vmax and j > v + 1:      # 1) acceleration
            v += 1
        if j <= v:                      # 2) slowing down
            v = j - 1
        speeds.append(v)
    # 3) randomization, only for a speed greater than zero; outcomes of probability 0 are left out
    options = [[(v, 1.0)] if v == 0 else [(w, q) for w, q in ((v, 1.0 - p), (v - 1, p)) if q > 0.0]
               for v in speeds]
    out: dict[tuple[int, ...], float] = {}
    for choice in itertools.product(*options):
        prob = 1.0
        new = [-1] * n_sites
        for i, (v, q) in zip(cars, choice, strict=True):
            prob *= q
            new[(i + v) % n_sites] = v  # 4) car motion
        key = tuple(new)
        out[key] = out.get(key, 0.0) + prob
    return out


def test_nagel_schreckenberg_matches_exact_markov_chain() -> None:
    """Two cars on a ring of 6 sites, v_max = 2, p = 0.3: the mean speed after
    1, 2 and 3 time steps (averaged over the random start) and the long-run
    flow, computed exactly from the transition probabilities of all states."""
    n_sites, n_cars, vmax, p = 6, 2, 2, 0.3
    starts = []
    for where in itertools.combinations(range(n_sites), n_cars):
        road = [-1] * n_sites
        for i in where:
            road[i] = 0
        starts.append(tuple(road))
    index: dict[tuple[int, ...], int] = {}
    rows: list[dict[int, float]] = []
    todo = list(starts)
    for s in todo:
        index.setdefault(s, len(index))
    k = 0
    while k < len(todo):
        row = {}
        for nxt, prob in _ns_outcomes(todo[k], vmax, p).items():
            if nxt not in index:
                index[nxt] = len(index)
                todo.append(nxt)
            row[index[nxt]] = prob
        rows.append(row)
        k += 1
    m = len(todo)
    trans = np.zeros((m, m))
    for i, row in enumerate(rows):
        for j, prob in row.items():
            trans[i, j] = prob
    assert np.allclose(trans.sum(axis=1), 1.0)
    speed = np.array([sum(v for v in s if v > 0) / n_cars for s in todo])   # mean speed just used

    # transient: distribution after t steps from a uniformly random start at rest
    dist = np.zeros(m)
    for s in starts:
        dist[index[s]] += 1.0 / len(starts)
    exact = []
    for _ in range(3):
        dist = dist @ trans
        exact.append(float(dist @ speed))
    params = {"road_length": n_sites, "density": n_cars / n_sites, "max_speed": vmax, "slowdown": p}
    n_runs = 1500
    seen = np.array([simulate("PM-154", params=params, max_steps=3, seed=1000 + s).series["mean speed"][1:]
                     for s in range(n_runs)])
    # a mean speed lies in [0, 2]: its standard deviation is at most 1, so the standard
    # error of the mean of 1500 runs is at most 0.026; the sample value is used
    se = seen.std(axis=0, ddof=1) / np.sqrt(n_runs)
    assert np.all(se < 0.026)
    assert np.all(np.abs(seen.mean(axis=0) - np.array(exact)) < 4.0 * se), (seen.mean(axis=0), exact)

    # long run: the stationary distribution (Cesaro average of the powers, any period averages out)
    late = np.linalg.matrix_power(trans, 4096)
    stationary = np.mean([dist @ late @ np.linalg.matrix_power(trans, r) for r in range(12)], axis=0)
    assert np.allclose(stationary @ trans, stationary, atol=1e-12)
    flow = float(stationary @ speed) * n_cars / n_sites
    ens = ensemble("PM-154", params=params, n=64, max_steps=20000, seed=3)
    q = ens.scalars["flow"]
    se_q = q.std(ddof=1) / np.sqrt(q.size)
    assert se_q < 0.005 * flow                      # the comparison can tell 0.5 % apart
    assert abs(q.mean() - flow) < 4.0 * se_q, (q.mean(), flow, se_q)
    assert np.all(ens.scalars["averaged_time_steps"] == 20000 - 10 * n_sites)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_nagel_schreckenberg_follows_the_four_steps(p: float) -> None:
    """With p = 0 or p = 1 nothing is left to chance after the start, and the
    cells must follow the source's four steps exactly, car by car."""
    n_sites, vmax = 60, 3
    engine, state = _start("PM-154", {"road_length": n_sites, "density": 0.3, "max_speed": vmax,
                                      "slowdown": p}, seed=4)
    d = state.data
    assert d["pos"].size == 18 and np.all(d["vel"] == 0) and np.unique(d["pos"]).size == 18
    road = [-1] * n_sites
    for cell in d["pos"]:
        road[int(cell)] = 0
    current = tuple(road)
    moved = False
    for step in range(1, 81):
        (current, prob), = _ns_outcomes(current, vmax, p).items()
        assert prob == pytest.approx(1.0)
        _to(engine, state, step)
        got = [-1] * n_sites
        for cell, v in zip(d["pos"], d["vel"], strict=True):
            got[int(cell)] = int(v)
        assert tuple(got) == current, step
        mean = sum(v for v in current if v > 0) / 18
        assert state.rows[-1][0] == pytest.approx(mean) and state.rows[-1][1] == pytest.approx(mean * 18 / n_sites)
        moved = moved or mean > 0
    # with p = 1 a car that has just reached speed 1 loses it again: nobody ever moves
    assert moved == (p == 0.0)


def test_nagel_schreckenberg_without_randomness() -> None:
    """p = 0: the road settles into a pattern with flow min(rho v_max, 1 - rho)
    exactly (free flow at full speed below density 1/(v_max + 1), one car per
    time step through every empty site above)."""
    for vmax in (1, 2, 5):
        for density in (0.05, 0.15, 0.2, 0.4, 0.5, 0.8):
            for seed in (0, 1):
                run = simulate("PM-154", road_length=200, density=density, max_speed=vmax, slowdown=0.0,
                               max_steps=4000, seed=seed)
                expected = analytic.traffic_deterministic_flow(density, vmax)
                assert expected == pytest.approx(min(density * vmax, 1 - density))
                assert run.scalars["flow"] == pytest.approx(expected, abs=1e-12), (vmax, density)
                assert run.scalars["averaged_time_steps"] == 2000
    full = simulate("PM-154", road_length=50, density=1.0, max_steps=100)
    assert full.stop_reason == "absorbed" and full.scalars["flow"] == 0.0 and full.scalars["jammed"] == 1


def test_nagel_schreckenberg_flows_of_figure_6() -> None:
    """Fig. 6 (v_max = 5, 10^4 sites, long-time averages; its label reads p.5):
    flow 0.268 at density 0.060, 0.318 at 0.079 and 0.308 at 0.140, read off
    the plot to about 0.002.  Sec. 5: the maximum of the flow is 0.32; free
    traffic moves at 4.5 sites per time step on average.

    Averaged here over 5·10^4 time steps after the source's warm-up of 10 L;
    two runs of 2·10^5 averaged steps differed by 3·10^-4, so the scatter of
    one such run is below 10^-3.  Tolerance: 0.003."""
    flows = {}
    for density, read in ((0.060, 0.268), (0.079, 0.318), (0.140, 0.308)):
        run = simulate("PM-154", density=density, record_every=1000, max_steps=150, seed=2)
        assert run.scalars["n_cells"] == 10000 and run.scalars["averaged_time_steps"] == 50000
        flows[density] = run.scalars["flow"]
        assert run.scalars["flow"] == pytest.approx(read, abs=0.003), density
        assert run.scalars["flow"] == pytest.approx(density * run.scalars["mean_speed"])
    assert flows[0.060] / 0.060 == pytest.approx(4.5, abs=0.03)      # free traffic: v_max - p
    assert flows[0.079] > flows[0.140] > flows[0.060]                # the change-over near 0.08
    assert flows[0.079] == pytest.approx(0.32, abs=0.005)


def test_nagel_schreckenberg_vmax_1_is_symmetric() -> None:
    """Sec. 3: for v_max = 1 the parallel update gives a flow q(rho) that 'is
    also symmetric with respect to rho = 1/2'."""
    def flow(density: float) -> tuple[float, float]:
        ens = ensemble("PM-154", n=12, road_length=1000, density=density, max_speed=1, slowdown=0.5,
                       record_every=100, max_steps=200, seed=7)
        q = ens.scalars["flow"]
        return float(q.mean()), float(q.std(ddof=1) / np.sqrt(q.size))

    values = {rho: flow(rho) for rho in (0.2, 0.8, 0.35, 0.65)}
    for low, high in ((0.2, 0.8), (0.35, 0.65)):
        (a, sa), (b, sb) = values[low], values[high]
        assert abs(a - b) < 4.0 * np.hypot(sa, sb), (low, a, b)
        assert np.hypot(sa, sb) < 0.01 * a           # 1 % would be seen
    assert values[0.35][0] - values[0.2][0] > 20.0 * values[0.2][1]   # and q does depend on rho


# --------------------------------------------- Biham-Middleton-Levine
def _grid(state: Any) -> np.ndarray:
    c = state.compiled.data
    return np.array(state.data["occ"], dtype=np.int64).reshape(c["rows"], c["cols"])


def _bml_step(g: np.ndarray, kind: int) -> tuple[np.ndarray, int]:
    """Move every arrow of one kind (1: right, along a row; 2: up, along a
    column) whose next site is empty at the start; returns the new grid and
    the number that moved."""
    axis = 1 if kind == 1 else 0
    moves = (g == kind) & (np.roll(g, -1, axis=axis) == 0)
    out = g.copy()
    out[moves] = 0
    out[np.roll(moves, 1, axis=axis)] = kind
    return out, int(moves.sum())


@pytest.mark.parametrize("density", [0.3, 0.5])
def test_bml_matches_direct_array_update(density: float) -> None:
    """Model I: right arrows move in even time steps, up arrows in odd ones."""
    engine, state = _start("PM-246", {"side": 16, "density": density}, seed=9)
    g = _grid(state)
    n_right, n_up = int((g == 1).sum()), int((g == 2).sum())
    assert n_right == n_up == round(density * 256 / 2)
    total = 0
    for t in range(300):
        kind = 1 if t % 2 == 0 else 2
        g, moved = _bml_step(g, kind)
        total += moved
        _to(engine, state, t + 1)
        if state.stop_reason == "absorbed":
            break
        assert np.array_equal(_grid(state), g), t
        # the recorded speed of the kind that moved: moves / attempts
        assert state.rows[-1][kind] == pytest.approx(moved / (n_right if kind == 1 else n_up))
    assert total > 0
    # every arrow is where the occupation grid says
    d = state.data
    assert np.array_equal(d["occ"][d["pos"]], d["stream"] + 1)


def test_bml_one_kind_of_arrow_is_rule_184() -> None:
    """The source's one-dimensional analog: arrows of one kind on a ring move
    with velocity 1 below density 1/2 and (1 - p)/p above, whatever the start.
    With right arrows only, every row of the grid is such a ring."""
    side = 40
    for density in (0.3, 0.7):
        run = simulate("PM-246", side=side, density=density, right_share=1.0, max_steps=8 * side * 6, seed=2)
        per_row = np.bincount(run.events["vehicle_row"], minlength=side)
        assert per_row.sum() == round(density * side * side) and np.all(run.events["vehicle_stream"] == 0)
        if density > 0.5:
            assert per_row.min() > side // 2    # every row above 1/2
        exact = sum(n * min(1.0, (side - n) / n) for n in per_row if n) / per_row.sum()
        assert run.scalars["mean_speed"] == pytest.approx(exact, abs=1e-12)
        assert run.scalars["mean_speed_right"] == pytest.approx(exact, abs=1e-12)
    assert analytic.traffic_deterministic_flow(0.7) == pytest.approx(0.7 * (1 - 0.7) / 0.7)


def _place(state: Any, grid: np.ndarray) -> None:
    """Put the arrows of a run on the cells of ``grid`` (1: right, 2: up)."""
    d = state.data
    flat = grid.ravel()
    right, up = np.flatnonzero(flat == 1), np.flatnonzero(flat == 2)
    assert right.size == int((d["stream"] == 0).sum()) and up.size == int((d["stream"] == 1).sum())
    d["pos"][:] = np.concatenate([right, up])
    d["occ"][:] = flat
    d["vel"][:] = 0


def test_bml_conservation_and_special_configurations() -> None:
    """The 2N conservation rules (right arrows per row, up arrows per column),
    and note 7: a configuration with density 2/3 in which every arrow always
    moves, and a static configuration with density 2/N."""
    side = 24
    engine, state = _start("PM-246", {"side": side, "density": 0.3}, seed=1)
    before = _grid(state)
    _to(engine, state, 500)
    after = _grid(state)
    assert not np.array_equal(before, after)
    assert np.array_equal((before == 1).sum(axis=1), (after == 1).sum(axis=1))
    assert np.array_equal((before == 2).sum(axis=0), (after == 2).sum(axis=0))

    # density 2/3, v = 1: diagonals of right arrows, empty sites and up arrows
    r, c = np.indices((side, side))
    bands = np.array([1, 0, 2])[(r + c) % 3]
    engine, state = _start("PM-246", {"side": side, "density": 2 / 3}, seed=1)
    _place(state, bands)
    _to(engine, state, 400)
    assert state.stop_reason is None and all(row[0] == 1.0 for row in state.rows[2:])
    assert engine.scalars(state)["mean_speed"] == 1.0 and engine.scalars(state)["density"] == pytest.approx(2 / 3)

    # density 2/N, static: a closed staircase in which each arrow blocks the one behind it
    stairs = np.zeros((side, side), np.int64)
    idx = np.arange(side)
    stairs[idx, idx] = 1
    stairs[idx, (idx + 1) % side] = 2
    engine, state = _start("PM-246", {"side": side, "density": 2 / side}, seed=1)
    _place(state, stairs)
    _to(engine, state, 400)
    assert state.stop_reason == "absorbed" and state.step == 2
    assert np.array_equal(_grid(state), stairs)
    out = engine.scalars(state)
    assert out["jammed"] == 1 and out["mean_speed"] == 0.0 and out["n_vehicles"] == 2 * side


def test_bml_transition_of_figure_3() -> None:
    """Fig. 3: the ensemble-average velocity against the density.  Read off the
    curves (to about 0.03): 16 x 16: 0.92 at p = 0.36 and 0.21 at 0.445;
    32 x 32: 0.99 at 0.31 and 0.015 at 0.44.

    Each run lasts 2·10^5 time steps (10^5 for 32 x 32 at 0.31), many times the
    median equilibration times of the source's Fig. 4 at these densities (a
    few thousand), unless it jams first.  The mean over the runs is compared
    with the value read; the tolerance is three standard errors of that mean
    plus the 0.03 of the reading.  The size of the source's ensembles is not
    given.  When this test was written, 200 runs per point gave 0.902, 0.209,
    0.986 and 0.020 (and 0.958, 0.777, 0.456 at p = 0.30, 0.40, 0.43 on
    16 x 16, where the figure shows 0.955, 0.82, 0.42).
    """
    for side, density, read, n, records in ((16, 0.36, 0.92, 120, 100), (16, 0.445, 0.21, 120, 100),
                                            (32, 0.31, 0.99, 60, 50), (32, 0.44, 0.015, 100, 100)):
        ens = ensemble("PM-246", n=n, side=side, density=density, record_every=2000,
                       max_steps=records, seed=11)
        v = ens.scalars["mean_speed"]
        se = float(v.std(ddof=1) / np.sqrt(v.size))
        assert abs(float(v.mean()) - read) < 3.0 * se + 0.03, (side, density, float(v.mean()), se)
        assert np.all(v[ens.scalars["jammed"] == 1] == 0.0)
    # Figs. 1 and 2: 32 x 32 at p = 0.25 ends with v = 1; a jam at p = 418/1024 has v = 0
    free = simulate("PM-246", max_steps=20000, seed=1)
    assert free.scalars["mean_speed"] == 1.0 and free.scalars["jammed"] == 0
    assert free.scalars["n_vehicles"] == 256


def test_bml_model_ii_matches_direct_update() -> None:
    """Model II (variant): all arrows move in every time step; a site wanted by
    a right and an up arrow goes to one of them.  Checked against the array
    rule: sites wanted by one arrow are taken, contested sites are taken by
    exactly one of the two, and each side wins about half the time."""
    engine, state = _start("PM-246", {"side": 24, "density": 0.3}, seed=5, variant="model-II")
    g = _grid(state)
    wins = [0, 0]
    for t in range(400):
        want_r = (g == 1) & (np.roll(g, -1, axis=1) == 0)
        want_u = (g == 2) & (np.roll(g, -1, axis=0) == 0)
        to_r, to_u = np.roll(want_r, 1, axis=1), np.roll(want_u, 1, axis=0)   # the sites aimed at
        both = to_r & to_u
        _to(engine, state, t + 1)
        if state.stop_reason == "absorbed":
            break
        new = _grid(state)
        expected = g.copy()
        expected[want_r & ~np.roll(both, -1, axis=1)] = 0
        expected[want_u & ~np.roll(both, -1, axis=0)] = 0
        expected[to_r & ~both] = 1
        expected[to_u & ~both] = 2
        free = ~both & ~np.roll(both, -1, axis=1) & ~np.roll(both, -1, axis=0)
        assert np.array_equal(new[free], expected[free]), t
        # contested sites: exactly one of the two arrows moved in, the other stayed
        for r, c in zip(*np.nonzero(both), strict=True):
            left, below = new[r, c - 1], new[r - 1, c]
            assert (new[r, c], left, below) in ((1, 0, 2), (2, 1, 0)), t
            wins[int(new[r, c]) - 1] += 1
        assert (new == 1).sum() == (g == 1).sum() and (new == 2).sum() == (g == 2).sum()
        g = new
    n = sum(wins)
    assert n > 200
    # a fair coin: within 4 standard deviations of n/2
    assert abs(wins[0] - n / 2) < 4.0 * np.sqrt(n) / 2, wins
