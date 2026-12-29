"""PM-382, bucket brigades.

Checked against J. J. Bartholdi III and D. D. Eisenstein, Oper. Res. 44
(1996) 21-34: Theorem 3 (fixed point sum_{j<i} v_j / sum v and rate sum v,
Fig. 5: (1/6, 1/2) and 6 for v = (1, 2, 3)); Theorem 2 (one fixed point from
every start when velocities vary by station); Fig. 6 (v = (3, 1, 2): the
fixed point (1/2, 2/3) repels and the line settles on the four-point cycle
(3/15, 7/15), (7/15, 7/15), (11/15, 11/15), (2/5, 13/15) with rate 60/11);
Section 4 (doubling worker 3 of v = (2, 1, 1) on p = (1/2, 1/4, 1/4) drops the
rate from 4 to 8/3; a slow worker added after a fast one pulls the rate to a
little over two); Section 5 (p = (eps, 1 - eps): rate 1 slowest first,
eps/(1 - eps) reversed); Theorem 4.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.engines.e9_bucket_brigade import boundaries, reset_map, velocity_table
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-382")


def _line(v: list[float], contents: list[float] | np.ndarray, x0: list[float],
          items: int = 300, variation: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    P = boundaries(np.asarray(contents, dtype=float))
    V = velocity_table(np.asarray(v, dtype=float), len(P) - 1, variation)
    x = np.asarray(x0, dtype=float)
    xs, ts = [], []
    for _ in range(items):
        x, t, _ = reset_map(x, P, V)
        xs.append(x.copy())
        ts.append(t)
    return np.array(xs), np.array(ts)


def test_theorem_3_fixed_point_and_rate() -> None:
    """Theorem 3 and Fig. 5: v = (1, 2, 3) settles at (0, 1/6, 1/2) and makes 6 items per time
    unit from every start, and the distance to the fixed point shrinks geometrically."""
    for seed in range(4):
        r = simulate(MODEL, None, {}, seed=seed)
        s = r.scalars
        assert r.stop_reason == "absorbed" and s["slowest_to_fastest"]
        assert np.allclose(s["starts"], [0, 1 / 6, 1 / 2], atol=1e-9)
        assert abs(s["production_rate"] - 6) < 1e-9 and s["capacity"] == 6
    xs, _ = _line([1, 2, 3], np.ones(600), [0, 0.9, 0.95], items=40)
    err = np.max(np.abs(xs - [0, 1 / 6, 1 / 2]), axis=1)
    assert err[5] < 0.3 * err[0] and err[20] < 1e-3 * err[0] and err[-1] < 1e-9
    for v in ([0.7, 1.1, 1.4, 2.0], [1, 1.5]):
        xs, ts = _line(v, np.ones(1000), np.linspace(0, 0.9, len(v)).tolist())
        assert np.allclose(xs[-1], np.concatenate([[0], np.cumsum(v)[:-1]]) / sum(v), atol=2e-3)
        assert abs(1 / ts[-1] - sum(v)) < 1e-2 * sum(v)


def test_unique_fixed_point_with_station_dependent_skills_theorem_2() -> None:
    """Theorem 2 / Lemma 1: with velocities that vary by station (step functions, same
    ordering at every station) and ten unequal stations, all starts reach one fixed point."""
    contents = [0.05, 0.2, 0.1, 0.15, 0.05, 0.1, 0.1, 0.05, 0.15, 0.05]
    ends = []
    for x0 in ([0, 0.1, 0.2], [0, 0.5, 0.9], [0, 0.33, 0.66], [0, 0.85, 0.95]):
        xs, ts = _line([1, 1.8, 2.5], contents, x0, items=400, variation=0.5)
        assert np.allclose(xs[-1], xs[-2]) and np.isclose(ts[-1], ts[-2])
        ends.append((xs[-1], ts[-1]))
    for x, t in ends[1:]:
        assert np.allclose(x, ends[0][0], atol=1e-9) and np.isclose(t, ends[0][1])
    r = simulate(MODEL, None, {"variation": 0.5, "stations": 12, "items": 400}, seed=1).scalars
    r2 = simulate(MODEL, None, {"variation": 0.5, "stations": 12, "items": 400}, seed=9).scalars
    assert np.allclose(r["starts"], r2["starts"]) and np.isclose(r["production_rate"],
                                                                 r2["production_rate"])


def test_figure_6_limit_cycle_and_rate() -> None:
    """Fig. 6: v = (3, 1, 2) has its balance point at (1/2, 2/3), which keeps a line started
    there at rate 6 but repels everything else into the period-4 cycle of the source; the
    long-run rate is 60/11 (to within the 1/600 station length)."""
    xs, ts = _line([3, 1, 2], np.ones(600), [0, 0.5, 2 / 3], items=30)
    assert np.allclose(xs[-1], [0, 0.5, 2 / 3]) and abs(1 / ts[-1] - 6) < 1e-9
    xs, ts = _line([3, 1, 2], np.ones(600), [0, 0.51, 0.66], items=400)
    cycle = {tuple(np.round(x[1:] * 15).astype(int)) for x in xs[-8:]}
    assert cycle == {(3, 7), (7, 7), (11, 11), (6, 13)}
    assert np.max(np.abs(xs[-4:, 1:] * 15 - np.round(xs[-4:, 1:] * 15))) < 15 * 2 / 600
    assert abs(4 / ts[-4:].sum() - 60 / 11) < 0.01 * 60 / 11
    r = simulate(MODEL, None, {"items": 400}, variant="figure_6", seed=3).scalars
    assert abs(r["average_rate_late"] - 60 / 11) < 0.01 * 60 / 11 and not r["slowest_to_fastest"]


def test_faster_worker_can_slow_an_unordered_line() -> None:
    """Section 4: on p = (1/2, 1/4, 1/4), v = (2, 1, 1) makes four items per time unit; doubling
    worker 3's velocity blocks worker 1 and the rate falls to 8/3."""
    _, ts = _line([2, 1, 1], [0.5, 0.25, 0.25], [0, 0.5, 0.75], items=60)
    assert abs(1 / ts[-1] - 4) < 1e-9
    r = simulate(MODEL, None, {"items": 60}, variant="faster_worker_slows_line", seed=2)
    assert abs(r.scalars["production_rate"] - 8 / 3) < 1e-9


def test_order_of_workers_section_5() -> None:
    """Section 5: on p = (eps, 1 - eps) with velocities eps and 1 - eps, slowest first makes one
    item per time unit and the reverse order only eps/(1 - eps)."""
    for eps in (0.1, 0.02):
        _, ts = _line([eps, 1 - eps], [eps, 1 - eps], [0, 0.5], items=60)
        assert abs(1 / ts[-1] - 1) < 1e-9
        _, ts = _line([1 - eps, eps], [eps, 1 - eps], [0, 0.5], items=60)
        assert abs(1 / ts[-1] - eps / (1 - eps)) < 1e-9
    ordered = simulate(MODEL, None, {"stations": 5}, seed=0).scalars["production_rate"]
    reverse = simulate(MODEL, None, {"stations": 5}, variant="fastest_first",
                       seed=0).scalars["average_rate_late"]
    assert reverse < ordered


def test_adding_or_speeding_never_hurts_theorem_4() -> None:
    """Theorem 4: with workers slowest first, adding a worker (anywhere, keeping the order)
    or speeding one up (keeping the order) never lowers the production rate."""
    rng = np.random.default_rng(5)
    for _ in range(25):
        m = int(rng.integers(2, 9))
        contents = rng.random(m) + 0.1
        n = int(rng.integers(1, 4))
        v = np.sort(rng.random(n) * 2 + 0.2)
        x0 = np.concatenate([[0], np.sort(rng.random(n - 1))])
        _, ts = _line(v.tolist(), contents, x0.tolist(), items=400)
        base = 1 / ts[-1]
        v_add = np.sort(np.append(v, rng.random() * 2 + 0.2))
        x_add = np.concatenate([[0], np.sort(rng.random(n))])
        _, ts = _line(v_add.tolist(), contents, x_add.tolist(), items=400)
        assert 1 / ts[-1] >= base * (1 - 1e-9)
        i = int(rng.integers(n))
        v_up = v.copy()
        top = v[i + 1] if i + 1 < n else 1.5 * v[i]     # keep the slowest-first order
        v_up[i] = v[i] + rng.random() * (top - v[i])
        _, ts = _line(v_up.tolist(), contents, x0.tolist(), items=400)
        assert 1 / ts[-1] >= base * (1 - 1e-9)


def test_slow_worker_added_at_the_end() -> None:
    """Section 4: one worker of velocity k = 5 on 100 equal stations makes 5 items per time
    unit; adding a worker of velocity 1 at the end of the line drops it to a little over 2."""
    _, ts = _line([5], np.ones(100), [0], items=10)
    assert abs(1 / ts[-1] - 5) < 1e-9
    _, ts = _line([5, 1], np.ones(100), [0, 0.5], items=400)
    rate = 50 / ts[-50:].sum()
    assert 2 < rate < 2.5
