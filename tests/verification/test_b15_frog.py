"""PM-507, the frog model.

Checked against O.S.M. Alves, F.P. Machado and S.Yu. Popov, 'The shape
theorem for the frog model' (arXiv math/0102182v1, the preprint of Ann.
Appl. Probab. 12 (2002) 533-546; built from it with Ekue's approval).  The
paper proves limit theorems without numbers, so the checks are its
statements at finite times: the woken set lies in the diamond (A is inside
D); it grows linearly and its rescaled shape concentrates (Theorem 1.1);
more frogs per site give a larger shape; many frogs give flat edges on the
boundary of D away from the axes (Theorem 1.2); heavy-tailed numbers of
frogs with delta < d give the full diamond (Theorem 1.3).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-507")


def _sims(seeds: range, variant: str | None = None, **params: float) -> list[dict]:
    out = []
    for seed in seeds:
        r = simulate(MODEL, None, params, seed=seed, variant=variant)
        assert r.stop_reason == "absorbed"
        out.append(r.scalars)
    return out


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def test_woken_set_stays_in_the_diamond() -> None:
    """A frog moves one site per step, so a site at l1 distance r cannot be woken before time
    r and the rescaled set stays inside D = {|x|_1 <= 1} (Section 1).  At time one the single
    frog at the origin has woken exactly one neighbour."""
    for kw in ({"dim": 1.0}, {"dim": 2.0}, {"dim": 3.0, "horizon": 30.0},
               {"dim": 2.0, "frogs": 5.0}):
        for s in _sims(range(2), **kw):
            assert s["outside_diamond"] == 0 and s["woken_before_distance"] == 0
            assert s["max_speed"] <= 1.0
    for s in _sims(range(2), variant="heavy_tailed", horizon=60.0):
        assert s["outside_diamond"] == 0 and s["woken_before_distance"] == 0
    for s in _sims(range(5), horizon=1.0, report=1.0):
        assert s["awake_sites"] == 2


def test_front_grows_linearly_not_diffusively() -> None:
    """Theorem 1.1: the boundary grows linearly, although a single walk moves only about
    sqrt(n).  The front speed along the axis is the same at n = 50 and n = 200, and the woken
    area grows like n^2."""
    short = _sims(range(4), horizon=50.0)
    long = _sims(range(4), horizon=200.0)
    assert abs(_mean(short, "axis_speed") - _mean(long, "axis_speed")) < 0.05
    assert _mean(long, "axis_speed") > 0.5
    assert _mean(long, "awake_sites") / _mean(short, "awake_sites") > 13


def test_rescaled_shape_concentrates() -> None:
    """Theorem 1.1: xi_n / n converges in probability to A, so the scatter of the rescaled
    front over independent runs shrinks as n grows."""
    early = [s["axis_speed"] for s in _sims(range(8), horizon=25.0)]
    late = [s["axis_speed"] for s in _sims(range(8), horizon=200.0)]
    assert np.std(late) < 0.6 * np.std(early)


def test_more_frogs_give_a_larger_shape() -> None:
    """Section 1: augmenting the initial configuration augments the asymptotic shape."""
    axis = [_mean(_sims(range(3), frogs=float(m)), "axis_speed") for m in (1, 2, 3)]
    share = [_mean(_sims(range(3), frogs=float(m)), "diamond_share") for m in (1, 2, 3)]
    assert axis[0] < axis[1] < axis[2]
    assert share[0] < share[1] < share[2]


def test_flat_edge_for_many_frogs() -> None:
    """Theorem 1.2: for m large enough A_m contains the parts of the boundary of D with
    min(|x_1|, |x_2|) >= beta, a flat edge.  With three frogs per site the diagonal front sits
    on the boundary of the diamond while the axis front does not; with one frog neither."""
    for s in _sims(range(3), frogs=3.0):
        assert s["diagonal_speed"] > 0.97
        assert s["axis_speed"] < 0.95
    for s in _sims(range(3), frogs=1.0):
        assert s["diagonal_speed"] < 0.9


def test_full_diamond_for_heavy_tails() -> None:
    """Theorem 1.3: if P[eta >= (2d)^n] >= n^-delta with delta < d and eta >= 1, the shape
    is the whole diamond.  With delta = 1 < 2 the axis front reaches the corner of D and the
    woken set fills it, far beyond the one-frog shape."""
    heavy = _sims(range(3), variant="heavy_tailed", delta=1.0)
    plain = _sims(range(3))
    assert _mean(heavy, "axis_speed") > 0.95 and _mean(heavy, "diamond_share") > 0.97
    assert _mean(plain, "axis_speed") < 0.7 and _mean(plain, "diamond_share") < 0.6


def test_one_dimension_also_grows_linearly() -> None:
    """Section 3: the hypotheses also hold for d = 1 (E T(0, 1) is finite), so the front
    moves at a constant speed below one."""
    def speed(rows: list[dict]) -> float:  # half the woken interval per step
        return float(np.mean([r["awake_sites"] / (2 * r["steps"]) for r in rows]))

    a = _sims(range(6), dim=1.0, horizon=400.0)
    b = _sims(range(6), dim=1.0, horizon=1600.0)
    assert abs(speed(a) - speed(b)) < 0.03
    assert 0.3 < speed(b) < 0.9
