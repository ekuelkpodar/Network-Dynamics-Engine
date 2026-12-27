"""PM-568, colliding cascades model.

Checked against A. Gabrielov, V. Keilis-Borok, I. Zaliapin and W. I. Newman,
'Critical transitions in colliding cascades', Phys. Rev. E 62 (2000) 237:
the steady loads (Eqs. 2.5-2.6), load flowing down and failures climbing up
the hierarchy (Fig. 3), the Gutenberg-Richter distribution (Fig. 5) and the
seismic cycle with a premonitory rise of activity (Figs. 2 and 4).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from unde import simulate
from unde.analytic_colliding import (
    broken_steady_load,
    dimensionless_alpha,
    dimensionless_gamma,
    failure_threshold,
    level_sizes,
    rupture_area,
    time_unit,
    ultrametric_distance,
    whole_steady_load,
)
from unde.engines.e7_colliding import _seed, advance, build_tree
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-568")
RUN: dict[str, Any] = {}


def _default() -> Any:
    if "run" not in RUN:
        RUN["run"] = simulate(MODEL, None, {}, seed=1)
    return RUN["run"]


def test_loads_settle_at_the_steady_states_and_cannot_fail_unaided() -> None:
    """Without juvenile cracking every element settles at 1/(1+gamma) (Eq. 2.5), below the
    threshold 1, so nothing ever fails (Sec. II D); a broken element drains to 1/alpha~
    (Eq. 2.6)."""
    quiet = simulate(MODEL, None, {"crack_delay": 1e6, "duration": 60.0}, seed=1)
    assert quiet.scalars["events"] == 0
    assert np.allclose(quiet.node["load"], whole_steady_load(0.2), atol=1e-6)
    assert abs(whole_steady_load(0.2) - 1 / 1.2) < 1e-15
    assert failure_threshold(1.096, 1.03, 2, 0) < whole_steady_load(0.2) < failure_threshold(
        1.096, 1.03, 1, 2)
    assert dimensionless_gamma(0.4, 2.0) == 0.2 and dimensionless_alpha(13.6, 4.0, 2.0) == 27.2
    assert time_unit(3.0, 2.0) == 1.5
    run = _default()
    top = np.array(run.series["load of the top element"])
    broken = top[top < 0.1]
    assert broken.size > 10
    assert abs(np.median(broken) - broken_steady_load(27.2)) < 0.1 * broken_steady_load(27.2)


def test_load_cascades_down_and_failures_cascade_up() -> None:
    """From an unloaded start the load reaches the levels one after another, top first
    (a direct cascade); the first failures are at the bottom, and failures then reach
    each level in turn up to the top (an inverse cascade, Fig. 3)."""
    level, position, parent, children, siblings = build_tree(7)
    assert [int(np.sum(level == m)) for m in range(1, 8)] == level_sizes(7)
    n = len(level)
    load, broken = np.zeros(n), np.zeros(n, np.bool_)
    crack, heal = np.full(n, -1.0), np.full(n, -1.0)
    buffers = (np.zeros(64), np.zeros(64, np.int64), np.zeros(64, np.int64),
               np.zeros(64, np.int64))
    _seed(1)
    advance(load, broken, crack, heal, level, parent, children, siblings, 0.0, 2500, 0.002,
            0.2, 27.2, 0.9, 1.096, 1.03, 0.1, 3.0, 3.4, 2, *buffers, position, 0, 1)
    means = [float(load[level == m].mean()) for m in range(1, 8)]
    assert all(a < b for a, b in itertools.pairwise(means[:5]))
    assert not broken.any()
    run = _default()
    times = np.array(run.scalars["event_times"])
    mags = np.array(run.scalars["event_magnitudes"])
    assert mags[0] == 1
    first = [times[mags == m][0] for m in range(1, 8)]
    assert all(a <= b for a, b in itertools.pairwise(first))
    assert ultrametric_distance(1, 0, 1, 1) == 0.5 and ultrametric_distance(1, 0, 2, 1) == 1 / 3
    assert ultrametric_distance(1, 0, 3, 0) == 0.0
    assert rupture_area(7, 7) == 1.0 and rupture_area(1, 7) == 3.0 ** -6


def test_event_sizes_follow_a_gutenberg_richter_law() -> None:
    """log10 N(>= m) falls linearly with magnitude (Eq. 3.1, Fig. 5); every magnitude 1-7
    occurs, and a sizeable share of events are aftershocks by the Appendix's rule."""
    s = _default().scalars
    counts = np.array(s["events_by_magnitude"], dtype=float)
    assert (counts > 0).all()
    cumulative = np.log10(np.cumsum(counts[::-1])[::-1])
    m = np.arange(1, 8)
    slope, intercept = np.polyfit(m, cumulative, 1)
    assert np.max(np.abs(cumulative - (slope * m + intercept))) < 0.15
    assert 0.3 < -slope < 0.8
    assert 0.25 < s["aftershock_share"] < 0.5


def test_seismic_cycles_with_a_premonitory_rise() -> None:
    """Major (magnitude-7) events recur; main shocks of magnitude 2 and up are much more
    frequent in the last two time units before a major event than over the cycle as a
    whole (Fig. 4, the premonitory rise of Sec. V A 2). Read literally, healing that needs
    its conditions to hold through a whole delay leaves the top broken for good."""
    s = _default().scalars
    major = np.array(s["major_event_times"])
    assert len(major) > 40
    times = np.array(s["event_times"])
    mags = np.array(s["event_magnitudes"])
    main = (~np.array(s["aftershock"])) & (mags >= 2) & (mags < 7)
    late, whole = [], []
    for a, b in itertools.pairwise(major):
        inside = main & (times > a) & (times < b)
        whole.append(inside.sum() / (b - a))
        late.append((inside & (times > b - 2)).sum() / 2)
    assert np.mean(late) > 2.5 * np.mean(whole)
    literal = simulate(MODEL, None, {"duration": 300.0}, seed=1,
                       variant="healing_held_throughout")
    assert len(literal.scalars["major_event_times"]) == 1
    assert literal.node["broken"][-1] == 1.0
