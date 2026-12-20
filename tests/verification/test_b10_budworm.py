"""PM-343, the spruce budworm and its forest.

Checked against D. Ludwig, D. D. Jones and C. S. Holling, 'Qualitative
analysis of insect outbreak systems: the spruce budworm and forest',
Journal of Animal Ecology 47 (1978) 315-332.
"""

from __future__ import annotations

import math

import numpy as np

from unde import simulate
from unde.analytic_budworm import (
    budworm_balance,
    budworm_consumption_ratio,
    budworm_critical_capacity,
    budworm_critical_growth,
    budworm_cusp,
    budworm_equilibria,
    budworm_fold_slope,
    budworm_folds,
    budworm_forest_can_balance,
    budworm_is_bistable,
    budworm_scaled_capacity,
    budworm_scaled_growth,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-343")
HALF = 1.11          # alpha', larvae per branch
FULL = 25440.0       # K_S, branches per acre


def test_cusp_of_the_fold_curve() -> None:
    """The appendix puts the cusp at mu = sqrt(3), with R = 3^(3/2)/8 and Q = 3^(3/2)."""
    mu, growth, capacity = budworm_cusp()
    assert mu == math.sqrt(3.0)
    assert abs(growth - 3.0 ** 1.5 / 8.0) < 1e-15 and abs(capacity - 3.0 ** 1.5) < 1e-14
    assert abs(growth - 0.650) < 0.001 and abs(capacity - 5.196) < 0.001
    # the two branches of Eqs. A3-A4 meet there
    assert abs(float(budworm_critical_growth(mu)) - growth) < 1e-12
    assert abs(float(budworm_critical_capacity(mu)) - capacity) < 1e-12
    # and the curve has slope -1/16 at the cusp
    assert abs(float(budworm_fold_slope(mu)) + 1.0 / 16.0) < 1e-12
    # below the cusp capacity there is one equilibrium, above it three can coexist
    assert budworm_folds(capacity * 0.9) == ()
    assert not budworm_is_bistable(growth, capacity * 0.9)
    assert budworm_is_bistable(0.3, 50.0)


def test_outbreaks_need_scaled_growth_above_a_half() -> None:
    """'Outbreaks will only occur if R increases above 1/2': the upper fold tends to 1/2."""
    for capacity in (1e3, 1e5, 1e7):
        low, high = budworm_folds(capacity)
        assert low < high
        assert 0.5 < high < 0.5 + 10.0 / capacity
    low, high = budworm_folds(301.8)
    assert abs(high - 0.5017) < 0.001
    # three equilibria between the folds, one outside
    assert budworm_is_bistable(0.5 * (low + high), 301.8)
    assert not budworm_is_bistable(high * 1.01, 301.8)
    assert not budworm_is_bistable(low * 0.99, 301.8)
    # the equilibria really are zeros of Eq. 9's balance
    for root in budworm_equilibria(0.3, 301.8):
        assert abs(float(budworm_balance(root, 0.3, 301.8))) < 1e-9


def test_level_three_aggregate_parameters() -> None:
    """R, Q and M of the Level III column, computed from its own parameter values."""
    assert abs(budworm_scaled_growth(1.52, HALF, 43200.0, FULL) - 0.994) < 0.001
    assert abs(budworm_scaled_capacity(335.0, HALF) - 302.0) < 0.5
    assert abs(budworm_consumption_ratio(0.00195, 335.0, 0.92, 1.0) - 0.71) < 0.005
    # the source also gives M = 1.27 for the transient overshoot K' = 600
    assert abs(budworm_consumption_ratio(0.00195, 600.0, 0.92, 1.0) - 1.27) < 0.005
    assert not budworm_forest_can_balance(0.71) and budworm_forest_can_balance(0.2)


def test_a_growing_forest_brings_one_outbreak() -> None:
    """Fig. 5: one outbreak, the forest peaking near 0.72 K_S, the cycle ending in year 43."""
    run = simulate(M, None, {}, seed=1, max_steps=4000)
    assert run.stop_reason is not None and "collapsed" in run.stop_reason
    assert run.scalars["forest_collapsed"]
    assert run.scalars["outbreaks"] == 1
    assert abs(run.t[-1] - 43.0) < 1.5
    assert abs(run.scalars["largest_surface_fraction"] - 0.72) < 0.01
    # the budworm is held at a fraction of a larva a branch for the first three decades
    years = np.asarray(run.t)
    per_branch = np.asarray(run.series["budworm per branch"])
    assert per_branch[years <= 30.0].max() < 1.0
    assert 400.0 < run.scalars["peak_per_branch"] < 500.0
    # the reserve stays at its capacity until the outbreak, then empties
    reserve = np.asarray(run.series["energy reserve"])
    assert reserve[years <= 35.0].min() > 0.99
    assert run.scalars["final_energy"] < 0.01
    # the outbreak comes once the forest has pushed R past the upper fold
    assert run.scalars["scaled_growth_at_largest_forest"] > run.scalars["upper_fold"]
    assert not run.scalars["forest_can_balance"]


def test_a_young_forest_holds_the_budworm_at_its_endemic_level() -> None:
    """With the forest frozen young, Eq. 3 settles on the smallest root of Eq. 9."""
    surface = 0.1 * FULL
    run = simulate(M, None, {"start_surface": surface}, seed=1, max_steps=400,
                   variant="fixed-forest")
    growth = budworm_scaled_growth(1.52, HALF, 43200.0, surface)
    roots = budworm_equilibria(growth, budworm_scaled_capacity(335.0, HALF))
    assert len(roots) == 3
    assert abs(run.scalars["final_per_branch"] / HALF - roots[0]) < 1e-3
    assert run.scalars["outbreaks"] == 0


def test_a_mature_forest_settles_on_the_outbreak_branch() -> None:
    """With the forest frozen full grown, the only equilibrium left is the outbreak one."""
    run = simulate(M, None, {"start_surface": FULL}, seed=1, max_steps=400, variant="fixed-forest")
    growth = budworm_scaled_growth(1.52, HALF, 43200.0, FULL)
    roots = budworm_equilibria(growth, budworm_scaled_capacity(335.0, HALF))
    assert len(roots) == 1 and roots[0] > 250.0
    assert abs(run.scalars["final_per_branch"] / HALF - roots[0]) < 1.0
    assert run.scalars["outbreaks"] == 1


def test_the_regenerating_model_repeats_outbreaks() -> None:
    """Eqs. 20-22 keep the reserve positive, and r_S = 0.15 gives a period of about 40 years."""
    run = simulate(M, None, {"surface_growth": 0.15}, seed=1, max_steps=4000,
                   variant="regenerating")
    assert run.stop_reason == "step-limit"
    assert run.scalars["outbreaks"] >= 5
    assert abs(run.scalars["mean_period"] - 40.0) < 3.0
    assert np.asarray(run.series["energy reserve"]).min() > 0.0
    periods = np.diff(np.asarray(run.events["outbreak_year"]))
    assert periods.std() < 0.1          # the cycle is a limit cycle, not a transient
    # the plain model collapses instead
    plain = simulate(M, None, {"surface_growth": 0.15}, seed=1, max_steps=4000)
    assert plain.scalars["forest_collapsed"]


def test_a_light_eater_lets_the_forest_balance() -> None:
    """M <= 1/4 is the condition of Eq. 17 for the trees to hold an equilibrium."""
    light = 0.25 * 0.92 * 1.0 / 335.0
    assert abs(budworm_consumption_ratio(light, 335.0, 0.92, 1.0) - 0.25) < 1e-12
    run = simulate(M, None, {"consumption": 0.5 * light}, seed=1, max_steps=4000)
    assert run.scalars["forest_can_balance"]
    assert not run.scalars["forest_collapsed"]
    assert run.scalars["final_energy"] > 0.1
    heavy = simulate(M, None, {"consumption": 2.0 * light}, seed=1, max_steps=4000)
    assert not heavy.scalars["forest_can_balance"] and heavy.scalars["forest_collapsed"]
