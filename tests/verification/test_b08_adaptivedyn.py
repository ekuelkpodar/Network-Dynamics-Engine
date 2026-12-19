"""Verification of PM-332, adaptive dynamics and the branching of the
evolutionary tree (Geritz, Kisdi, Meszena and Metz, IIASA WP-96-114 /
Evol. Ecol. 12 (1998) 35-57)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_adaptivedyn import (
    levene_ess_condition,
    levene_fitness,
    levene_gradient,
    levene_patches,
    levene_second_derivatives,
    levene_singular_strategy,
    levene_three_patch_ess_bound,
    singular_classification,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-332")


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(steps: int, seed: int = 1, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=seed, max_steps=steps)


def test_singular_strategy_and_its_derivatives() -> None:
    """Eqs. B3-B8: the singular strategy is the weighted mean of the patch
    optima, it can always invade, dimorphisms are always possible near it,
    and it is always convergence stable."""
    for difference in (0.5, 1.2247, 1.5, 2.5):
        optima = levene_patches(3, difference)
        star = levene_singular_strategy(optima)
        assert star == pytest.approx(0.0, abs=1e-12)  # Eq. B3 with evenly spaced patches
        across, along = levene_second_derivatives(optima, 1.0)
        assert across > 0  # Eq. B4 is always positive, so Eq. 9 holds
        assert across + along > 0  # Eq. B6, so Eq. 11 holds
        assert across - along == pytest.approx(2.0)  # Eq. B8 with sigma = 1
        kind = singular_classification(across, along)
        assert kind["convergence_stable"] and kind["can_invade"] and kind["mutual_invasibility"]
        assert kind["branching_point"] is not kind["ess"]


def test_fitness_matches_the_second_derivatives() -> None:
    """Eqs. 21 and B1-B5: the invasion fitness of the simulated model has the
    gradient and the curvatures that Appendix B derives."""
    optima = levene_patches(3, 1.5)
    assert levene_gradient([0.0], 0, optima, 1.0) == pytest.approx(0.0, abs=1e-8)
    assert levene_gradient([0.4], 0, optima, 1.0) < 0  # the gradient points back to the singular one
    assert levene_gradient([-0.4], 0, optima, 1.0) > 0
    step = 1e-4
    along = (levene_fitness(step, [0.0], optima, 1.0) - 2 * levene_fitness(0.0, [0.0], optima, 1.0)
             + levene_fitness(-step, [0.0], optima, 1.0)) / step**2
    across = (levene_fitness(0.0, [step], optima, 1.0) - 2 * levene_fitness(0.0, [0.0], optima, 1.0)
              + levene_fitness(0.0, [-step], optima, 1.0)) / step**2
    predicted = levene_second_derivatives(optima, 1.0)
    assert (across, along) == pytest.approx(predicted, abs=1e-3)
    assert levene_fitness(0.0, [0.0], optima, 1.0) == pytest.approx(0.0, abs=1e-12)  # Eq. 1


@pytest.mark.parametrize("difference", [0.5, 1.0, 1.21, 1.24, 1.5, 2.5])
def test_ess_boundary_at_d_over_sigma_of_root_one_and_a_half(difference: float) -> None:
    """Appendix B: with three equal patches the singular strategy is an ESS
    while d / sigma < sqrt(1.5), and a branching point above it."""
    bound = levene_three_patch_ess_bound()
    assert bound == pytest.approx(math.sqrt(1.5)) and round(bound, 2) == 1.22
    optima = levene_patches(3, difference)
    condition = levene_ess_condition(optima, 1.0)
    assert condition == pytest.approx(2 * difference**2 / 3)  # Eq. B7 for three equal patches
    _, along = levene_second_derivatives(optima, 1.0)
    assert (along < 0) is (difference < bound)  # Eq. 5
    assert (condition < 1) is (difference < bound)
    assert simulate(M, None, _params(difference=difference), seed=1,
                    max_steps=1).scalars["singular_is_ess"] is (difference < bound)


def test_close_patches_give_one_generalist() -> None:
    """Fig. 5a: below the boundary the singular strategy is a continuously
    stable strategy, so the population settles on it as one generalist."""
    r = _run(60000, difference=1.0)
    assert r.scalars["branches"] == 1
    assert r.scalars["lowest_branch"] == pytest.approx(0.0, abs=0.02)
    assert math.isnan(r.scalars["branching_generation"])
    arrival = np.asarray(r.series["mean strategy"])
    assert abs(arrival[len(arrival) // 4]) < abs(arrival[0])  # it comes in from the starting strategy


def test_branching_gives_the_dimorphic_coalition() -> None:
    """Figs. 5b and 6: at d / sigma = 1.5 the population reaches the
    branching point, splits, and the two branches settle on the singular
    coalition, where both fitness gradients vanish."""
    r = _run(100000, difference=1.5)
    assert r.scalars["branches"] == 2
    low, high = r.scalars["lowest_branch"], r.scalars["highest_branch"]
    assert low < 0 < high
    assert low == pytest.approx(-high, abs=0.05)  # the coalition is symmetric about the singular one
    assert r.scalars["branching_generation"] > 0
    optima = levene_patches(3, 1.5)
    pair = [low, high]
    for i in (0, 1):  # Eq. 23: the coalition sits where both isoclines cross
        assert levene_gradient(pair, i, optima, 1.0) == pytest.approx(0.0, abs=0.02)
    # the middle patch is shared, the outer ones taken one each: both branches are near +-0.86
    assert abs(high) == pytest.approx(0.86, abs=0.05)


def test_far_apart_patches_give_a_specialist_in_each() -> None:
    """Fig. 7b-c: past d / sigma = 2.10 the dimorphic coalition is no longer
    an ESS, so branching goes on until each patch has its own specialist."""
    r = _run(200000, difference=2.5)
    assert r.scalars["branches"] == 3
    found = np.sort(np.asarray(r.events["branch_strategy"]))
    for strategy, optimum in zip(found, levene_patches(3, 2.5), strict=True):
        assert strategy == pytest.approx(optimum, abs=0.2)  # each branch sits near a patch optimum
    assert r.scalars["branch_spread"] > 2 * 2.5 - 0.5
