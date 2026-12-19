"""Verification of PM-538, Stefan's moving-boundary problem for the growth
of ice (Stefan, Ann. Phys. 278 (1891) 269-286)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_stefan import (
    stefan_coefficient,
    stefan_conductivity_from_coefficient,
    stefan_exact_thickness,
    stefan_growth_constant,
    stefan_residual,
    stefan_second_approximation,
    stefan_thickness,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-538")
DAY = 86400.0
ICE = {"specific_heat": 0.5, "latent": 79.0, "density": 10 / 11, "conductivity": 0.0042}


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(steps: int, variant: str | None = None, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=1, max_steps=steps, variant=variant)


def test_thickness_follows_the_square_root_of_the_cold_sum() -> None:
    """Eqs. 1-3: the thickness squared grows in step with the cold sum, so
    the thickness follows its square root."""
    r = _run(720, cold=10.0)  # thirty days of steady cold
    thickness = np.asarray(r.series["thickness"])
    cold_sum = np.asarray(r.series["cold sum"])
    late = cold_sum > 0.3 * cold_sum[-1]
    straight = stefan_coefficient(0.0042, 79.0, 10 / 11)
    slope = np.polyfit(cold_sum[late], thickness[late] ** 2, 1)[0]
    assert slope == pytest.approx(straight, rel=0.03)  # within the few percent of Eqs. 2-4
    assert stefan_thickness(float(cold_sum[-1]), 0.0042, 79.0, 10 / 11) == pytest.approx(
        math.sqrt(straight * float(cold_sum[-1])))
    assert r.scalars["cold_sum"] == pytest.approx(10.0 * 30 * DAY)
    # doubling the time multiplies the thickness by the square root of two
    longer = _run(1440, cold=10.0)
    assert longer.scalars["thickness"] / r.scalars["thickness"] == pytest.approx(math.sqrt(2),
                                                                                rel=0.02)


@pytest.mark.parametrize("cold", [5.0, 10.0, 30.0])
def test_growth_constant_solves_the_exact_equation(cold: float) -> None:
    """Eqs. 10-11: the layer settles on h = 2 u sqrt(k t), with u the root of
    the source's equation."""
    root = stefan_growth_constant(cold, 0.5, 79.0)
    assert stefan_residual(root, cold, 0.5, 79.0) == pytest.approx(0.0, abs=1e-12)
    r = _run(720, cold=cold)
    assert r.scalars["growth_constant"] == pytest.approx(root, rel=1e-3)
    # the same constant read as a thickness, allowing for the layer's head start
    diffusivity = 0.0042 / (0.5 * 10 / 11)
    offset = (5.0 / (2 * root)) ** 2 / diffusivity
    assert r.scalars["thickness"] == pytest.approx(
        stefan_exact_thickness(30 * DAY + offset, cold, **ICE), rel=2e-3)


def test_straight_profile_overstates_by_six_percent_at_thirty_degrees() -> None:
    """The source's own figures: taking the temperature to fall in a straight
    line makes the factor of t about 6 percent too large at 30 degrees, and
    the thickness itself about 3 percent too large."""
    first = math.sqrt(0.5 * 30.0 / (2 * 79.0))  # the first approximation, u squared = c a / 2 lambda
    exact = stefan_growth_constant(30.0, 0.5, 79.0)
    assert (first / exact) ** 2 == pytest.approx(1.06, abs=0.01)
    assert first / exact == pytest.approx(1.03, abs=0.005)
    # the second approximation the source gives, u squared divided by 1 + a c / 3 lambda
    assert stefan_second_approximation(30.0, 0.5, 79.0) == pytest.approx(exact, rel=1e-3)
    for cold in (5.0, 10.0):  # the error shrinks with the cold, as the source says
        milder = math.sqrt(0.5 * cold / (2 * 79.0)) / stefan_growth_constant(cold, 0.5, 79.0)
        assert 1.0 < milder < 1.03
    r = _run(720, cold=30.0)
    assert (first / r.scalars["growth_constant"]) ** 2 == pytest.approx(1.06, abs=0.01)


def test_conductivity_read_back_from_the_polar_growth() -> None:
    """The measurements give the thickness squared as 10.092 times the cold
    sum in degree-days, from which the source reads a conductivity of 362.4
    in day units, or 0.0042 in seconds."""
    per_day = stefan_conductivity_from_coefficient(10.092, 79.0, 10 / 11)
    assert per_day == pytest.approx(362.4, abs=0.1)
    assert per_day / DAY == pytest.approx(0.0042, abs=5e-5)
    assert stefan_coefficient(per_day, 79.0, 10 / 11) == pytest.approx(10.092)
    # a run with that conductivity grows at nearly the measured rate
    r = _run(720, cold=10.0, conductivity=per_day / DAY)
    assert r.scalars["thickness"] ** 2 / (10.0 * 30) == pytest.approx(10.092, rel=0.06)


def test_a_winter_that_rises_and_falls_follows_the_cold_sum() -> None:
    """Eq. 3 and the source's conclusion: with the surface cold rising to a
    maximum and falling away again, the thickness still follows the square
    root of the cold sum to within a few percent."""
    r = _run(1200, variant="winter", cold=20.0, season=100 * DAY, dt=2 * DAY / 24)
    assert r.scalars["cold_sum"] > 0
    assert r.scalars["straight_profile_ratio"] == pytest.approx(1.0, abs=0.05)
    surface = np.asarray(r.series["surface cold"])
    peak = int(np.argmax(surface))
    assert 0 < peak < len(surface) - 1  # the cold rises to a maximum and comes back down
    thickness = np.asarray(r.series["thickness"])
    assert np.all(np.diff(thickness) >= -1e-9)  # the ice keeps growing even as the cold eases
    assert thickness[-1] > thickness[peak]


def test_the_gradient_is_steeper_at_the_surface_than_at_the_face() -> None:
    """The source's explanation of why Eq. 2 overstates the growth: some of
    the cold goes into chilling the ice already there, so the temperature
    falls more steeply at the surface than at the growing face."""
    r = _run(720, cold=30.0)
    assert r.scalars["surface_gradient"] < r.scalars["face_gradient"] < 0
    held = r.scalars["cold_held_in_the_ice"]
    spent = r.scalars["cold_spent_on_freezing"]
    assert 0 < held < 0.15 * spent  # small, because c = 0.5 is small against lambda = 79
    cold = np.asarray(r.events["cold"])
    depth = np.asarray(r.events["depth"])
    straight = cold[0] * (1 - depth / depth[-1])
    assert np.all(cold <= straight + 1e-9)  # the true profile lies below the straight one
    assert float(np.abs(cold - straight).max()) < 0.1 * cold[0]
