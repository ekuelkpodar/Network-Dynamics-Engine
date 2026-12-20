"""PM-525, Daisyworld.

Checked against A. J. Watson and J. E. Lovelock, 'Biological
homeostasis of the global environment: the parable of Daisyworld',
Tellus 35B (1983) 284-289.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_daisyworld import (
    daisy_growth,
    daisy_growth_limits,
    daisy_insulation_constant,
    daisy_local_temperature,
    daisy_local_temperature_quartic,
    daisy_planet_temperature,
    daisy_steady_bare_ground,
    daisy_steady_temperatures,
    daisy_temperature_slope,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-525")
BLACK, WHITE, GROUND, LIFT = 0.25, 0.75, 0.5, 20.0


def _frames(run: object) -> tuple[np.ndarray, ...]:
    series = run.series            # type: ignore[attr-defined]
    return (np.asarray(run.t),     # type: ignore[attr-defined]
            np.asarray(series["black area"]), np.asarray(series["white area"]),
            np.asarray(series["effective temperature"]),
            np.asarray(series["lifeless temperature"]))


def test_the_growth_curve_of_equation_three() -> None:
    """Eq. 3 peaks at one at 22.5 C and vanishes at 5 C and 40 C."""
    assert abs(float(daisy_growth(22.5)) - 1.0) < 1e-12
    low, high = daisy_growth_limits()
    assert abs(low - 5.0) < 0.01 and abs(high - 40.0) < 0.01
    assert float(daisy_growth(4.0)) == 0.0 and float(daisy_growth(41.0)) == 0.0
    # and the planet without life obeys Eq. 4
    lifeless = daisy_planet_temperature(1.0, GROUND)
    assert abs(5.67e-8 * (lifeless + 273.0) ** 4 - 917.0 * 0.5) < 1e-6


def test_the_steady_state_temperatures_do_not_depend_on_the_sun() -> None:
    """Eq. 14: where both kinds coexist their temperatures are set by the albedos alone."""
    cold, warm = daisy_steady_temperatures(BLACK, WHITE, LIFT)
    assert abs(warm - 27.5) < 1e-12 and abs(cold - 17.5) < 1e-12
    assert abs(float(daisy_growth(warm)) - float(daisy_growth(cold))) < 1e-12   # Eq. 11
    bare = daisy_steady_bare_ground(BLACK, WHITE, 0.3, LIFT)
    assert abs(bare - 0.3267) < 0.001
    run = simulate(M, None, {}, seed=1, max_steps=130)
    _l, black, white, _, _ = _frames(run)
    both = (black > 0.05) & (white > 0.05)
    assert both.sum() > 30
    warm_patch = np.asarray(run.series["black temperature"])[both]
    cold_patch = np.asarray(run.series["white temperature"])[both]
    assert abs(float(warm_patch.mean()) - warm) < 0.2
    assert abs(float(cold_patch.mean()) - cold) < 0.2
    # the bare ground left over is the same at every luminosity in that range
    assert abs(float(run.scalars["mean_bare_ground_with_life"]) - bare) < 0.01


def test_the_two_species_planet_holds_its_temperature() -> None:
    """Fig. 1(d): life from about L = 0.7 to 1.6, and far less temperature swing."""
    run = simulate(M, None, {}, seed=1, max_steps=130)
    luminosity, black, white, planet, lifeless = _frames(run)
    alive = (black + white) > 0.05
    assert abs(float(luminosity[alive].min()) - 0.72) < 0.05
    assert abs(float(luminosity[alive].max()) - 1.56) < 0.06
    assert float(np.ptp(planet[alive])) < 0.25 * float(np.ptp(lifeless[alive]))
    assert float(np.ptp(planet[alive])) < 12.0
    # the dark daisies give way to the pale ones as the sun brightens
    assert black[alive][0] > white[alive][0] and black[alive][-1] < white[alive][-1]
    assert float(np.corrcoef(luminosity[alive], black[alive])[0, 1]) < -0.8
    assert float(np.corrcoef(luminosity[alive], white[alive])[0, 1]) > 0.8


def test_the_planet_cools_as_the_sun_brightens() -> None:
    """The source's surprise: dT_e/dL is negative while both kinds coexist."""
    run = simulate(M, None, {}, seed=1, max_steps=130)
    luminosity, black, white, planet, _ = _frames(run)
    both = (black > 0.05) & (white > 0.05)
    slope = float(np.polyfit(luminosity[both], planet[both], 1)[0])
    assert slope < 0.0
    middle = int(np.flatnonzero(both)[len(np.flatnonzero(both)) // 2])
    predicted = daisy_temperature_slope(float(planet[middle]), float(luminosity[middle]))
    assert predicted < 0.0
    assert abs(slope - predicted) < 0.25 * abs(predicted)
    # and the condition the source attaches to it holds here
    assert daisy_insulation_constant(LIFT) * 5.67e-8 < 917.0 * float(luminosity[middle])


def test_one_species_still_regulates() -> None:
    """Fig. 1(b): dark daisies alone already flatten the temperature over their range."""
    run = simulate(M, None, {}, seed=1, max_steps=130, variant="black-only")
    _l, black, white, planet, lifeless = _frames(run)
    assert float(white.max()) == 0.0
    alive = black > 0.05
    assert alive.sum() > 20
    assert float(np.ptp(planet[alive])) < 0.4 * float(np.ptp(lifeless[alive]))
    # the dark daisies warm the planet above what it would be without them
    assert float((planet[alive] - lifeless[alive]).mean()) > 3.0
    pale = simulate(M, None, {}, seed=1, max_steps=130, variant="white-only")
    _, _, areas, warm, bare = _frames(pale)
    present = areas > 0.05
    assert float((warm[present] - bare[present]).mean()) < -3.0   # pale daisies cool it


def test_neutral_daisies_change_nothing() -> None:
    """Fig. 1(a): daisies with the albedo of the ground leave the temperature untouched."""
    run = simulate(M, None, {"albedo_black": GROUND}, seed=1, max_steps=130, variant="black-only")
    _, black, _, planet, lifeless = _frames(run)
    assert float(black.max()) > 0.5
    assert float(np.abs(planet - lifeless).max()) < 1e-9


def test_the_white_only_planet_shows_hysteresis() -> None:
    """Fig. 1(c): the sweep down does not retrace the sweep up."""
    warming = simulate(M, None, {}, seed=1, max_steps=130, variant="white-only")
    cooling = simulate(M, None, {"luminosity_start": 1.9}, seed=1, max_steps=130,
                       variant="white-only-cooling")
    up_l, _, up_w, _, _ = _frames(warming)
    down_l, _, down_w, _, _ = _frames(cooling)
    up_last = float(up_l[up_w > 0.05].max())
    down_last = float(down_l[down_w > 0.05].max())
    # going up, the pale daisies hang on to a far brighter sun than the one at which they
    # come back when the sun is dimmed again
    assert up_last > down_last + 0.2
    assert abs(up_last - 1.56) < 0.06 and abs(down_last - 1.22) < 0.06
    # where both sweeps carry daisies they agree, so the loop is closed
    shared = (up_w > 0.05) & (down_w[::-1] > 0.05)
    assert shared.sum() > 20
    assert float(np.abs(up_w[shared] - down_w[::-1][shared]).max()) < 1e-4


def test_the_quartic_and_linear_local_temperatures_agree() -> None:
    """Eq. 7 is the source's linear approximation to Eq. 6, good to within about 2 C."""
    planet = 22.5
    exact = daisy_local_temperature_quartic(0.5, np.array([BLACK, WHITE]), planet, LIFT)
    linear = daisy_local_temperature(0.5, np.array([BLACK, WHITE]), planet, LIFT)
    assert float(np.abs(exact - linear).max()) < 2.0
    run = simulate(M, None, {}, seed=1, max_steps=130, variant="quartic")
    plain = simulate(M, None, {}, seed=1, max_steps=130)
    _, black, white, hot, _ = _frames(run)
    _, pale, dark, warm, _ = _frames(plain)
    alive = ((black + white) > 0.05) & ((pale + dark) > 0.05)
    assert alive.sum() > 70
    assert float(np.abs(hot[alive] - warm[alive]).max()) < 2.0
