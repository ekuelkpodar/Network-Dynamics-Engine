"""Verification of PM-545, the kinetic-proofreading scheme of
J. J. Hopfield, Proc. Nat. Acad. Sci. USA 71 (1974) 4135-4139.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_proofread import (
    driving_needed,
    equilibrium_ratio,
    intermediate_steady_state,
    michaelis_error,
    stacked_limit,
    two_stage_error,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-545")
DEFAULTS: dict[str, float] = {param.name: param.default for param in MODEL.params}


def _run(steps: int = 20000, variant: str | None = None, **changes: float) -> Any:
    return simulate(MODEL, None, {**DEFAULTS, **changes}, seed=1, max_steps=steps,
                    variant=variant)


def _equation_5(**changes: float) -> float:
    p = {**DEFAULTS, **changes}
    return two_stage_error(p["product_rate"], p["off_rate"], p["off_rate"] / p["f0"],
                           p["back"], p["forward"], p["star_off"], p["star_off"] / p["f0"],
                           p["star_on"], p["star_on"], p["on_rate"], p["on_rate"])


def test_one_intermediate_follows_equation_3() -> None:
    """Eq. 3: without the driven step the error fraction is
    (W + k_C) / (W + k_D), which falls to f0 only as W vanishes."""
    f0 = 0.01
    for product_rate in (1e-4, 1e-2, 1.0, 100.0):
        error = michaelis_error(product_rate, 1.0, 1.0 / f0)
        assert error >= f0
        assert error <= 1.0
    assert michaelis_error(1e-6, 1.0, 1.0 / f0) == pytest.approx(f0, rel=1e-5)
    assert michaelis_error(1e6, 1.0, 1.0 / f0) == pytest.approx(1.0, rel=1e-3)
    # and Eq. 5 reduces to it when the driven step is shut off
    assert _equation_5(forward=0.0, back=0.0, star_on=1.0) == pytest.approx(
        michaelis_error(DEFAULTS["product_rate"], DEFAULTS["star_off"],
                        DEFAULTS["star_off"] / DEFAULTS["f0"]), rel=1e-9)


def test_the_kinetics_settle_where_equation_5_says() -> None:
    """The steady state of the scheme of Eq. 8 has the error fraction of
    Eq. 5, at a range of driving rates."""
    for forward in (1e-4, 1e-3, 1e-2):
        for product_rate in (1e-4, 1e-3, 1e-2):
            result = _run(forward=forward, product_rate=product_rate)
            assert result.scalars["settled"] < 1e-9
            assert result.scalars["error_fraction"] == pytest.approx(
                _equation_5(forward=forward, product_rate=product_rate), rel=1e-6)
    # the closed form for the amounts agrees with the run as well
    first, second = intermediate_steady_state(
        DEFAULTS["product_rate"], DEFAULTS["off_rate"], DEFAULTS["back"], DEFAULTS["forward"],
        DEFAULTS["star_off"], DEFAULTS["star_on"], DEFAULTS["on_rate"])
    run = _run()
    assert run.node["correct_intermediates"][0] == pytest.approx(first, rel=1e-6)
    assert run.node["correct_intermediates"][1] == pytest.approx(second, rel=1e-6)


def test_driving_the_step_squares_the_discrimination() -> None:
    """With m and W below the rejection rate and m' below k_C, the
    driven scheme reaches the f0^2 of a doubled reading."""
    f0 = DEFAULTS["f0"]
    result = _run()
    assert result.scalars["error_fraction"] == pytest.approx(f0 ** 2, rel=0.01)
    # driving less hard still helps, but less
    middling = _run(forward=0.5, back=0.5)
    assert f0 ** 2 < middling.scalars["error_fraction"] < f0
    # the condition of Eq. 10, with l' small enough to read the ratio off
    equilibrium = equilibrium_ratio(DEFAULTS["off_rate"], DEFAULTS["star_off"], 1e-6,
                                   DEFAULTS["on_rate"])
    assert driving_needed(f0, equilibrium) == pytest.approx(equilibrium / f0)
    assert DEFAULTS["forward"] / DEFAULTS["back"] > driving_needed(f0, equilibrium)


def test_the_equilibrium_constraint_forbids_proofreading() -> None:
    """Eq. 6: when the two intermediates are tied by equilibrium, Eq. 5
    never gives an error fraction below f0, however the rates are set."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        f0 = float(10 ** rng.uniform(-3, -1))
        off = float(10 ** rng.uniform(-1, 1))
        star_off = float(10 ** rng.uniform(-1, 1))
        on = float(10 ** rng.uniform(-1, 1))
        star_on = float(10 ** rng.uniform(-2, 1))
        product_rate = float(10 ** rng.uniform(-3, 1))
        back = float(10 ** rng.uniform(-2, 1))
        forward = back * equilibrium_ratio(off, star_off, star_on, on)
        # the same ratio follows from the wrong substrate's rates
        assert equilibrium_ratio(off / f0, star_off / f0, star_on, on) == pytest.approx(
            equilibrium_ratio(off, star_off, star_on, on), rel=1e-12)
        error = two_stage_error(product_rate, off, off / f0, back, forward, star_off,
                               star_off / f0, star_on, star_on, on, on)
        worst = max(worst, f0 / error)
    assert worst <= 1.0
    # and the engine's undriven variant stays above f0 too
    run = _run(star_on=0.1, back=1.0, variant="undriven")
    assert run.scalars["error_fraction"] >= DEFAULTS["f0"]


def test_stacked_stages_raise_the_power_of_f0() -> None:
    """Several driven stages in series reach a discrimination of
    f0^(n+1)."""
    f0 = DEFAULTS["f0"]
    for stages in (1, 2, 3):
        result = _run(40000, stages=float(stages))
        assert result.scalars["settled"] < 1e-9
        assert result.scalars["error_fraction"] == pytest.approx(stacked_limit(f0, stages),
                                                                 rel=0.02)


def test_wrong_substrate_costs_more_driven_steps() -> None:
    """The source proposes measuring the hydrolysis per incorporation:
    if the rejection path is used, the wrong substrate costs far more
    driven steps per product than the correct one, and removing that
    path makes the two equal and the proofreading vanish."""
    result = _run()
    assert (result.scalars["driven_steps_per_wrong_product"]
            > 50 * result.scalars["driven_steps_per_correct_product"])
    plain = _run(variant="no-rejection")
    assert plain.scalars["driven_steps_per_wrong_product"] == pytest.approx(
        plain.scalars["driven_steps_per_correct_product"], rel=0.01)
    assert plain.scalars["error_fraction"] > DEFAULTS["f0"]
