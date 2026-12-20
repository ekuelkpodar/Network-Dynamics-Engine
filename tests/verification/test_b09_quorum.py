"""Verification of PM-330, quorum sensing in Pseudomonas aeruginosa
(J. D. Dockery and J. P. Keener, Bulletin of Mathematical Biology 63
(2001) 95-116)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_quorum import (
    qs_decay,
    qs_is_bistable,
    qs_production,
    qs_steady_states,
    qs_switch_densities,
    qs_two_variable_steady_states,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-330")
P: dict[str, Any] = {q.name: q.default for q in M.params}
# Fig. 3: V_A = 1, K_A = 1, A_0 = 0.05, delta = 0.5, k_E = 0.1, k_A = 0.02
FIG3: dict[str, Any] = {**P, "v_a": 1.0, "k_half": 1.0, "a0": 0.05, "delta": 0.5, "k_e": 0.1,
                        "k_a": 0.02}
# Fig. 2 adds the second variable: V_R = V_A = 2, K_R = K_A = 1, R_0 = A_0 = 0.05,
# delta = 0.2, k_E = 0.1, k_R = 0.7, k_A = 0.02
FIG2 = {"v_r": 2.0, "v_a": 2.0, "k_r": 1.0, "k_a": 1.0, "r0": 0.05, "a0": 0.05, "k_rate": 0.7}


def test_density_switches_production_on() -> None:
    """Fig. 3: the curve of dA/dt is n-shaped only between two densities.

    Below them the colony has one low state, above them one high state,
    and a well-mixed run settles on whichever exists.
    """
    low, high = qs_switch_densities(1.0, 1.0, 0.05, 0.5, 0.1, 0.02)
    assert 0.0 < low < high < 1.0
    assert qs_is_bistable(1.0, 1.0, 0.05, qs_decay((low + high) / 2, 0.5, 0.1, 0.02))
    assert not qs_is_bistable(1.0, 1.0, 0.05, qs_decay(low / 2, 0.5, 0.1, 0.02))
    # the decay falls as the cells pack in, which is what moves the colony across the switch
    assert qs_decay(0.05, 0.5, 0.1, 0.02) > qs_decay(0.5, 0.5, 0.1, 0.02) > 0.02
    for rho, expect_on in ((low / 2, False), (min(0.99, high * 2), True)):
        states = qs_steady_states(1.0, 1.0, 0.05, qs_decay(rho, 0.5, 0.1, 0.02))
        assert len(states) == 1
        run = simulate(M, None, {**FIG3, "rho": rho, "start": 0.05}, seed=1, max_steps=4000,
                       variant="well-mixed")
        settled = run.scalars["autoinducer_at_the_substratum"]
        assert settled == pytest.approx(states[0], rel=0.02)
        assert (settled > 1.0) is expect_on
        # the production at the resting state matches the decay there, by definition
        assert qs_production(settled, 1.0, 1.0, 0.05) == pytest.approx(
            qs_decay(rho, 0.5, 0.1, 0.02) * settled, rel=0.02)
        # the signal outside is always weaker than the signal inside (Section 2)
        assert run.scalars["external_stays_below_internal"]


def test_two_variable_model_has_three_states() -> None:
    """Fig. 2: the R and A nullclines cross three times at middling densities."""
    few = qs_two_variable_steady_states(decay=qs_decay(0.02, 0.2, 0.1, 0.02), **FIG2)
    middle = qs_two_variable_steady_states(decay=qs_decay(0.1, 0.2, 0.1, 0.02), **FIG2)
    many = qs_two_variable_steady_states(decay=qs_decay(0.3, 0.2, 0.1, 0.02), **FIG2)
    assert len(few) == 1 and len(middle) == 3 and len(many) == 1
    assert few[0][0] < 1.0 and few[0][1] < 1.0          # both small at low density
    assert many[0][0] > 1.0 and many[0][1] > 1.0        # both large at high density
    low, mid, high = middle
    assert low[1] < mid[1] < high[1]                    # and the unstable state lies between


def test_hysteresis_in_density() -> None:
    """Between the two switch densities the colony keeps the state it is in.

    This is the hysteresis of Section 5: a colony that has switched on
    does not switch off again as soon as it thins out.
    """
    low, high = qs_switch_densities(1.0, 1.0, 0.05, 0.5, 0.1, 0.02)
    rho = (low + high) / 2
    states = qs_steady_states(1.0, 1.0, 0.05, qs_decay(rho, 0.5, 0.1, 0.02))
    assert len(states) == 3
    from_below = simulate(M, None, {**FIG3, "rho": rho, "start": 0.01}, seed=1, max_steps=6000,
                          variant="well-mixed")
    from_above = simulate(M, None, {**FIG3, "rho": rho, "start": states[-1] * 1.5}, seed=1,
                          max_steps=6000, variant="well-mixed")
    assert from_below.scalars["autoinducer_at_the_substratum"] == pytest.approx(states[0], rel=0.05)
    assert from_above.scalars["autoinducer_at_the_substratum"] == pytest.approx(states[-1], rel=0.05)
    assert from_below.scalars["bistable"] and from_above.scalars["bistable"]


def test_thicker_layers_switch_on() -> None:
    """Section 5: at rho = 0.3 the low state of the biofilm is gone by L = 2.2.

    A thin layer loses its signal through the top and stays at a low
    resting concentration; a thick one cannot, and switches on.
    """
    settled = {}
    for thickness in (0.3, 1.0, 2.0, 2.2, 3.0):
        run = simulate(M, None, {**P, "thickness": thickness}, seed=1, max_steps=800)
        settled[thickness] = run.scalars["autoinducer_at_the_substratum"]
        assert run.scalars["external_stays_below_internal"]
    assert settled[0.3] < settled[1.0] < settled[2.0] < 1.0   # the low branch, rising slowly
    assert settled[2.2] > 1.5 and settled[3.0] > 1.5          # the low branch is gone
    assert settled[2.2] > 5 * settled[2.0]                    # and the jump between them is large


def test_growing_colony_switches_after_a_lag() -> None:
    """Fig. 12: a layer growing towards L = 3 switches on partway there."""
    run = simulate(M, None, {**P, "thickness": 0.01, "reset_time": 0.0}, seed=1, max_steps=500,
                   variant="growing-colony")
    thickness = np.asarray(run.series["thickness L"])
    outside = np.asarray(run.series["external autoinducer at the substratum"])
    assert thickness[-1] == pytest.approx(3.0, abs=0.05)      # Eq. 45 reaches its final thickness
    early = outside[:len(outside) // 4]
    assert early.max() < 0.2 * outside[-1]                    # the lag before the switch
    assert run.scalars["switched_on"]
    assert outside[-1] == pytest.approx(outside[len(outside) // 2], rel=0.1)  # and it settles


def test_detachment_does_not_switch_it_off() -> None:
    """Fig. 13: shedding the layer back to L = 2 leaves production high."""
    steady = simulate(M, None, {**P, "thickness": 0.01}, seed=1, max_steps=800,
                      variant="growing-colony")
    shed = simulate(M, None, {**P, "thickness": 0.01, "reset_time": 180.0,
                              "reset_thickness": 2.0}, seed=1, max_steps=800,
                    variant="growing-colony")
    outside = np.asarray(shed.series["external autoinducer at the substratum"])
    thickness = np.asarray(shed.series["thickness L"])
    cut = int(180.0 / P["block"])
    assert thickness[cut + 1] < 2.05                          # the layer really was shed
    assert outside[cut + 1:].min() > 0.7 * outside[cut]       # production dips but holds
    assert shed.scalars["switched_on"]
    assert shed.scalars["autoinducer_at_the_substratum"] == pytest.approx(
        steady.scalars["autoinducer_at_the_substratum"], rel=0.05)
    # a layer held at L = 2 from the start, by contrast, never switches on
    held = simulate(M, None, {**P, "thickness": 2.0}, seed=1, max_steps=800)
    assert not held.scalars["switched_on"]
