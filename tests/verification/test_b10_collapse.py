"""PM-364, progressive structural collapse.

Checked against Z. P. Bazant and M. Verdure, 'Mechanics of progressive
collapse: learning from World Trade Center and building demolitions',
Journal of Engineering Mechanics 133 (2007) 308-319.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_collapse import (
    collapse_crush_down_constant,
    collapse_crush_up_constant,
    collapse_crushing_force,
    collapse_dimensionless,
    collapse_free_fall_time,
    collapse_mass,
    collapse_rubble_height,
    collapse_terminal_acceleration,
    collapse_triggers,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-364")
HEIGHT, STORY, COMPACTION, DENSITY, START = 416.0, 3.7, 0.18, 770000.0, 80.0
GRAVITY = 9.81


def test_the_trigger_criterion() -> None:
    """Eq. 13: the front runs down only while the weight above beats the crushing force."""
    mass = collapse_mass(START, DENSITY, 0.0, HEIGHT)
    assert abs(mass - DENSITY * START) < 1e-6
    weak = 0.5 * collapse_crushing_force(5e8, COMPACTION, STORY)
    assert collapse_triggers(mass, weak, GRAVITY)
    run = simulate(M, None, {}, seed=1, max_steps=2000)
    assert run.scalars["triggers"] and not run.scalars["arrested"]
    # the largest crushing energy that still lets the collapse start
    limit = mass * GRAVITY * (1.0 - COMPACTION) * STORY / 0.5
    assert not collapse_triggers(mass, 0.5 * collapse_crushing_force(1.2 * limit, COMPACTION,
                                                                    STORY), GRAVITY)
    stuck = simulate(M, None, {"crush_energy": 1.2 * limit}, seed=1, max_steps=2000)
    assert not stuck.scalars["triggers"] and stuck.scalars["arrested"]
    assert stuck.scalars["front_depth"] <= START + 1e-6


def test_enough_crushing_energy_arrests_the_fall() -> None:
    """Fig. 6, top left: the fall is arrested at 2.4 GN m a storey and not at 2.0."""
    arrested = simulate(M, None, {"crush_energy": 2.4e9}, seed=1, max_steps=4000)
    assert arrested.scalars["arrested"]
    assert arrested.scalars["triggers"]          # it starts, then runs out of speed
    assert arrested.scalars["final_top"] > 0.9 * HEIGHT
    through = simulate(M, None, {"crush_energy": 2.0e9}, seed=1, max_steps=4000)
    assert not through.scalars["arrested"]


def test_the_collapse_is_a_little_slower_than_free_fall() -> None:
    """The source's yardstick: free fall takes 9.21 s and every case stays under about twice it."""
    run = simulate(M, None, {}, seed=1, max_steps=2000)
    assert abs(collapse_free_fall_time(HEIGHT, GRAVITY) - 9.21) < 0.01
    assert abs(run.scalars["free_fall_time"] - 9.21) < 0.01
    assert run.scalars["duration"] > run.scalars["free_fall_time"]
    for energy in (0.0, 0.5e9, 1.0e9, 1.5e9, 2.0e9):
        other = simulate(M, None, {"crush_energy": energy}, seed=1, max_steps=4000)
        assert not other.scalars["arrested"]
        assert other.scalars["times_free_fall"] < 2.1
    # more energy a storey always means a slower collapse
    slow = simulate(M, None, {"crush_energy": 1.5e9}, seed=1, max_steps=4000)
    assert slow.scalars["duration"] > run.scalars["duration"]


def test_the_two_phases_meet_where_the_rubble_reaches() -> None:
    """Crush-down ends with the top at z_0 + lambda (H - z_0), crush-up with it at lambda H."""
    first = simulate(M, None, {}, seed=1, max_steps=2000, variant="crush-down-only")
    assert first.stop_reason == "the crushing front reached the ground"
    expected = START + COMPACTION * (HEIGHT - START)
    assert abs(first.scalars["final_top"] - expected) < 0.01
    assert abs(expected - 140.5) < 0.1
    whole = simulate(M, None, {}, seed=1, max_steps=2000)
    assert abs(whole.scalars["rubble_height"] - collapse_rubble_height(HEIGHT, COMPACTION)) < 1e-9
    assert abs(whole.scalars["final_top"] - collapse_rubble_height(HEIGHT, COMPACTION)) < 0.5
    assert whole.scalars["crush_down_time"] == first.scalars["duration"]
    # the second phase must end with the front decelerating, since the mass above it vanishes
    force = collapse_crushing_force(5e8, COMPACTION, STORY)
    small = collapse_mass(1.0, DENSITY, 0.0, HEIGHT)
    assert collapse_terminal_acceleration(force, small, COMPACTION, GRAVITY) > 0.0


def test_the_crush_up_phase_conserves_its_first_integral() -> None:
    """Eq. 39: f-dot^2 - 2 (P ln f - Q f) is constant through the crush-up phase."""
    run = simulate(M, None, {}, seed=1, max_steps=4000, variant="demolition")
    force = collapse_crushing_force(5e8, COMPACTION, STORY)
    growth, resistance = collapse_dimensionless(force, DENSITY, COMPACTION, HEIGHT, GRAVITY)
    assert abs(growth - 1.0 / (1.0 - COMPACTION)) < 1e-12
    depth = np.asarray(run.series["front depth"])
    speed = np.asarray(run.series["front speed"])
    keep = (depth < HEIGHT - STORY - 1.0) & (depth > 5.0)
    values = [collapse_crush_up_constant(float(d), -float(v), growth, resistance, HEIGHT, GRAVITY)
              for d, v in zip(depth[keep], speed[keep], strict=True)]
    assert len(values) > 20
    assert np.ptp(values) < 1e-3 * max(abs(np.mean(values)), 1.0)


def test_the_crush_down_phase_conserves_its_first_integral() -> None:
    """Eq. 35: the same for the crush-down phase, once the storey strengths are uniform."""
    run = simulate(M, None, {"heated_strength": 1.0}, seed=1, max_steps=2000,
                   variant="crush-down-only")
    force = collapse_crushing_force(5e8, COMPACTION, STORY)
    growth, resistance = collapse_dimensionless(force, DENSITY, COMPACTION, HEIGHT, GRAVITY)
    depth = np.asarray(run.series["front depth"])
    speed = np.asarray(run.series["front speed"])
    keep = (depth > START + 20.0) & (depth < HEIGHT - 1.0)
    values = [collapse_crush_down_constant(float(d), float(v), growth, resistance, HEIGHT, GRAVITY)
              for d, v in zip(depth[keep], speed[keep], strict=True)]
    assert len(values) > 20
    assert np.ptp(values) < 1e-3 * max(abs(np.mean(values)), 1.0)


def test_crushing_energy_matters_more_than_compaction() -> None:
    """The source's second observation on Figs. 6 and 7, over the ranges those panels sweep."""
    def duration(**params: float) -> float:
        return float(simulate(M, None, params, seed=1, max_steps=4000).scalars["duration"])

    # Fig. 6 top left sweeps the crushing energy from 0 to 2 GN m a storey without arrest
    energies = [duration(crush_energy=value) for value in (0.0, 1.0e9, 2.0e9)]
    # Fig. 6 top right sweeps the compaction ratio from 0 to 0.4
    packings = [duration(compaction=value) for value in (0.0, 0.2, 0.4)]
    densities = [duration(density=value) for value in (5e5, 7.7e5, 1.1e6)]
    assert np.ptp(energies) > 3.0 * np.ptp(packings)
    assert np.ptp(energies) > 3.0 * np.ptp(densities)
