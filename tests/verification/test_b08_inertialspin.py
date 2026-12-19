"""Verification of PM-544, the inertial spin model of collective motion
(Cavagna et al., J. Stat. Phys. 158 (2015) 601-627)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_inertialspin import (
    inertial_spin_dispersion,
    inertial_spin_modes,
    inertial_spin_overdamped_mode,
    inertial_spin_scales,
    inertial_spin_speed,
    inertial_spin_underdamped_eta,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-544")
# Fig. 3: one inertia and alignment, three frictions, giving eta^2 / chi of 2880, 180 and 0.072
FIG3 = {"inertia": 1.25, "alignment": 0.8}


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(steps: int, variant: str | None = None, seed: int = 2, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=seed, max_steps=steps, variant=variant)


def test_speed_and_perpendicular_spin_are_conserved() -> None:
    """Section III A: whatever the forces, the equations keep the speed at v0
    and the spin perpendicular to the velocity."""
    r = _run(400, count=200)
    assert r.scalars["largest_speed_error"] < 1e-9
    assert r.scalars["largest_spin_alignment"] < 1e-9
    assert r.scalars["polarisation_before_the_turn"] > 0.95  # Section V asks for Phi > 0.95


def test_friction_damps_the_spin() -> None:
    """Eqs. 35-36: with the forces switched off the spin decays as
    exp(-eta t / chi), so the particles stop turning."""
    r = _run(400, count=50, alignment=1e-7, friction=0.3, inertia=1.25, dt=0.125, ramp=6.0,
             temperature=0.0, spin0=0.05, turn=0.0)
    spin = np.asarray(r.series["mean spin size"])
    t = np.asarray(r.t)
    assert spin[0] == pytest.approx(0.05)
    fit = np.polyfit(t, np.log(spin), 1)[0]
    assert fit == pytest.approx(-0.3 / 1.25, rel=0.02)
    assert r.scalars["spin_decay_time"] == pytest.approx(2 * 1.25 / 0.3)
    # Eq. 35: while it has spin the particle turns, at the rate s / chi
    cosines = np.asarray(r.series["mean cosine with the start"])
    turned = math.acos(min(1.0, max(-1.0, float(cosines[-1]))))
    expected = 0.05 / 0.3 * (1 - math.exp(-0.3 / 1.25 * float(t[-1])))  # integral of s(t) / chi
    assert turned == pytest.approx(expected, rel=0.05)


def test_dispersion_law_and_its_limits() -> None:
    """Eqs. 49-53: the modes solve the dispersion law, reduce to omega = c_s k
    without friction and to the diffusive Vicsek mode when the friction is
    large, and travel only above the wave number k_0."""
    args = dict(alignment=0.8, inertia=1.25, neighbours=6.0, spacing=1.0)
    speed = inertial_spin_speed(**args)
    assert speed == pytest.approx(math.sqrt(0.8 * 6 / 1.25))
    for friction in (0.0, 0.3, 15.0):
        for k in (0.1, 1.0, 5.0):
            for mode in inertial_spin_modes(k, friction=friction, **args):
                assert abs(inertial_spin_dispersion(mode, k, friction=friction, **args)) < 1e-9
    # no friction: the undamped linear law of Eq. 30
    assert inertial_spin_modes(2.0, friction=0.0, **args)[0] == pytest.approx(speed * 2.0)
    omega0, k0, tau = inertial_spin_scales(friction=0.3, wavenumber=2.0, **args)
    assert (omega0, k0, tau) == pytest.approx(
        (speed * 2.0, 0.3 / (2 * math.sqrt(0.8 * 6 * 1.25)), 2 * 1.25 / 0.3))
    above, below = inertial_spin_modes(2 * k0, friction=0.3, **args)
    assert abs(above.real) > 0 and abs(below.real) > 0  # k > k0: travelling, attenuated
    for mode in inertial_spin_modes(0.5 * k0, friction=0.3, **args):
        assert mode.real == pytest.approx(0.0, abs=1e-12)  # k < k0: evanescent, no travel
    # strong friction: the mode approaches the diffusive Vicsek law of Section IV C
    strong = inertial_spin_modes(0.2, friction=200.0, **args)
    diffusive = inertial_spin_overdamped_mode(0.2, alignment=0.8, friction=200.0, neighbours=6.0,
                                              spacing=1.0)
    assert min(abs(m - diffusive) for m in strong) < 0.02 * abs(diffusive)
    assert inertial_spin_underdamped_eta(size=8.0, **args) == pytest.approx(
        math.sqrt(0.8 * 6 * 1.25) / 8.0)


def test_only_the_underdamped_flock_turns_together() -> None:
    """Fig. 3: with eta = 60 and eta = 15 the turn of the initiator does not
    carry, while with eta = 0.3 every particle follows it."""
    strong = _run(2000, count=200, friction=60.0, dt=0.004, ramp=1.0, **FIG3)
    middling = _run(1200, count=200, friction=15.0, dt=0.016, ramp=2.0, **FIG3)
    weak = _run(500, count=200, friction=0.3, dt=0.125, ramp=6.0, **FIG3)
    assert strong.scalars["damping_ratio"] == pytest.approx(2880.0)
    assert middling.scalars["damping_ratio"] == pytest.approx(180.0)
    assert weak.scalars["damping_ratio"] == pytest.approx(0.072)
    for run in (strong, middling):
        assert run.scalars["damping_ratio"] > run.scalars["overdamped_threshold"]
        assert run.scalars["turning_share"] < 0.1  # Fig. 3a-b: the flock keeps its direction
    assert weak.scalars["damping_ratio"] < weak.scalars["overdamped_threshold"]
    assert weak.scalars["turning_share"] == 1.0  # Fig. 3c: all of them turn
    assert weak.scalars["spread_ratio"] < 1.5  # and the flock keeps its shape


def test_front_speed_follows_the_square_root_of_alignment_over_inertia() -> None:
    """Fig. 4 and Eq. 50: the turning front travels at a steady speed, which
    grows as the square root of the alignment over the inertia."""
    ratios = []
    for inertia, alignment in ((0.83, 1.2), (1.25, 0.8), (2.50, 0.4)):
        r = _run(600, count=200, friction=0.3, inertia=inertia, alignment=alignment,
                 dt=0.1 * math.sqrt(inertia / alignment), ramp=6.0)
        assert r.scalars["front_is_linear"] > 0.9  # Fig. 4a: a straight propagation curve
        assert r.scalars["predicted_front_speed"] == pytest.approx(
            inertial_spin_speed(alignment, inertia, 6.0, r.scalars["spacing"]))
        ratios.append(r.scalars["front_speed"] / r.scalars["predicted_front_speed"])
    assert max(ratios) - min(ratios) < 0.1 * np.mean(ratios)
    assert ratios[0] > 0  # the front travels forward in all three


def test_vicsek_limit_does_not_propagate_the_turn() -> None:
    """Section IV C: in the overdamped Vicsek limit the turn of one particle
    is damped where it happens and no front sets out."""
    r = _run(600, variant="vicsek", count=200, friction=10.0, dt=0.05, ramp=6.0, **FIG3)
    assert r.scalars["turning_share"] < 0.05
    assert r.scalars["polarisation"] > 0.9
    assert math.isnan(r.scalars["front_speed"])
