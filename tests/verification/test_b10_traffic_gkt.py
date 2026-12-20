"""PM-471, the gas-kinetic-based non-local traffic model.

Checked against M. Treiber, A. Hennecke and D. Helbing, 'Derivation,
properties, and simulation of a gas-kinetic-based, non-local traffic
model', Physical Review E 59 (1999) 239-253: the fitted parameters of
Table I and Eq. 37, the equilibrium relations of Eqs. 22-26, the
stability diagram of Figs. 5-6 and the characteristic outflow and
dissolution velocity quoted in its introduction.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from unde import simulate
from unde.analytic_traffic_gkt import (
    gkt_boltzmann,
    gkt_capacity,
    gkt_correlation,
    gkt_equilibrium_flow,
    gkt_equilibrium_velocity,
    gkt_group_velocity,
    gkt_interaction_point,
    gkt_scaled_desired,
    gkt_variance_prefactor,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-471")

# Table I and Eq. 37, fitted to the Dutch motorway A9
V0, RMAX, TAU, T, GAMMA = 110.0, 160.0, 35.0, 1.8, 1.2
FIT = (0.008, 0.02, 0.27 * RMAX, 0.05 * RMAX)


def test_the_equilibrium_relations_follow_the_fitted_parameters() -> None:
    """Eqs. 22-26: the variance prefactor, the equilibrium velocity and the capacity."""
    # 'A_0 and A_0 + 2 Delta_A are about the variance prefactors for free and congested
    # traffic': 0.008 and 0.048 at the fitted values
    assert abs(gkt_variance_prefactor(1.0, *FIT) - 0.008) < 1e-5
    assert abs(gkt_variance_prefactor(RMAX, *FIT) - 0.048) < 1e-6
    assert abs(gkt_variance_prefactor(0.27 * RMAX, *FIT) - 0.028) < 1e-9   # halfway across
    # an empty road is driven at the desired velocity, a full one at the time headway
    assert abs(gkt_equilibrium_velocity(0.01, V0, T, TAU, RMAX, *FIT) - V0) < 0.1
    full = gkt_equilibrium_velocity(150.0, V0, T, TAU, RMAX, *FIT)
    headway = (1.0 / 150.0 - 1.0 / RMAX) * 3600.0 / T
    assert abs(full - headway) < 0.15 * headway
    # the equilibrium velocity falls all the way down
    velocities = [gkt_equilibrium_velocity(r, V0, T, TAU, RMAX, *FIT)
                  for r in range(5, 155, 5)]
    assert all(b < a for a, b in pairwise(velocities))
    # and the flow rises and then falls, with the capacity at about 31 vehicles a km
    capacity, at_density = gkt_capacity(V0, T, TAU, RMAX, *FIT)
    assert abs(capacity - 2160.0) < 5.0
    assert abs(at_density - 30.7) < 0.5
    # the correlation factor of Eq. 26 is what sets the time headway in dense traffic
    assert gkt_correlation(100.0, V0, T, TAU, RMAX, 0.048) > 1.0
    assert gkt_correlation(5.0, V0, T, TAU, RMAX, 0.048) < 1.0
    # neither the relaxation time nor the anticipation changes any of this (Sec. III A)
    assert gkt_equilibrium_velocity(40.0, V0, T, 20.0, RMAX, *FIT) == gkt_equilibrium_velocity(
        40.0, V0, T, TAU, RMAX, *FIT)
    assert abs(gkt_interaction_point(0.0, 80.0, GAMMA, T, RMAX)
               - GAMMA * (1.0 / RMAX + T * 80.0 / 3600.0)) < 1e-12


def test_the_braking_factor_has_the_limits_the_source_gives() -> None:
    """Eq. 19: B(0) = 1, B = 2 delta^2 for traffic much slower, B = 0 for much faster."""
    assert abs(gkt_boltzmann(0.0) - 1.0) < 1e-12
    assert gkt_boltzmann(-5.0) < 1e-6
    assert abs(gkt_boltzmann(8.0) / (2.0 * 64.0) - 1.0) < 0.02
    rising = [gkt_boltzmann(x / 4.0) for x in range(-20, 21)]
    assert all(b > a for a, b in pairwise(rising))


def test_homogeneous_traffic_stays_homogeneous() -> None:
    """With no perturbation the equilibrium of Eq. 23 is an exact solution of Eqs. 27-28."""
    run = simulate(M, None, {"amplitude": 0.0, "density": 35.0}, seed=1, max_steps=20)
    assert run.scalars["amplitude"] == 0.0
    assert abs(run.scalars["jam_density"] - 35.0) < 1e-9
    assert abs(run.scalars["mean_velocity"]
               - gkt_equilibrium_velocity(35.0, V0, T, TAU, RMAX, *FIT)) < 1e-6
    assert abs(run.scalars["equilibrium_flow"]
               - gkt_equilibrium_flow(35.0, V0, T, TAU, RMAX, *FIT)) < 1e-9


def test_a_small_perturbation_grows_only_between_the_critical_densities() -> None:
    """Fig. 5: linearly unstable from about 24 to 51 vehicles a km, stable outside."""
    quiet = [simulate(M, None, {"density": float(r), "amplitude": 1.0}, seed=1,
                      max_steps=60).scalars for r in (20, 55)]
    loud = [simulate(M, None, {"density": float(r), "amplitude": 1.0}, seed=1,
                     max_steps=60).scalars for r in (30, 45)]
    for s in quiet:
        assert s["jammed"] is False
        assert s["amplitude"] < 0.5          # a vehicle a km of perturbation has died away
    for s in loud:
        assert s["jammed"] is True
        assert s["amplitude"] > 40.0         # it has grown into stop-and-go waves
        # 'the characteristic outflow from traffic jams of about 1800 +- 200 vehicles per
        # hour and lane' and a 'typical dissolution velocity of about -15 +- 5 km/h'
        assert abs(s["outflow"] - 1800.0) < 200.0
        assert abs(s["group_velocity"] + 15.0) < 5.0
        assert s["overcrowded"] is False     # the density never reaches a standing queue


def test_the_developed_jam_does_not_remember_where_it_came_from() -> None:
    """'The density inside localized clusters is independent of the inflow.'"""
    runs = [simulate(M, None, {"density": float(r), "amplitude": float(a)}, seed=1,
                     max_steps=60)
            for r, a in ((35, 10), (45, 10))]
    jams = [r.scalars["jam_density"] for r in runs]
    assert all(60.0 < j < 75.0 for j in jams)
    assert abs(jams[0] - jams[1]) < 1.0
    outs = [r.scalars["outflow_density"] for r in runs]
    assert all(18.0 < o < 23.0 for o in outs)
    # the jam is a sharp front, not a smooth bump: the density crosses most of its range
    # within a few cells of road
    profile = np.asarray(runs[0].node["density"])
    middle = 0.5 * (profile.max() + profile.min())
    steep = np.max(np.abs(np.diff(profile)))
    assert steep > 0.2 * (profile.max() - profile.min())
    assert np.count_nonzero(profile > middle) < 0.5 * profile.size
    # the front velocity read off the two states agrees with the engine's own
    first, second = runs[0].scalars["jam_density"], runs[0].scalars["outflow_density"]
    assert abs(gkt_group_velocity(first, runs[0].scalars["jam_flow"], second,
                                 runs[0].scalars["outflow"])
               - runs[0].scalars["group_velocity"]) < 1e-9


def test_slower_relaxation_is_what_makes_the_traffic_unstable() -> None:
    """'For tau <= 12 s the system is globally stable', which is V_0' <= 59."""
    assert abs(gkt_scaled_desired(V0, TAU, RMAX) - 171.11) < 0.01
    assert abs(gkt_scaled_desired(V0, 12.0, RMAX) - 58.67) < 0.01
    quick = simulate(M, None, {"relaxation": 12.0, "density": 35.0, "amplitude": 10.0},
                     seed=1, max_steps=60).scalars
    assert quick["globally_stable"] is True
    assert quick["jammed"] is False
    assert quick["amplitude"] < 1.0
    slow = simulate(M, None, {"density": 35.0, "amplitude": 10.0}, seed=1,
                    max_steps=60).scalars
    assert slow["globally_stable"] is False
    assert slow["jammed"] is True


def test_the_non_local_braking_is_what_holds_a_jam_together() -> None:
    """The two simplifications the source contrasts its model with."""
    # read where the driver is rather than ahead, the braking has nothing to anticipate and
    # the density runs all the way up to a standing queue, the model's signature of a crash
    local = simulate(M, None, {}, seed=1, max_steps=30, variant="local_braking").scalars
    assert local["overcrowded"] is True
    assert local["jam_density"] > 0.99 * RMAX
    # with the variance prefactor held at its free-traffic value the sharp drop in velocity
    # at the transition goes with it, and so does the instability at this density
    flat = simulate(M, None, {}, seed=1, max_steps=30, variant="constant_variance").scalars
    assert flat["jammed"] is False
    assert flat["capacity"] < 0.7 * local["capacity"]
