"""PM-514, motility-induced phase separation of run-and-tumble particles.

Checked against J. Tailleur and M. E. Cates, 'Statistical mechanics of
interacting run-and-tumble bacteria' (Phys. Rev. Lett. 100 (2008) 218103,
arXiv:0803.1069v2): Eq. 19 gives the spinodal window rho in (125, 500) for
the Fig. 1 parameters (lambda = 0.01, phi = 250) and phase separation needs
phi > 2/lambda; the common-tangent densities are those of Fig. 1 (60 and
800); without interactions particles diffuse with D = v^2/alpha (Eq. 5); from
a uniform state at density 400 the system separates into domains at those
densities (Fig. 1); a dilute system outside the binodals stays uniform; a
fully separated state persists for mean densities between the binodals.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_mips import binodals, mips_curvature, spinodals
from unde.engines import engine_for
from unde.models.catalogue import SPECS
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph

MODEL = next(spec for spec in SPECS if spec.id == "PM-514")


def test_eq_19_spinodal_window() -> None:
    """Eq. 19 with psi = 0: f'' = 1/rho + d ln v/d rho is negative exactly between the
    spinodals, 125 and 500 for lambda = 0.01, phi = 250; for phi <= 2/lambda there is
    no window, and v = v0 exp(-lambda rho) is unstable for all rho > 1/lambda."""
    lo, hi = spinodals(0.01, 250.0)
    assert abs(lo - 125.0) < 1e-9 and abs(hi - 500.0) < 1e-9
    assert mips_curvature(400.0, 0.01, 250.0) < 0 < mips_curvature(100.0, 0.01, 250.0)
    assert mips_curvature(600.0, 0.01, 250.0) > 0
    assert spinodals(0.01, 199.0) is None
    assert mips_curvature(150.0, 0.01, 1e12) < 0 < mips_curvature(50.0, 0.01, 1e12)


def test_common_tangent_densities_of_fig_1() -> None:
    """Fig. 1: the common-tangent densities are 60 and 800 (dashed lines)."""
    gas, dense = binodals(2.5, 0.01, 250.0)
    assert abs(gas - 60.0) < 3.0
    assert abs(dense - 800.0) < 10.0


def test_free_particles_diffuse_with_v2_over_alpha() -> None:
    """Eq. 5 with constant speed: D = v^2/alpha; with lambda = 0 the mean square
    displacement over a time t is 2 D t (here v0 = 2.5, alpha = 2, D = 3.125)."""
    params = MODEL.resolve_params({"slowing": 0.0, "tumble": 2.0, "length": 1e5,
                                   "particles": 4000, "cells": 64, "range": 100.0})
    engine = engine_for("E12", MODEL.rule)
    compiled = engine.compile(MODEL, NoGraph(), params)
    state = engine.initialise(compiled, InitSpec(), 5)
    x0 = state.data["x"].copy()
    engine.advance(state, StopSpec(max_time=2.0))
    step = (state.data["x"] - x0 + 5e4) % 1e5 - 5e4  # minimum image on the ring
    msd = np.mean(step ** 2)
    assert abs(msd / (2 * 3.125 * state.time) - 1) < 0.08


def test_fig_1_spinodal_dynamics() -> None:
    """Fig. 1: 6400 particles at mean density 400, inside the spinodal window, leave the
    uniform state and form dense and dilute domains near the binodal densities."""
    r = simulate(MODEL, None, {}, seed=2, max_time=400)
    contrast = np.asarray(r.series["density contrast"])
    assert contrast[0] < 0.1 and r.scalars["contrast"] > 0.4
    assert abs(r.scalars["largest_density"] - 797.0) < 120.0
    assert r.scalars["smallest_density"] < 120.0


def test_dilute_system_stays_uniform() -> None:
    """Outside the binodals (mean density 40) the density only fluctuates; without
    slowing (lambda = 0) a dense system stays uniform too."""
    dil = np.asarray(simulate(MODEL, None, {"particles": 640}, seed=2, max_time=200)
                     .series["density contrast"])
    assert dil.max() < 0.4 and abs(dil[-50:].mean() - dil[:50].mean()) < 0.1
    free = simulate(MODEL, None, {"slowing": 0.0}, seed=2, max_time=100).scalars
    assert free["contrast"] < 0.1


def test_separated_state_persists_between_binodals() -> None:
    """A fully phase-separated start stays separated for mean densities between the
    binodals: 400 (unstable uniform state) and 150 (between binodal and spinodal)."""
    for n in (6400, 2400):
        s = simulate(MODEL, None, {"particles": n}, seed=3, variant="separated",
                     max_time=100).scalars
        assert s["largest_density"] > 650.0 and s["smallest_density"] < 120.0
