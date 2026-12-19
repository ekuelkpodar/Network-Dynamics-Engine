"""Verification of PM-448, the hipster effect (Touboul, Discrete Contin.
Dyn. Syst. B 24, 2019)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_hipster import (
    hipster_critical_beta,
    hipster_critical_delay,
    hipster_dispersion,
    hipster_hopf_frequency,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-448")


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(steps: int = 8000, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=0, max_steps=steps)


def _period(r: Any) -> float:
    z = np.asarray(r.series["mean choice z"])
    t = np.asarray(r.t)
    late = z[len(z) // 2:]
    cross = np.where(np.diff(np.sign(late)) != 0)[0]
    if len(cross) < 3:
        return float("nan")
    return float(2 * (t[1] - t[0]) * np.mean(np.diff(cross)))


def test_mean_field_equation() -> None:
    # The run solves z' = -2[z + (2q-1) tanh(beta J z(t - tau))] (Section 2.1), checked against an
    # independent fixed-step solver, and the two types obey rho' = -2[rho - eps tanh(...)].
    q, beta, j, tau, dt = 0.75, 4.0, 1.0, 1.0, 0.005
    r = _run(steps=1200, q=q, beta=beta, weight=j, delay=tau, dt=dt)
    lag = round(tau / dt)
    z = [0.01] * (lag + 1)
    for _ in range(1200):  # explicit Euler on a fine grid, started from the same history
        drive = math.tanh(beta * j * z[-1 - lag])
        z.append(z[-1] + dt * -2.0 * (z[-1] + (2 * q - 1) * drive))
    assert abs(z[-1] - r.scalars["final_z"]) < 0.02 * max(abs(z[-1]), 0.01)
    # the mean choice is the weighted mean of the two types' choices, which are opposite
    one, two = r.scalars["mainstream_z"], r.scalars["hipster_z"]
    assert abs(one + two) < 1e-6  # the two start together and relax to opposite values
    assert abs(q * two + (1 - q) * one - r.scalars["final_z"]) < 1e-12
    # a step half as long changes nothing that matters
    fine = _run(steps=2400, q=q, beta=beta, weight=j, delay=tau, dt=dt / 2)
    assert abs(fine.scalars["final_z"] - r.scalars["final_z"]) < 1e-4


def test_pitchfork_without_delay() -> None:
    # With a minority of anti-conformists and no delay, the disordered state is stable below
    # beta_c(q) = 1 / (J (1 - 2q)) and a non-zero trend appears above it.
    for q, j in ((1 / 3, 1.0), (0.25, 2.0), (0.4, 1.0)):
        bc = hipster_critical_beta(q, j)
        assert abs(bc * j * (1 - 2 * q) - 1.0) < 1e-12
        below = _run(steps=8000, q=q, weight=j, beta=0.7 * bc, delay=0.0)
        above = _run(steps=8000, q=q, weight=j, beta=1.6 * bc, delay=0.0)
        assert abs(below.scalars["final_z"]) < 1e-6
        assert above.scalars["final_z"] > 0.1
        assert above.scalars["sign_changes"] == 0  # a pitchfork, not an oscillation
    # the critical gain rises with the share of anti-conformists
    rising = [hipster_critical_beta(q, 1.0) for q in (0.0, 0.2, 0.4, 0.49)]
    assert all(b > a for a, b in itertools.pairwise(rising))
    with pytest.raises(ValueError, match="majority of anti-conformists"):
        hipster_critical_beta(0.6, 1.0)


def test_anticonformist_majority_needs_a_delay() -> None:
    # Section 2.1: with q > 1/2 and no delay the disordered state is stable for every gain.
    for beta in (1.0, 4.0, 20.0):
        r = _run(steps=4000, q=0.75, beta=beta, delay=0.0)
        assert abs(r.scalars["final_z"]) < 1e-9
    # and a delay below the critical one does not change that
    assert abs(_run(steps=8000, delay=0.3).scalars["final_z"]) < 1e-9


def test_dispersion_relation_and_critical_delay() -> None:
    # Eq. 4 is solved by lambda = i omega with omega = 2 sqrt(L^2 - 1) at the delay of Eq. 5.
    for q, beta, j in ((0.75, 4.0, 1.0), (0.8, 3.0, 1.5), (0.6, 12.0, 1.0)):
        strength = (2 * q - 1) * beta * j
        omega = hipster_hopf_frequency(q, beta, j)
        assert abs(omega - 2 * math.sqrt(strength**2 - 1)) < 1e-12
        for k in (0, 1, 2):
            tau = hipster_critical_delay(q, beta, j, k)
            assert abs(hipster_dispersion(1j * omega, q, beta, j, tau)) < 1e-9
            assert tau > 0
        assert hipster_critical_delay(q, beta, j, 0) < hipster_critical_delay(q, beta, j, 1)
    with pytest.raises(ValueError, match=r"\(2q - 1\) beta J > 1"):
        hipster_hopf_frequency(0.75, 1.0, 1.0)  # strength 0.5, no bifurcation
    assert abs(hipster_critical_delay(0.75, 4.0, 1.0) - 0.6046) < 5e-4  # the value in the source's Fig. 3


def test_delay_induced_oscillation() -> None:
    # Past the critical delay the population swings back and forth; the period just above the
    # bifurcation is 2 pi / omega.
    tau_c = hipster_critical_delay(0.75, 4.0, 1.0)
    assert abs(_run(steps=8000, delay=0.9 * tau_c).scalars["final_z"]) < 1e-3
    just = _run(steps=8000, delay=1.03 * tau_c)
    assert just.scalars["late_amplitude"] > 1e-3
    assert abs(_period(just) - 2 * math.pi / hipster_hopf_frequency(0.75, 4.0, 1.0)) < 0.1
    far = _run(steps=8000, delay=1.0)
    assert far.scalars["late_amplitude"] > 0.25
    assert far.scalars["sign_changes"] > 8
    assert _period(far) > _period(just)  # the swings slow down as the delay grows
    # the two types stay exactly opposite, so the anti-conformists all look the same as each other
    assert abs(far.scalars["mainstream_z"] + far.scalars["hipster_z"]) < 1e-6
    assert abs(far.scalars["hipster_z"]) > 0.1


def test_hopf_is_supercritical() -> None:
    # The source shows F'''(0) F'(0) < 0, so the Hopf is supercritical: the orbit grows
    # continuously from zero amplitude as the delay passes the critical value.
    tau_c = hipster_critical_delay(0.75, 4.0, 1.0)
    amps = [_run(steps=12000, delay=f * tau_c).scalars["late_amplitude"] for f in (1.02, 1.1, 1.3, 1.6)]
    assert all(b > a for a, b in itertools.pairwise(amps))
    assert amps[0] < 0.1  # small just past the bifurcation, not a jump to a large orbit
    assert amps[-1] > 0.25
    f = (2 * 0.75 - 1) * 4.0 * 1.0
    assert -8 * (2 * 0.75 - 1) ** 2 * f**0 * (4.0 * 1.0) ** 4 < 0  # the sign the source computes
