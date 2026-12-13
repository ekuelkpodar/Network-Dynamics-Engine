"""Verification of PM-192 Log-periodic power law (engine E4, no network).

Source: Johansen, Ledoit, Sornette, "Crashes as Critical Points",
arXiv:cond-mat/9810071v2.

The engine integrates the growth law dy/dt = (crash size) x (hazard rate)
with the hazard rate of the source's Eq. 17, written in the constants of its
fits; the tests compare the result with the closed form of Eq. 18, with the
geometric shortening of Eq. 19 and with the curve drawn in Fig. 3.  Nothing
is random.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, simulate

#: the caption of Fig. 3, with the phase as in the figure (see the spec)
A, B, C, TC, M, W, PHI, T0 = 412.0, -165.0, 12.0, 87.74, 0.33, 7.4, -2.0, 85.5


def _eq18(t: np.ndarray, a: float = A, b: float = B, c: float = C, tc: float = TC, m: float = M,
          w: float = W, phi: float = PHI) -> np.ndarray:
    """Eq. 18 in the fitting form of Sec. 4.2, written out here independently."""
    tau = tc - t
    return np.asarray(a + b * tau ** m + c * tau ** m * np.cos(w * np.log(tau) + phi))


def test_integration_matches_equation_18() -> None:
    """The integrated level is the closed form at every recorded time, to the
    accuracy of the integrator (relative tolerance 1e-10 per step; 1e-8 asked
    here), up to 0.01 years before the critical time, where the growth rate
    is 2,400 times its value at the start."""
    r = simulate("PM-192", max_time=2.23)
    t = T0 + r.t
    assert r.stop_reason == "time-limit" and t.size == 201
    assert r.series["level"] == pytest.approx(_eq18(t), rel=1e-8)
    assert r.series["time_to_critical"] == pytest.approx(TC - t, abs=1e-10)
    assert abs(r.series["rate"][-1]) > 500 * abs(r.series["rate"][0])
    # the recorded rate is the derivative of the closed form (central differences, step 1e-6)
    h = 1e-6
    assert r.series["rate"][:-1] == pytest.approx(
        (_eq18(t[:-1] + h) - _eq18(t[:-1] - h)) / (2 * h), rel=1e-5, abs=1e-5)
    assert analytic.log_periodic_level(t, A, B, C, TC, M, W, PHI) == pytest.approx(_eq18(t), rel=1e-14)

    # another set of constants: the logarithm of a price, as in Eq. 18 itself
    other = {"critical_level": 5.9, "power_law_amplitude": -0.38, "oscillation_amplitude": 0.02,
             "critical_time": 1987.81, "exponent": 0.68, "omega": 8.9, "phase": 0.7,
             "start_time": 1980.0}
    r = simulate("PM-192", max_time=7.8, **other)
    assert r.series["level"] == pytest.approx(
        _eq18(1980.0 + r.t, 5.9, -0.38, 0.02, 1987.81, 0.68, 8.9, 0.7), rel=1e-9)
    assert r.series["rate"].min() > 0  # a hazard rate that is never negative: the price only rises
    # a start value of one's own shifts the whole curve
    r2 = simulate("PM-192", max_time=7.8, initial=[5.0], **other)
    assert r2.series["level"] - r.series["level"] == pytest.approx(5.0 - r.series["level"][0], abs=1e-9)


def _peak(start: float, length: float) -> float:
    """Date of the local maximum of the level inside a window, from a run of
    the engine over that window: the one recorded step in which the growth
    rate turns from positive to negative, refined by the zero of the rate
    (linear between two rows 1/200 of the window apart)."""
    r = simulate("PM-192", max_time=length, start_time=start)
    rate = r.series["rate"]
    turn = np.flatnonzero((rate[:-1] > 0) & (rate[1:] <= 0))
    assert turn.size == 1
    i = int(turn[0])
    t = r.t[i] + (r.t[i + 1] - r.t[i]) * rate[i] / (rate[i] - rate[i + 1])
    return start + float(t)


def test_successive_peaks_shrink_by_equation_19() -> None:
    """Eq. 19: the intervals between successive local maxima shrink by the
    constant factor lambda = exp(2 pi / omega) = 2.3375 for omega = 7.4.  Four
    maxima of the default curve are located from runs of the engine over
    windows around them (0.08 to 0.3 years long, 200 steps each, which fixes
    a maximum to better than 1e-6 years)."""
    peaks = [_peak(86.40, 0.30), _peak(87.10, 0.25), _peak(87.45, 0.15), _peak(87.60, 0.08)]
    assert peaks == pytest.approx([86.534, 87.224, 87.519, 87.645], abs=1e-3)
    gaps = np.diff(peaks)
    ratio = math.exp(2 * math.pi / W)
    assert analytic.log_periodic_scaling_ratio(W) == ratio == pytest.approx(2.33749, abs=1e-5)
    assert gaps[:-1] / gaps[1:] == pytest.approx([ratio, ratio], rel=1e-4)
    # equivalently the times left at the maxima form a geometric sequence
    left = TC - np.asarray(peaks)
    assert left[:-1] / left[1:] == pytest.approx([ratio] * 3, rel=1e-4)


def test_curve_of_figure_3() -> None:
    """The fitted curve drawn in Fig. 3 (S&P 500, July 1985 to the crash of
    October 1987), read off the figure: it starts near 187 at 85.5, has local
    maxima near (86.5, 247), (87.2, 287) and (87.5, 317) and local minima near
    (86.8, 241) and (87.35, 283).  Reading error: 0.04 years and 3 index
    points.  The run uses the default values, which are the caption's."""
    r = simulate("PM-192", max_time=2.2)
    t, level, rate = T0 + r.t, r.series["level"], r.series["rate"]
    assert level[0] == pytest.approx(187, abs=3)
    up = np.flatnonzero((rate[:-1] > 0) & (rate[1:] <= 0))    # maxima between rows i and i + 1
    down = np.flatnonzero((rate[:-1] < 0) & (rate[1:] >= 0))  # minima
    assert r.scalars["peaks_recorded"] == up.size
    for found, read in ((up[:3], [(86.5, 247), (87.2, 287), (87.5, 317)]),
                        (down[1:3], [(86.8, 241), (87.35, 283)])):
        for i, (when, height) in zip(found, read, strict=True):
            assert t[i] == pytest.approx(when, abs=0.04 + 0.011)  # reading error plus one row
            assert max(level[i], level[i + 1]) == pytest.approx(height, abs=3)
    # the curve leaves the frame of the figure (350) shortly before the critical time
    assert level[-1] > 350 and r.scalars["end_date"] == pytest.approx(87.7)


def test_pure_power_law_of_equation_14() -> None:
    """Without the oscillating term the model is Eq. 14: log p = log p_c -
    (kappa B / beta) (t_c - t)^beta, the growth rate is kappa times the hazard
    rate B (t_c - t)^(-alpha) of Eq. 13 with alpha = 1 - beta, and the level
    never falls."""
    kappa, hazard_b, beta, tc = 0.3, 0.5, 0.4, 10.0
    r = simulate("PM-192", max_time=9.9, critical_level=2.0, power_law_amplitude=-kappa * hazard_b / beta,
                 oscillation_amplitude=0.0, omega=0.0, phase=0.0, exponent=beta, critical_time=tc,
                 start_time=0.0)
    left = tc - r.t
    assert r.series["level"] == pytest.approx(2.0 - kappa * hazard_b / beta * left ** beta, rel=1e-9)
    assert r.series["rate"] == pytest.approx(kappa * hazard_b * left ** (beta - 1.0), rel=1e-12)
    assert np.all(np.diff(r.series["level"]) > 0) and r.scalars["peaks_recorded"] == 0
    assert r.scalars["scaling_ratio"] == math.inf
    # the constants of the hazard rate recovered from the fit constants (Eqs. 3 and 17)
    h = analytic.log_periodic_hazard_constants(-kappa * hazard_b / beta, 0.0, beta, 0.0, 0.0, kappa)
    assert h["B0"] == pytest.approx(hazard_b) and h["alpha"] == pytest.approx(1 - beta) and h["positive"] == 1.0


def test_hazard_constants_integrate_to_the_price() -> None:
    """kappa times the hazard rate of Eq. 17, with the constants returned for a
    set of fit constants, is the growth rate of Eq. 18 with those constants."""
    b, c, m, w, phi, kappa = -0.38, 0.02, 0.68, 8.9, 0.7, 0.25
    h = analytic.log_periodic_hazard_constants(b, c, m, w, phi, kappa)
    tau = np.geomspace(1e-3, 8.0, 400)
    hazard = h["B0"] * tau ** -h["alpha"] + h["B1"] * tau ** -h["alpha"] * np.cos(w * np.log(tau) + h["psi"])
    assert kappa * hazard == pytest.approx(analytic.log_periodic_rate(10.0 - tau, b, c, 10.0, m, w, phi), rel=1e-9)
    assert h["positive"] == 1.0 and hazard.min() > 0
    # the default (the fit of Fig. 3) is not of this kind: its rate is negative at times
    assert analytic.log_periodic_hazard_constants(B, C, M, W, PHI, 0.25)["positive"] == 0.0
    assert simulate("PM-192", max_time=2.2).scalars["lowest_rate"] < 0
