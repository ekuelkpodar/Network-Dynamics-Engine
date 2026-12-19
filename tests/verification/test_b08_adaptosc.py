"""Verification of PM-575, dynamic Hebbian learning in adaptive frequency
oscillators (Righetti, Buchli and Ijspeert, Physica D 216 (2006) 269-281)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_adaptosc import (
    adaptive_osc_basin_bounds,
    adaptive_osc_deviation_rate,
    adaptive_osc_first_order,
    adaptive_osc_second_order,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-575")
# the multi-frequency input of Eq. 43: F = 0.2 sin(20 t) + 0.5 sin(30 t) + 0.3 sin(40 t)
EQ43 = {"base_freq": 10.0, "amp1": 0.0, "amp2": 0.2, "amp3": 0.5, "amp4": 0.3}
EQ43_COMPONENTS = ((20.0, 0.2), (30.0, 0.5), (40.0, 0.3))


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(steps: int, variant: str | None = None, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=0, max_steps=steps, variant=variant)


def test_learns_the_input_frequency() -> None:
    """Section 3.1 and Fig. 2: started at 40 with an input at 30, the
    oscillator settles on the frequency of the input."""
    r = _run(400000, omega_init=40.0)
    assert r.scalars["final_frequency"] == pytest.approx(30.0, abs=0.1)
    assert r.scalars["measured_frequency"] == pytest.approx(30.0, rel=0.02)
    # it comes up to the input from below as well
    up = _run(60000, omega_init=27.0)
    assert up.scalars["final_frequency"] == pytest.approx(30.0, abs=0.1)
    assert up.scalars["frequency_change"] > 0


def test_coupling_sets_the_learning_rate() -> None:
    """Section 3.1 and Eq. 42: a larger coupling learns faster, and the
    drift of the mean frequency is the eps-squared deviation of Eq. 42.

    The first order term of Eq. 40 adds an oscillation of order eps around
    that mean, which here is as large as the drift itself, so the drift is
    read from the mean over a tenth of the run at each end.
    """
    moves = []
    for eps in (0.3, 0.6, 0.9):
        r = _run(10000, eps=eps, omega_init=33.0)
        t = np.asarray(r.t)
        w = np.asarray(r.series["frequency omega"])
        head, tail = t < 0.1 * t[-1], t > 0.9 * t[-1]
        moved = float(w[head].mean() - w[tail].mean())
        moves.append(moved)
        # the deviation is a rate that itself depends on omega, so the prediction is the
        # solution of omega' = eps^2 Dw(omega), sampled at the middle of each window
        times, omega, step = [float(t[head].mean()), float(t[tail].mean())], 33.0, t[-1] / 4000
        sampled = []
        for i in range(4000):
            now = i * step
            if times and now >= times[0]:
                sampled.append(omega)
                times.pop(0)
            k1 = adaptive_osc_deviation_rate(omega, ((30.0, 1.0),))
            k2 = adaptive_osc_deviation_rate(omega + 0.5 * step * eps * eps * k1, ((30.0, 1.0),))
            omega += step * eps * eps * k2
        assert moved == pytest.approx(sampled[0] - sampled[1], rel=0.1)
    assert moves[0] < moves[1] < moves[2]


@pytest.mark.parametrize(("time", "squared_error"), [(0.001, 1.70e-19), (1.0, 1.85e-7), (10.0, 4.25e-4)])
def test_second_order_approximation_matches_table_1(time: float, squared_error: float) -> None:
    """Section 3.2, Fig. 3 and Table 1: for F = sin(40 t) with eps = 0.9
    started at 30, the second order approximation of Eqs. 40-41 tracks the
    system, with the largest squared error the table gives."""
    eps, omega0, omega_f, dt = 0.9, 30.0, 40.0, 0.0001
    r = _run(round(time / dt), eps=eps, omega_init=omega0, base_freq=omega_f, dt=dt)
    worst2 = worst1 = 0.0
    for t, omega in zip(r.t, r.series["frequency omega"], strict=True):
        first = omega0 + eps * adaptive_osc_first_order(t, omega0, omega_f)
        second = first + eps * eps * adaptive_osc_second_order(t, omega0, omega_f)
        worst1 = max(worst1, abs(omega - first))
        worst2 = max(worst2, abs(omega - second))
    assert worst2 ** 2 == pytest.approx(squared_error, rel=0.1)
    if time >= 1.0:  # Fig. 3: on the time scale of the learning the second order is the better one
        assert worst2 < worst1


def test_multi_frequency_basins() -> None:
    """Section 3.3: the zeros of the deviation of Eq. 42 bound the basin of
    each component of the input, and the oscillator converges to the
    component whose basin it starts in."""
    bounds = adaptive_osc_basin_bounds(EQ43_COMPONENTS)
    assert len(bounds) == 2
    low, high = bounds
    assert 20.0 < low < 30.0 < high < 40.0
    for start, target in ((0.5 * (20.0 + low), 20.0), (0.5 * (low + 30.0), 30.0),
                          (0.5 * (30.0 + high), 30.0), (0.5 * (high + 40.0), 40.0)):
        r = _run(500000, None, omega_init=start, **EQ43)
        assert r.scalars["final_frequency"] == pytest.approx(target, abs=0.1)
    # the deviation changes sign at a bound, which is what makes it a bound
    assert adaptive_osc_deviation_rate(low - 0.05, EQ43_COMPONENTS) < 0
    assert adaptive_osc_deviation_rate(low + 0.05, EQ43_COMPONENTS) > 0


def test_frequency_is_kept_after_the_input_stops() -> None:
    """Section 1: learning changes the oscillator itself, so it keeps the
    learned frequency once the input is gone."""
    learned = _run(60000, omega_init=33.0).scalars["final_frequency"]
    assert learned == pytest.approx(30.0, abs=0.1)
    alone = _run(20000, omega_init=learned, amp1=0.0, amp2=0.0, amp3=0.0, amp4=0.0)
    assert alone.scalars["final_frequency"] == pytest.approx(learned, abs=1e-9)
    assert alone.scalars["measured_frequency"] == pytest.approx(learned, rel=1e-3)


def test_adaptive_van_der_pol() -> None:
    """Section 4.1 and Figs. 7-8: the Van der Pol oscillator with alpha = 50
    driven by sin(30 t) settles at omega near 34, where it oscillates at 30;
    started low it locks a higher component instead, at 30 / n."""
    r = _run(800000, variant="van-der-pol", eps=0.7, alpha=50.0, omega_init=40.0, base_freq=30.0,
             dt=0.0005)
    assert r.scalars["final_frequency"] == pytest.approx(34.0, abs=0.5)
    assert r.scalars["measured_frequency"] == pytest.approx(30.0, rel=0.01)
    low = _run(120000, variant="van-der-pol", eps=0.7, alpha=50.0, omega_init=15.0, base_freq=30.0,
               dt=0.0005)
    ratio = 30.0 / low.scalars["measured_frequency"]
    assert ratio == pytest.approx(round(ratio), abs=0.02) and round(ratio) > 1
    assert math.isclose(low.scalars["final_frequency"], 15.0, abs_tol=0.5)
