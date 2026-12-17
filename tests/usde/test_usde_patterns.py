"""Epidemic patterns (usde.inference.patterns): closed-form curves, undefined patterns, refusals."""

from __future__ import annotations

import numpy as np
import pytest

from usde.inference.calibration import ReferenceODE
from usde.inference.patterns import (
    N_SERIES_POINTS,
    PATTERNS,
    patterns,
    summary_names,
    summary_vector,
)


def test_usde_patterns_on_an_exponential_rise_and_fall() -> None:
    t = np.linspace(0.0, 20.0, 201)
    y = np.where(t <= 10.0, np.exp(0.5 * t), np.exp(0.5 * 10.0) * np.exp(-0.3 * (t - 10.0)))
    p = patterns(t, y)
    assert p.values["peak_time"] == pytest.approx(10.0)
    assert p.values["peak_value"] == pytest.approx(np.exp(5.0))
    assert p.values["growth_rate"] == pytest.approx(0.5, rel=1e-6)
    # half the peak is reached at t = 10 - ln 2 / 0.5 (to the grid step)
    assert p.values["time_to_half_peak"] == pytest.approx(10.0 - np.log(2.0) / 0.5, abs=0.1)
    area = np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t))
    assert p.values["final_size"] == pytest.approx(area) and p.final_size_kind == "area"
    assert p.series.size == N_SERIES_POINTS and not p.reasons


def test_usde_patterns_on_the_sir_ode() -> None:
    """Final size from the removed series; the early growth rate is close to beta - gamma."""
    t = np.linspace(0.0, 80.0, 161)
    lat = ReferenceODE("km-sir").simulate({"beta": 0.5, "gamma": 0.2, "i0": 1e-5}, t, 0)
    p = patterns(t, lat["I"], cumulative=lat["R"])
    assert p.final_size_kind == "cumulative"
    assert p.values["final_size"] == pytest.approx(lat["R"][-1])
    assert p.values["growth_rate"] == pytest.approx(0.3, rel=0.03)
    assert p.values["peak_time"] == pytest.approx(float(t[np.argmax(lat["I"])]))


def test_usde_patterns_that_are_not_defined_say_why() -> None:
    t = np.arange(10.0)
    zero = patterns(t, np.zeros(10))
    assert np.isnan(zero.values["growth_rate"]) and zero.reasons["growth_rate"] == "no cases"
    assert np.isnan(zero.values["time_to_half_peak"]) and "no cases" in zero.reasons["time_to_half_peak"]
    falling = patterns(t, 100.0 * np.exp(-t))
    assert np.isnan(falling.values["growth_rate"]) and "no rise" in falling.reasons["growth_rate"]
    short = patterns(t, np.array([1.0, 30.0, 100.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.0]))
    assert "fewer than" in short.reasons["growth_rate"]
    gap = patterns(t, np.array([1.0, 0.0, 2.0, 3.0, 4.0, 30.0, 100.0, 50.0, 20.0, 10.0]))
    assert "zero value" in gap.reasons["growth_rate"]
    d = gap.to_dict()
    assert d["values"]["growth_rate"] is None and set(d["values"]) == set(PATTERNS)


def test_usde_patterns_summary_vector_is_finite_and_named() -> None:
    t = np.arange(10.0)
    v = summary_vector(t, np.zeros(10))
    assert v.shape == (len(PATTERNS) + N_SERIES_POINTS,) and np.all(np.isfinite(v))
    assert v[PATTERNS.index("growth_rate")] == 0.0 and v[PATTERNS.index("time_to_half_peak")] == 0.0
    w = summary_vector(t, np.array([1, 2, 4, 8, 16, 32, 16, 8, 4, 2.0]))
    assert w[PATTERNS.index("peak_value")] == pytest.approx(np.log1p(32.0))
    assert len(summary_names("I")) == v.size and summary_names("I")[0] == "I:peak_time"


@pytest.mark.parametrize(("t", "y", "msg"), [
    ([0.0], [1.0], "at least two"),
    ([0.0, 1.0], [1.0], "same length"),
    ([0.0, 0.0, 1.0], [1.0, 2.0, 3.0], "increasing"),
    ([0.0, 1.0, 2.0], [1.0, np.nan, 3.0], "finite"),
])
def test_usde_patterns_refuse_bad_input(t: list[float], y: list[float], msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        patterns(t, y)
