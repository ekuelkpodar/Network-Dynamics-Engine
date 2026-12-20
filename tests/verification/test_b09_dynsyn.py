"""Verification of PM-433, the network with dynamical synapses of
A. Levina, J. M. Herrmann and T. Geisel, Nature Physics 3 (2007)
857-860, read from the authors' arXiv copy 0712.1003v1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_dynsyn import (
    avalanche_pmf,
    limit_interval,
    mean_avalanche_size,
    mean_strength,
    power_law_fit,
    self_consistent,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-433")

#: Figs. 1, 3 and 4 all use u = 0.2 and nu = 10.
BASE: dict[str, Any] = {"alpha": 1.4, "usage": 0.2, "recovery": 10.0,
                        "external_input": 0.025, "settle": 20000.0}


def _run(steps: int, seed: int, variant: str | None = None, **changes: float) -> Any:
    params = {**BASE, "neurons": 300.0, **changes}
    return simulate(MODEL, None, params, seed=seed, max_steps=steps, variant=variant)


def test_static_network_matches_equation_11() -> None:
    """Eq. 11 is the avalanche-size distribution of the static network."""
    size = np.arange(1, 101)
    for a0 in (0.5, 0.8, 0.9):
        predicted = avalanche_pmf(size, a0, 100)
        assert predicted.sum() == pytest.approx(1.0, abs=1e-6)
        result = _run(600000, seed=11, variant="static-synapses",
                      neurons=100.0, alpha=a0, settle=20000.0)
        seen = np.asarray(result.events["probability"], dtype=float)
        for length in range(1, 7):
            assert seen[length - 1] == pytest.approx(predicted[length - 1], abs=0.01)


def test_mean_avalanche_size_follows_the_static_law() -> None:
    """<L> = N / (N - (N - 1) a0), the mean of Eq. 11."""
    for a0 in (0.5, 0.8, 0.9):
        result = _run(300000, seed=12, variant="static-synapses",
                      neurons=100.0, alpha=a0, settle=20000.0)
        predicted = mean_avalanche_size(a0, 100)
        assert result.scalars["mean_avalanche_size"] == pytest.approx(predicted, rel=0.05)
        assert result.scalars["predicted_mean_size"] == pytest.approx(predicted, rel=1e-9)


def test_simulation_sits_at_the_mean_field_fixed_point() -> None:
    """Fig. 4: the simultaneous solution of Eqs. 7 and 12.

    Both the mean strength u <J> and the mean inter-spike interval of a
    run of the full model agree with the fixed point, and both move with
    alpha the way Fig. 4 shows: the interval falls and the strength
    rises from right to left as alpha grows.
    """
    strengths, intervals = [], []
    for alpha in (1.3, 1.5, 1.8):
        isi, a0 = self_consistent(alpha, 0.2, 10.0, 300, 0.025)
        result = _run(150000, seed=13, alpha=alpha)
        assert result.scalars["mean_strength_times_u"] == pytest.approx(a0, rel=0.02)
        assert result.scalars["mean_interspike_interval"] == pytest.approx(isi, rel=0.08)
        # Eq. 7 reproduces the strength from the interval that was measured
        from_interval = 0.2 * mean_strength(
            alpha, 0.2, result.scalars["mean_interspike_interval"], 10.0, 300)
        assert from_interval == pytest.approx(result.scalars["mean_strength_times_u"], rel=0.02)
        strengths.append(a0)
        intervals.append(isi)
    assert strengths == sorted(strengths)
    assert intervals == sorted(intervals, reverse=True)


def test_avalanche_regimes_change_with_alpha() -> None:
    """Figs. 1 and 2: the avalanche distribution flattens as alpha grows,
    passes the -3/2 of the recordings the source cites near the alpha =
    1.4 it calls critical, and spreads through the whole network only
    well above that value, while the deviation from a power law stays
    flat over a wide range of alpha and then rises."""
    exponents, spanning, deviations = {}, {}, {}
    for alpha in (1.0, 1.4, 1.6, 2.5):
        result = _run(400000, seed=14, alpha=alpha)
        exponents[alpha] = result.scalars["power_law_exponent"]
        spanning[alpha] = result.scalars["share_spanning_the_network"]
        deviations[alpha] = result.scalars["deviation_from_power_law"]
    assert exponents[1.4] == pytest.approx(-1.5, abs=0.1)
    assert list(exponents.values()) == sorted(exponents.values())      # flatter as alpha grows
    assert spanning[1.0] == 0.0                                       # nothing spans the network
    assert spanning[1.4] < 0.001
    assert spanning[2.5] > 20 * spanning[1.4]
    assert deviations[1.6] < 1.2 * deviations[1.0]                    # the wide critical region
    assert deviations[2.5] > 2 * deviations[1.4]


def test_static_network_at_the_mean_strength_matches() -> None:
    """Fig. 3: a static network of strength a0 = u <J> has the same
    power-law exponent as the dynamical network it is taken from."""
    for alpha in (1.0, 1.2, 1.4):
        dynamic = _run(400000, seed=15, neurons=100.0, alpha=alpha)
        a0 = dynamic.scalars["mean_strength_times_u"]
        assert 0.76 < a0 < 0.93                       # the axis of Fig. 3
        static = _run(400000, seed=15, variant="static-synapses", neurons=100.0, alpha=a0)
        assert static.scalars["power_law_exponent"] == pytest.approx(
            dynamic.scalars["power_law_exponent"], abs=0.12)
        assert static.scalars["mean_avalanche_size"] == pytest.approx(
            dynamic.scalars["mean_avalanche_size"], rel=0.12)


def test_large_networks_approach_the_critical_coupling() -> None:
    """Eq. 4, case (d): u <J> tends to 1 and <isi> / N to
    c = -nu (ln(alpha - 1) - ln(alpha - 1 + u)) when I_ext falls as 1/N."""
    for alpha in (1.3, 2.0):
        limit = limit_interval(alpha, 0.2, 10.0)
        ratios, strengths = [], []
        for n in (300, 3000, 30000, 300000):
            isi, a0 = self_consistent(alpha, 0.2, 10.0, n, 0.025 * 300 / n)
            ratios.append(isi / n)
            strengths.append(a0)
        assert strengths[-1] == pytest.approx(1.0, abs=1e-3)
        assert strengths == sorted(strengths)
        assert ratios[-1] == pytest.approx(limit, rel=0.002)
        assert abs(ratios[0] - limit) > abs(ratios[-1] - limit)


def test_power_law_fit_recovers_a_known_exponent() -> None:
    """The fit of Figs. 2 and 3 returns the exponent it is given."""
    rng = np.random.default_rng(3)
    sizes = np.arange(1, 101)
    weights = sizes.astype(float) ** -1.5
    drawn = rng.choice(sizes, size=200000, p=weights / weights.sum())
    exponent, deviation = power_law_fit(drawn, 100)
    assert exponent == pytest.approx(-1.5, abs=0.05)
    assert deviation < 0.01
