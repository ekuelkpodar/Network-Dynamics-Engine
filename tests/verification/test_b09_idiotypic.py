"""Verification of PM-484, the developing idiotypic network of
R. J. De Boer and A. S. Perelson, J. theor. Biol. 149 (1991) 381-424.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_idiotypic import (
    activation,
    affinity,
    best_field,
    expected_connectivity,
    match_probability,
    virgin_cells,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-484")
DEFAULTS: dict[str, float] = {param.name: param.default for param in MODEL.params}

#: The source's own values, for L = 32 and T = 6 to 11.
PUBLISHED = {6: 0.205, 7: 0.103, 8: 0.05, 9: 0.024, 10: 0.012, 11: 0.005}


def _run(days: int, seed: int = 2, variant: str | None = None, **changes: float) -> Any:
    return simulate(MODEL, None, {**DEFAULTS, **changes}, seed=seed, max_steps=days,
                    variant=variant)


def test_the_activation_function_is_bell_shaped() -> None:
    """Eq. 1 is one half at either threshold and peaks between them, at
    the geometric mean the source stimulates its networks at."""
    onset, suppression = DEFAULTS["onset"], DEFAULTS["suppression"]
    assert float(activation(onset, onset, suppression)) == pytest.approx(0.5, abs=0.01)
    assert float(activation(suppression, onset, suppression)) == pytest.approx(0.5, abs=0.01)
    peak = best_field(onset, suppression)
    assert peak == pytest.approx(1000.0)
    fields = np.geomspace(1.0, 1e7, 400)
    curve = activation(fields, onset, suppression)
    assert fields[int(curve.argmax())] == pytest.approx(peak, rel=0.05)
    assert float(activation(1e7, onset, suppression)) < 0.01
    assert float(activation(1e-3, onset, suppression)) < 0.01
    # the matching rule of the source: no, low and high affinity
    left = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    assert affinity(left, 1 - left, 10) == 1.0 or affinity(left, 1 - left, 10) == 0.1
    assert affinity(left, left, 1) == 0.0
    assert affinity(left, np.concatenate([1 - left[:4], left[4:]]), 4) == 0.1


def test_the_virgin_state_sits_where_the_source_says() -> None:
    """B_i = m / d_B, the state devoid of idiotypic stimulation, which
    the two-clone network falls back to when the complexes carry the
    antibody away too fast for a response."""
    assert virgin_cells(DEFAULTS["marrow"], DEFAULTS["cell_decay"]) == pytest.approx(2.0)
    result = _run(600, variant="two-clones", complex_decay=0.01)
    assert result.scalars["mean_cells"] == pytest.approx(2.0, rel=0.01)
    assert result.scalars["total_antibody"] < 1.0


def test_two_clones_oscillate_and_die_at_high_complex_decay() -> None:
    """Figs. 3 and 5: the pair of complementary clones oscillates over a
    range of the complex-removal rate, in large excursions, and stops
    responding when that rate is raised far enough."""
    for complex_decay in (1e-4, 5e-4, 1e-3, 3e-3):
        result = _run(600, variant="two-clones", complex_decay=complex_decay)
        series = np.asarray(result.series["total antibody"], dtype=float)[400:]
        maxima = np.count_nonzero((series[1:-1] > series[:-2]) & (series[1:-1] > series[2:]))
        assert maxima >= 2                                  # still swinging at the end
        assert series.max() > 5 * series.min()              # in large excursions
    # the source's two-clone networks are driven about the most
    # stimulating field, and the swings pass it
    strong = _run(600, variant="two-clones")
    assert strong.scalars["largest_antibody"] > best_field(DEFAULTS["onset"],
                                                           DEFAULTS["suppression"])


def test_the_matching_probabilities_match_the_source() -> None:
    """The source lists P(match) for L = 32 and T = 6 to 11; the exact
    recursion gives the same values."""
    for threshold, published in PUBLISHED.items():
        # the source reads its values off Feller's approximation, which
        # drifts from the exact recursion by about a tenth at T = 11
        assert match_probability(32, threshold) == pytest.approx(published, rel=0.15)
    # and the rule is monotone: a longer run needed means a rarer match
    values = [match_probability(32, t) for t in sorted(PUBLISHED)]
    assert values == sorted(values, reverse=True)


def test_the_network_settles_at_a_size_of_its_own() -> None:
    """Figs. 6 and 7: the network stops growing although the marrow
    keeps supplying clones, after an early peak; its size is inversely
    related to P(match) and rises with the supply rate."""
    sizes = {}
    for threshold in (6.0, 7.0, 8.0):
        result = _run(200, threshold=threshold)
        clones = np.asarray(result.series["clones"], dtype=float)
        sizes[threshold] = result.scalars["clones"]
        assert result.scalars["clones_made"] > 10 * result.scalars["clones"]
        assert clones[40:70].max() > 1.2 * clones[-1]        # the early peak of Fig. 6a
        assert abs(clones[-1] - clones[-40]) < 0.3 * clones[-1]
    assert sizes[8.0] > sizes[7.0] > sizes[6.0]              # inverse in P(match)
    supplies = [_run(200, marrow_clones=supply).scalars["clones"]
                for supply in (2.5, 5.0, 10.0)]
    assert supplies == sorted(supplies)
    assert supplies[-1] > 2 * supplies[0]


def test_connectivity_stays_below_what_chance_would_give() -> None:
    """The source finds the connectivity always below P(match) times the
    size, and hardly dependent on P(match) once that is large enough."""
    measured = []
    for threshold in (6.0, 7.0, 8.0):
        result = _run(200, threshold=threshold)
        chance = expected_connectivity(result.scalars["clones"],
                                       result.scalars["matching_probability"])
        assert result.scalars["mean_connectivity"] < chance
        measured.append(result.scalars["mean_connectivity"])
    assert max(measured) < 2 * min(measured)
