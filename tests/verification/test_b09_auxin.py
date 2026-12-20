"""Verification of PM-546, the auxin-driven polarized transport model of
Jonsson, Heisler, Shapiro, Meyerowitz and Mjolsness, Proc. Natl. Acad.
Sci. USA 103 (2006) 1633-1638.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_auxin import (
    fastest_wavenumber,
    growth_rate,
    is_unstable,
    peak_spacing,
    polarisation,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-546")
DEFAULTS: dict[str, float] = {param.name: param.default for param in MODEL.params}


def _run(steps: int = 3000, seed: int = 3, variant: str | None = None, **changes: float) -> Any:
    return simulate(MODEL, None, {**DEFAULTS, **changes}, seed=seed, max_steps=steps,
                    variant=variant)


def test_auxin_is_conserved() -> None:
    """Eq. 1 only moves auxin between cells, so the total never changes,
    on a row and on a sheet alike."""
    for variant in (None, "square-sheet", "no-carrier"):
        cells = 12.0 if variant == "square-sheet" else DEFAULTS["cells"]
        result = _run(500, variant=variant, cells=cells)
        expected = DEFAULTS["level"] * (cells ** 2 if variant == "square-sheet" else cells)
        assert result.scalars["total_auxin"] == pytest.approx(expected, rel=1e-4)
        assert result.scalars["lowest_auxin"] >= 0.0


def test_the_fixed_point_turns_unstable_at_half() -> None:
    """The source's threshold: the homogeneous fixed point is unstable
    when D / TP < 0.5, and no mode grows at or above it."""
    angles = np.linspace(0.0, np.pi, 400)
    for ratio in (0.0, 0.2, 0.49):
        assert is_unstable(ratio)
        assert growth_rate(angles, ratio).max() > 0.0
    for ratio in (0.5, 0.75, 2.0):
        assert not is_unstable(ratio)
        assert growth_rate(angles, ratio).max() <= 1e-12
    # and the simulation follows: the spread grows below the threshold
    # and dies above it
    assert _run(2000, passive=0.2).scalars["spread_of_auxin"] > 0.1
    assert _run(2000, passive=0.75).scalars["spread_of_auxin"] < 1e-6


def test_peaks_stand_further_apart_as_passive_transport_grows() -> None:
    """Fig. 3: a larger D / TP leaves the peaks further apart, and above
    the threshold no pattern forms at all."""
    spacings = []
    for ratio in (0.0, 0.1, 0.25, 0.4):
        result = _run(3000, passive=ratio)
        assert result.scalars["patterned"]
        spacings.append(result.scalars["spacing_of_peaks"])
        assert result.scalars["spacing_of_peaks"] >= 0.8 * peak_spacing(ratio)
    assert spacings == sorted(spacings)
    assert spacings[-1] > 2 * spacings[0]
    flat = _run(3000, passive=0.6)
    assert not flat.scalars["patterned"]
    assert flat.scalars["peaks"] == 0


def test_the_pattern_grows_at_the_wavelength_predicted() -> None:
    """The source says the dynamics away from the fixed point has a
    wavelength set by the parameters; it is the mode of largest growth
    rate, cos q* = 1/2 + D / TP."""
    cells = 60
    for ratio in (0.0, 0.2, 0.3):
        for seed in (3, 4):
            result = _run(200, seed=seed, cells=float(cells), passive=ratio, spread=1e-06)
            auxin = np.asarray(result.node["auxin"], dtype=float)
            power = np.abs(np.fft.rfft(auxin - auxin.mean())) ** 2
            mode = int(np.argmax(power))
            measured = 2.0 * np.pi * mode / cells
            assert measured == pytest.approx(fastest_wavenumber(ratio), abs=0.15)


def test_without_the_carrier_nothing_patterns() -> None:
    """With PIN1 removed Eq. 1 is plain diffusion, which evens the auxin
    out however small the passive strength is."""
    result = _run(2000, variant="no-carrier", passive=0.1)
    assert result.scalars["spread_of_auxin"] < 1e-5
    assert result.scalars["peaks"] == 0
    assert result.scalars["highest_auxin"] == pytest.approx(DEFAULTS["level"], rel=1e-4)


def test_polarity_reverses_between_an_old_and_a_new_peak() -> None:
    """Fig. 6: the carrier of a cell between two peaks points at
    whichever is the richer, so it turns around as a new peak overtakes
    an old one.

    The share of a cell's PIN1 facing a neighbour is that neighbour's
    share of the surrounding auxin, so the test reads the polarisation
    off directly as the new peak grows.
    """
    neighbours = np.array([[0, 2], [0, 2], [1, 3]])   # cell 1 lies between 0 and 2
    before = np.array([2.0, 1.0, 0.5, 1.0])
    after = np.array([2.0, 1.0, 3.0, 1.0])
    shares_before = polarisation(before, neighbours)
    shares_after = polarisation(after, neighbours)
    assert shares_before[1, 0] > shares_before[1, 1]   # towards the old peak
    assert shares_after[1, 1] > shares_after[1, 0]     # and then towards the new one
    assert np.allclose(shares_before.sum(axis=1), 1.0)
