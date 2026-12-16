"""The empirical demonstration's data handling (the full run is `usde demo empirical`)."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from usde.benchmarks import empirical as emp


def test_usde_empirical_wave_is_the_stated_window() -> None:
    wave = emp.load_wave()
    assert len(wave) == 17
    assert wave[0][0] == 0 and wave[0][2] == emp.WINDOW[0].isoformat()
    assert wave[-1][2] == emp.WINDOW[1].isoformat()
    assert all(b[0] - a[0] == 7 for a, b in pairwise(wave))
    assert emp._csv(wave).decode().splitlines()[0] == "t,cases"


def test_usde_empirical_full_series() -> None:
    full = emp.load_full()
    assert len(full) == 173 and full[0][0] == 0


def test_usde_empirical_refuses_a_changed_file(tmp_path: Path) -> None:
    bad = tmp_path / "x.csv"
    bad.write_bytes(emp.DATA_FILE.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        emp.load_wave(bad)
    with pytest.raises(ValueError, match="SHA-256"):
        emp.load_full(bad)
