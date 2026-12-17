"""Verification of PM-377 Arid vegetation with local facilitation
(vegetation-facilitation rule of engine E1).

Source: Kéfi, Rietkerk, Alados, Pueyo, Papanastasis, ElAich, de Ruiter,
'Spatial vegetation patterns and imminent desertification in Mediterranean
arid ecosystems', Nature 449, 213 (2007).  Runs use the source's 100 x 100
grid with four neighbours (periodic here) and count patches over the last
2,000 of 4,000 time units.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from unde import analytic, simulate
from unde.substrates import lattice

_G = lattice([100, 100])
STEPS = 4_000
FIG2_TOP = {"m": 0.15, "b": 0.8, "d": 0.2, "c": 0.3, "r": 0.0001}
FIG2_BOTTOM = {"delta": 0.1, "b": 0.6, "f": 0.9, "d": 0.2, "c": 0.3, "r": 0.0001}
FIG3 = {"f": 0.9, "delta": 0.1, "c": 0.3, "d": 0.2, "r": 0.0001}


def _run(**params: Any) -> Any:
    return simulate("PM-377", _G, seed=1, max_steps=STEPS, **params)


def _slopes(r: Any) -> list[float]:
    """Exponents of the patch-size density over sizes 1-10, 10-100 and 100-1000."""
    s, k = r.events["patch_size"], r.events["patch_count"] / (STEPS / 2)
    out = []
    for lo, hi in ((1, 10), (10, 100), (100, 1000)):
        edges = np.unique(np.logspace(np.log10(lo), np.log10(hi), 8).astype(int))
        h, _ = np.histogram(s, bins=edges, weights=k)
        dens, mid = h / np.diff(edges), np.sqrt(edges[:-1] * edges[1:])
        ok = dens > 0
        out.append(float(np.polyfit(np.log(mid[ok]), np.log(dens[ok]), 1)[0]) if ok.sum() > 2 else -np.inf)
    return out


def _straight(sl: list[float]) -> bool:
    return max(sl) - min(sl) < 0.2


def test_well_mixed_limit_matches_the_rate_equations() -> None:
    """With every seed dispersed globally (delta = 1) and no facilitation
    (f = 0) the rates depend only on the shares of the three states: the
    shares settle at the equilibrium of the rate equations."""
    for m, b, c, d, r in ((0.1, 0.8, 0.3, 0.05, 0.05), (0.2, 0.8, 0.3, 0.1, 0.1), (0.3, 0.9, 0.5, 0.02, 0.04)):
        run = simulate("PM-377", _G, seed=1, max_steps=600, m=m, b=b, c=c, d=d, r=r,
                       delta=1.0, f=0.0)
        want = analytic.vegetation_well_mixed_equilibrium(m, b, c, d, r)
        assert abs(np.mean(run.series["vegetation cover"][300:]) - want[0]) < 0.01
        assert abs(np.mean(run.series["degraded"][300:]) - want[2]) < 0.01
    run = simulate("PM-377", _G, seed=1, max_steps=2_000, m=0.5, b=0.8, c=0.3, d=0.1, r=0.1, delta=1.0, f=0.0)
    assert analytic.vegetation_well_mixed_equilibrium(0.5, 0.8, 0.3, 0.1, 0.1)[0] == 0.0
    assert run.scalars["desert"]


def test_strong_facilitation_gives_a_power_law() -> None:
    """Fig. 2a and 2d: with strong local facilitation and local seeding the
    patch sizes follow one power law over three decades, with exponent
    gamma = 1.77 and 1.75 in the source."""
    for params, gamma in (({**FIG2_TOP, "f": 0.52, "delta": 0.58}, 1.77), ({**FIG2_BOTTOM, "m": 0.12}, 1.75)):
        sl = _slopes(_run(**params))
        assert _straight(sl)
        assert abs(-float(np.mean(sl)) - gamma) < 0.15


def test_grazing_removes_the_large_patches() -> None:
    """Fig. 2b, c, e, f: weaker local interactions or more grazing (higher
    m) lower the cover and make large patches rarer than the power law, a
    truncated power law."""
    weak = _slopes(_run(**FIG2_TOP, f=0.4, delta=0.7))
    assert weak[2] < weak[1] - 1.5
    covers, tails = [], []
    for m in (0.12, 0.13, 0.15):
        r = _run(**FIG2_BOTTOM, m=m)
        covers.append(r.scalars["mean_cover"])
        tails.append(_slopes(r)[2])
    assert covers[0] > covers[1] > covers[2] > 0.0
    assert tails[0] > tails[1] > tails[2] and tails[2] < -4.0


def test_deviation_appears_just_before_the_desert() -> None:
    """Fig. 3: along increasing aridity (lower b) the patch sizes switch from
    a power law to a truncated one just before the desert; the source finds
    the switch at b = 0.34 for low grazing (m = 0.05) and b = 0.50 for high
    grazing (m = 0.1)."""
    for m, at, below in ((0.05, 0.34, 0.30), (0.1, 0.52, 0.45)):
        assert _straight(_slopes(_run(**FIG3, m=m, b=at)))
        r = _run(**FIG3, m=m, b=below)
        sl = _slopes(r)
        assert sl[2] < sl[1] - 1.5 and r.scalars["mean_cover"] > 0.2
    assert _run(**FIG3, m=0.1, b=0.3).scalars["desert"]
