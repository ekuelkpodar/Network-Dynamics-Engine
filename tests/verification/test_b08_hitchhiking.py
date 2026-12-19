"""Verification of PM-542, the hitch-hiking effect of a favourable gene
(Maynard Smith and Haigh, Genetics Research 23, 1974)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from unde import simulate
from unde.analytic_hitchhiking import (
    hitchhiking_equivalent_length,
    hitchhiking_p,
    hitchhiking_q_approx,
    hitchhiking_q_infinity,
    hitchhiking_q_minus_r,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-542")

# Table 1: N, s, c, (c/s) log N, exact Q_inf / R0
TABLE_1 = [
    (1e2, 0.01, 3e-5, 0.0138, 0.0138), (1e2, 0.1, 3e-4, 0.0138, 0.0142),
    (1e6, 0.01, 1e-5, 0.0138, 0.0138), (1e6, 0.1, 1e-4, 0.0138, 0.0143),
    (1e2, 0.01, 6e-5, 0.0276, 0.0273), (1e2, 0.1, 6e-4, 0.0276, 0.0282),
    (1e6, 0.01, 2e-5, 0.0276, 0.0274), (1e6, 0.1, 2e-4, 0.0276, 0.0285),
    (1e2, 0.01, 1.5e-4, 0.0691, 0.0667), (1e2, 0.1, 1.5e-3, 0.0691, 0.0689),
    (1e6, 0.01, 5e-5, 0.0691, 0.0670), (1e6, 0.1, 5e-4, 0.0691, 0.0697),
    (1e2, 0.01, 3e-4, 0.1382, 0.1283), (1e2, 0.1, 3e-3, 0.1382, 0.1325),
    (1e6, 0.01, 1e-4, 0.1382, 0.1295), (1e6, 0.1, 1e-3, 0.1382, 0.1344),
    (1e2, 0.01, 6e-4, 0.2763, 0.2379), (1e2, 0.1, 6e-3, 0.2763, 0.2454),
    (1e6, 0.01, 2e-4, 0.2763, 0.2419), (1e6, 0.1, 2e-3, 0.2763, 0.2506),
    (1e2, 0.01, 1.5e-3, 0.6908, 0.4822), (1e2, 0.1, 1.5e-2, 0.6908, 0.4951),
    (1e6, 0.01, 5e-4, 0.6908, 0.4984), (1e6, 0.1, 5e-3, 0.6908, 0.5130),
]


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(variant: str | None = None, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=0, max_steps=60_000, variant=variant)


def test_haploid_map_matches_eqs_5_and_6() -> None:
    r = _run(s=0.1, c=1e-3, p0=1e-3, r0=0.5)
    p = np.asarray(r.series["favourable allele B"])
    q = np.asarray(r.series["A among B chromosomes"])
    rr = np.asarray(r.series["A among b chromosomes"])
    assert q[0] == 0.0 and rr[0] == 0.5  # the new B chromosome carries a
    for n in (0, 1, 5, 50, len(p) - 1):
        assert abs(p[n] - hitchhiking_p(n, 0.1, 1e-3)) < 1e-12
        assert abs((q[n] - rr[n]) - hitchhiking_q_minus_r(n, 1e-3, 0.5)) < 1e-12
    assert r.stop_reason == "absorbed" and p[-1] >= 1 - 1e-3
    # A is pushed out of the population: its overall frequency falls from R0 towards Q_inf.
    a = np.asarray(r.series["neutral allele A"])
    assert a[-1] < 0.08 * a[0]
    assert np.all(np.diff(a) <= 1e-15)


def test_table_1() -> None:
    for n, s, c, _approx, exact in TABLE_1:
        got = hitchhiking_q_infinity(c, s, 1.0 / n)
        assert abs(got - exact) < 5e-5, (n, s, c, got, exact)
    # the engine's own run reaches the same place as the closed form (Eq. 8)
    for n, s, c in ((1e2, 0.01, 3e-4), (1e6, 0.1, 1e-3), (1e6, 0.01, 2e-4)):
        got = _run(s=s, c=c, p0=1.0 / n, r0=1.0).scalars["q_over_r0"]
        # the run stops at p = 1 - p0, a touch short of the sum over every generation of Eq. 8
        assert abs(got - hitchhiking_q_infinity(c, s, 1.0 / n)) < 3e-3 * got


def test_approximation_eq_14() -> None:
    # The source: Eq. 14 is good while Q_inf / R0 is below 0.1 and overestimates it badly at 0.5.
    for n, s, c, approx, exact in TABLE_1:
        got = hitchhiking_q_approx(c, s, 1.0 / n)
        assert abs(got - approx) < 5e-5
        if exact < 0.1:
            assert abs(got - exact) < 0.08 * exact
        if exact > 0.45:
            assert got > 1.3 * exact


def test_closer_linkage_loses_more_variation() -> None:
    # Fig. 1: Q_inf / R0 rises with c, from 0 at complete linkage towards R0.
    ratios = [_run(s=0.02, c=c, p0=1e-4, r0=1.0).scalars["q_over_r0"] for c in (0.0, 1e-4, 1e-3, 5e-3, 2e-2)]
    assert ratios[0] == 0.0
    assert all(b > a for a, b in itertools.pairwise(ratios))
    assert ratios[-1] < 1.0
    # heterozygosity at the neutral locus is lost where linkage is tight (Fig. 2)
    tight = _run(s=0.02, c=1e-5, p0=1e-4).scalars["final_heterozygosity"]
    loose = _run(s=0.02, c=2e-2, p0=1e-4).scalars["final_heterozygosity"]
    assert tight < 0.05 < loose < 0.5


def test_dominance_changes_the_effect() -> None:
    # Eqs. 22-25: the effect is far weaker for a recessive favourable allele, which sweeps slowly, and
    # is of size (c/s) log(1/p0) up to a factor of about 2 for other dominances.
    kw: dict[str, float] = {"s": 0.5, "p0": 1e-3, "c": 1e-3, "r0": 1.0}
    out = {h: _run("diploid", h=h, **kw) for h in (0.0, 0.25, 0.5, 0.75, 1.0)}
    assert all(r.stop_reason == "absorbed" for r in out.values())
    assert out[0.0].scalars["q_over_r0"] > 0.8  # recombination has time to restore A
    assert out[0.0].scalars["generations"] > 10 * out[0.5].scalars["generations"]
    band = hitchhiking_q_approx(kw["c"], kw["s"], kw["p0"])
    for h in (0.25, 0.5, 0.75, 1.0):
        assert band < out[h].scalars["q_over_r0"] < 4 * band
    # additive diploid and haploid agree once s is read per allele
    dip = _run("diploid", h=0.5, **kw).scalars["q_over_r0"]
    hap = _run(None, **{**kw, "s": kw["s"] / 2}).scalars["q_over_r0"]
    assert abs(dip - hap) < 0.05 * hap


def test_equivalent_length_of_chromosome() -> None:
    # Eq. 29 and the source's worked case: s = 0.1 and p0 = 10^-6 give 0.48 map units.
    assert abs(hitchhiking_equivalent_length(0.1, 1e-6) - 0.48) < 0.005
    assert hitchhiking_equivalent_length(0.2, 1e-6) == 2 * hitchhiking_equivalent_length(0.1, 1e-6)
    assert hitchhiking_equivalent_length(0.1, 1e-8) < hitchhiking_equivalent_length(0.1, 1e-6)
    assert abs(hitchhiking_equivalent_length(0.1, 1e-6) - 200 * 0.1 / (3 * math.log(1e6))) < 1e-12
