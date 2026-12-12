"""Verification of the kinase signalling cascade (PM-312) against Huang and
Ferrell, 'Ultrasensitivity in the mitogen-activated protein kinase cascade',
PNAS 93, 10078 (1996).  Equation, figure and table numbers are that paper's;
its pages were read as images."""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, simulate
from unde.engines.e4_biology import (
    KINASE_REACTIONS,
    KINASE_SPECIES,
    KINASE_TOTALS,
    kinase_rates,
    kinase_rhs,
    kinase_steady_state,
)

SOURCE_TOTALS = {"KKK_tot": 3.0, "KK_tot": 1200.0, "K_tot": 1200.0, "E2_tot": 0.3, "KKPase_tot": 0.3,
                 "KPase_tot": 120.0}


def _printed_rate_equations(c: dict[str, float], a: np.ndarray, d: np.ndarray, k: np.ndarray) -> dict[str, float]:
    """Eqs. 11-28 as printed, term by term.  a[1]..a[10] etc. are the source's
    a1..a10 (index 0 unused)."""
    return {
        "KKK": -a[1] * c["KKK"] * c["E1"] + d[1] * c["KKK.E1"] + k[2] * c["KKK*.E2"],                      # 11
        "KKK.E1": a[1] * c["KKK"] * c["E1"] - (d[1] + k[1]) * c["KKK.E1"],                                 # 12
        "KKK*": (-a[2] * c["KKK*"] * c["E2"] + d[2] * c["KKK*.E2"] + k[1] * c["KKK.E1"]                    # 13
                 + (k[3] + d[3]) * c["KK.KKK*"] - a[3] * c["KKK*"] * c["KK"]
                 + (k[5] + d[5]) * c["KK-P.KKK*"] - a[5] * c["KK-P"] * c["KKK*"]),
        "KKK*.E2": a[2] * c["KKK*"] * c["E2"] - (d[2] + k[2]) * c["KKK*.E2"],                              # 14
        "KK": -a[3] * c["KK"] * c["KKK*"] + d[3] * c["KK.KKK*"] + k[4] * c["KK-P.KKPase"],                 # 15
        "KK.KKK*": a[3] * c["KK"] * c["KKK*"] - (d[3] + k[3]) * c["KK.KKK*"],                              # 16
        "KK-P": (-a[4] * c["KK-P"] * c["KKPase"] + d[4] * c["KK-P.KKPase"] + k[3] * c["KK.KKK*"]           # 17
                 + k[6] * c["KK-PP.KKPase"] + d[5] * c["KK-P.KKK*"] - a[5] * c["KK-P"] * c["KKK*"]),
        "KK-P.KKPase": a[4] * c["KK-P"] * c["KKPase"] - (d[4] + k[4]) * c["KK-P.KKPase"],                  # 18
        "KK-P.KKK*": a[5] * c["KK-P"] * c["KKK*"] - (d[5] + k[5]) * c["KK-P.KKK*"],                        # 19
        "KK-PP": (k[5] * c["KK-P.KKK*"] - a[6] * c["KK-PP"] * c["KKPase"] + d[6] * c["KK-PP.KKPase"]       # 20
                  - a[7] * c["KK-PP"] * c["K"] + (d[7] + k[7]) * c["K.KK-PP"]
                  + (d[9] + k[9]) * c["K-P.KK-PP"] - a[9] * c["K-P"] * c["KK-PP"]),
        "KK-PP.KKPase": a[6] * c["KK-PP"] * c["KKPase"] - (d[6] + k[6]) * c["KK-PP.KKPase"],               # 21
        "K": -a[7] * c["K"] * c["KK-PP"] + d[7] * c["K.KK-PP"] + k[8] * c["K-P.KPase"],                    # 22
        "K.KK-PP": a[7] * c["K"] * c["KK-PP"] - (d[7] + k[7]) * c["K.KK-PP"],                              # 23
        "K-P": (k[7] * c["K.KK-PP"] - a[8] * c["K-P"] * c["KPase"] + d[8] * c["K-P.KPase"]                 # 24
                - a[9] * c["K-P"] * c["KK-PP"] + d[9] * c["K-P.KK-PP"] + k[10] * c["K-PP.KPase"]),
        "K-P.KPase": a[8] * c["K-P"] * c["KPase"] - (d[8] + k[8]) * c["K-P.KPase"],                        # 25
        "K-P.KK-PP": a[9] * c["K-P"] * c["KK-PP"] - (d[9] + k[9]) * c["K-P.KK-PP"],                        # 26
        "K-PP": -a[10] * c["K-PP"] * c["KPase"] + d[10] * c["K-PP.KPase"] + k[9] * c["K-P.KK-PP"],         # 27
        "K-PP.KPase": a[10] * c["K-PP"] * c["KPase"] - (d[10] + k[10]) * c["K-PP.KPase"],                  # 28
    }


def test_kinase_rate_equations_are_eqs_11_to_28() -> None:
    """The engine builds its rates of change from the list of reactions
    (Eqs. 1-10).  For the 18 species of Eqs. 11-28 they equal the printed
    equations, for random concentrations and ten different sets of rate
    constants; for the four free enzymes, which the source replaces by its
    conservation laws, they are such that the seven totals of Eqs. 29-35 do
    not change."""
    rng = np.random.default_rng(1996)
    index = {name: i for i, name in enumerate(KINASE_SPECIES)}
    assert len(KINASE_SPECIES) == 22 and len(KINASE_REACTIONS) == 10
    for _ in range(20):
        y = rng.uniform(0.0, 5.0, 22)
        a, d, k = (rng.uniform(0.2, 3.0, 10) for _ in range(3))
        ours = kinase_rhs(y, a, d, k)
        printed = _printed_rate_equations(dict(zip(KINASE_SPECIES, y, strict=True)),
                                          *(np.concatenate(([np.nan], v)) for v in (a, d, k)))
        assert len(printed) == 18
        for name, value in printed.items():
            assert ours[index[name]] == pytest.approx(value, rel=1e-12, abs=1e-12), name
        assert set(KINASE_SPECIES) - set(printed) == {"E1", "E2", "KKPase", "KPase"}
        for total, members in KINASE_TOTALS.items():
            assert sum(ours[index[s]] for s in members) == pytest.approx(0.0, abs=1e-11), total
    # the constants are built from Km = (d + k) / a
    a, d, k = kinase_rates([300.0, 60.0] * 5, [1.0, 2.0] * 5, 0.5)
    assert np.allclose((d + k) / a, [300.0, 60.0] * 5) and np.allclose(d, 0.5 * k)


def test_kinase_run_conserves_the_totals() -> None:
    """Eqs. 29-35 (with the complexes of Eq. 29 read as KKK*.KK and KKK*.KK-P):
    the seven totals at the end of a run are those it started with, and the
    run starts with nothing activated."""
    run = simulate("PM-312", max_time=200000.0)
    final = dict(zip(KINASE_SPECIES, run.events["concentration"], strict=True))
    totals = {**SOURCE_TOTALS, "E1_tot": 0.01}
    for total, members in KINASE_TOTALS.items():
        assert sum(final[s] for s in members) == pytest.approx(totals[total], rel=1e-8), total
    assert min(final.values()) >= 0.0
    for name in ("MAPKKK_active", "MAPKK_active", "MAPK_active"):
        assert run.series[name][0] == 0.0
    assert run.series["MAPKKK_active"][-1] == pytest.approx(final["KKK*"] / 3.0, rel=1e-12)
    assert run.series["MAPKK_active"][-1] == pytest.approx(final["KK-PP"] / 1200.0, rel=1e-12)
    assert run.series["MAPK_active"][-1] == pytest.approx(final["K-PP"] / 1200.0, rel=1e-12)
    assert run.scalars["late_change"] < 1e-9  # it has settled


@pytest.mark.parametrize("e1", [1e-4, 0.004, 0.01, 0.3, 30.0])
def test_kinase_steady_state_balances_every_cycle(e1: float) -> None:
    """What a steady state of Eqs. 1-10 must satisfy, checked on the engine's
    result without using its rate equations: every complex holds
    [S][E] / Km of its substrate and enzyme, and in each of the five cycles the
    kinase and the phosphatase turn over equally fast.  The dissociation ratio
    d/k, which the source does not give, does not change the steady state.
    A long run of the model ends in the same state."""
    km = np.array([300.0, 250.0, 400.0, 150.0, 300.0, 500.0, 300.0, 200.0, 350.0, 300.0])
    kcat = np.array([1.0, 0.8, 1.5, 1.0, 2.0, 1.2, 1.0, 0.7, 1.0, 1.3])
    totals = {**SOURCE_TOTALS, "E1_tot": e1}
    y = kinase_steady_state(totals, km, kcat, 1.0)
    c = dict(zip(KINASE_SPECIES, y, strict=True))
    for i, (substrate, enzyme, bound, _product) in enumerate(KINASE_REACTIONS):
        assert c[bound] == pytest.approx(c[substrate] * c[enzyme] / km[i], rel=1e-7), bound
    turnover = [kcat[i] * c[KINASE_REACTIONS[i][2]] for i in range(10)]
    for forward, backward in ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)):
        assert turnover[forward] == pytest.approx(turnover[backward], rel=1e-7)
    for total, members in KINASE_TOTALS.items():
        assert sum(c[s] for s in members) == pytest.approx(totals[total], rel=1e-9), total
    other = kinase_steady_state(totals, km, kcat, 0.1)
    assert np.allclose(other, y, rtol=1e-6, atol=1e-9)
    run = simulate("PM-312", E1_tot=e1, Km=list(km), kcat=list(kcat), max_time=3e6)
    assert np.allclose(run.events["concentration"], y, rtol=1e-6, atol=1e-9)
    shares = analytic.kinase_cascade_response(e1, km, kcat)
    assert shares == pytest.approx((c["KKK*"] / 3.0, c["KK-PP"] / 1200.0, c["K-PP"] / 1200.0), rel=1e-9)


def test_kinase_hill_coefficients_of_figure_2() -> None:
    """Fig. 2B and Results: with the assumed concentrations and all Km = 300 nM
    the three kinases respond with effective Hill coefficients 1.0, 1.7 and
    4.9; the input must rise 13-fold and 2.5-fold to take the second and the
    third from 10% to 90% of their maximal response.  The last kinase is half
    on at a lower input than the second, and the second than the first
    (Fig. 2B).

    For the first kinase the source says 81-fold, the value of an exact
    Michaelis-Menten response; the rate equations give 79.9-fold (n_H = 1.003),
    which is not asserted to the digit."""
    tiers = analytic.kinase_cascade_hill()
    for tier, printed in zip(tiers, (1.0, 1.7, 4.9), strict=True):
        assert abs(tier["hill"] - printed) <= 0.05, (tier, printed)
        assert tier["hill"] == pytest.approx(math.log(81) / math.log(tier["EC90"] / tier["EC10"]))
    assert abs(tiers[1]["EC90"] / tiers[1]["EC10"] - 13.0) <= 0.5
    assert abs(tiers[2]["EC90"] / tiers[2]["EC10"] - 2.5) <= 0.05
    assert tiers[2]["EC50"] < tiers[1]["EC50"] < tiers[0]["EC50"]
    # the levels are what the model itself gives at those inputs
    for j, tier in enumerate(tiers):
        for share, name in ((0.1, "EC10"), (0.5, "EC50"), (0.9, "EC90")):
            assert analytic.kinase_cascade_response(tier[name])[j] == pytest.approx(share * tier["maximum"], rel=1e-6)


# Table 1: ranges of the effective Hill coefficients (MAPKKK, MAPKK, MAPK) when
# one concentration is varied 25-fold; the two ends of each range of
# concentrations, in nM, with the coefficients printed for that end.
TABLE_1 = [
    ("KKK_tot", 0.6, (0.9, 1.6, 3.8)), ("KKK_tot", 15.0, (1.0, 1.7, 5.1)),
    ("KK_tot", 240.0, (1.0, 1.4, 2.4)), ("KK_tot", 6000.0, (1.0, 1.9, 9.1)),
    ("K_tot", 240.0, (1.0, 1.7, 3.8)), ("K_tot", 6000.0, (1.0, 1.7, 5.1)),
]


@pytest.mark.parametrize(("name", "value", "printed"), TABLE_1, ids=[f"{n}={v:g}" for n, v, _ in TABLE_1])
def test_kinase_hill_coefficients_of_table_1(name: str, value: float, printed: tuple[float, float, float]) -> None:
    """Table 1, rows MAPKKK, MAPKK and MAPK: the ends of the printed ranges of
    Hill coefficients are the coefficients at the ends of the ranges of
    concentration, to the printed digit.  The row for the concentration of
    MAPKK holds the paper's most striking number: at 6 µM MAPKK the last
    kinase responds with a Hill coefficient of 9.1."""
    tiers = analytic.kinase_cascade_hill(**{name: value})
    for tier, expected in zip(tiers, printed, strict=True):
        assert abs(tier["hill"] - expected) <= 0.05, (name, value, [t["hill"] for t in tiers])


# Table 2: the same when the Km of one reaction is varied from 60 to 1500 nM.
# Rows 4 (MAPKK-P -> MAPKK) and 9 (MAPK-P -> MAPK-PP).
TABLE_2 = [
    (4, 60.0, (1.0, 1.9, 6.7)), (4, 1500.0, (1.0, 1.5, 3.6)),
    (9, 60.0, (1.0, 1.7, 6.1)), (9, 1500.0, (1.0, 1.7, 3.4)),
]


@pytest.mark.parametrize(("reaction", "value", "printed"), TABLE_2, ids=[f"Km{n}={v:g}" for n, v, _ in TABLE_2])
def test_kinase_hill_coefficients_of_table_2(reaction: int, value: float,
                                             printed: tuple[float, float, float]) -> None:
    """Table 2, rows 4 and 9: the ends of the printed ranges of Hill
    coefficients are the coefficients at Km = 60 nM and 1500 nM of that one
    reaction, to the printed digit."""
    km = [300.0] * 10
    km[reaction - 1] = value
    tiers = analytic.kinase_cascade_hill(Km=km)
    for tier, expected in zip(tiers, printed, strict=True):
        assert abs(tier["hill"] - expected) <= 0.05, (reaction, value, [t["hill"] for t in tiers])
