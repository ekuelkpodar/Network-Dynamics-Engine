"""PM-422, the core-periphery model.

Checked against P. Krugman, 'Increasing Returns and Economic
Geography', Journal of Political Economy 99 (1991) 483-499.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_core_periphery import (
    core_periphery_concentration_holds,
    core_periphery_defection_index,
    core_periphery_defection_sales,
    core_periphery_defection_slope,
    core_periphery_incomes,
    core_periphery_price_index,
    core_periphery_real_wage,
    core_periphery_real_wages,
    core_periphery_spending_ratios,
    core_periphery_sustain_point,
    core_periphery_wages,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-422")

MU, SIGMA = 0.3, 4.0                    # the parameters of the source's Fig. 1


def test_the_short_run_is_symmetric_when_the_workers_are_split_evenly() -> None:
    """Section III: 'By inspection, one can see that if L_1 = L_2, w_1 = w_2.'"""
    for transport in (0.4, 0.5, 0.75, 0.95):
        first, second = core_periphery_wages(0.5, MU, SIGMA, transport)
        assert abs(first - second) < 1e-9
        one, two = core_periphery_real_wages(0.5, MU, SIGMA, transport)
        assert abs(one - two) < 1e-9
        # and the two price indices are equal too
        index_one = core_periphery_price_index(0.5, first, second, SIGMA, transport, 1)
        index_two = core_periphery_price_index(0.5, first, second, SIGMA, transport, 2)
        assert abs(index_one - index_two) < 1e-12
    # with no transport cost at all the two regions are one market: the price index does not
    # depend on where the goods were made
    whole = core_periphery_price_index(0.8, 1.0, 1.0, SIGMA, 1.0, 1)
    assert abs(whole - core_periphery_price_index(0.2, 1.0, 1.0, SIGMA, 1.0, 1)) < 1e-12
    # Eqs. 11-12: the local share of spending rises with the number of local firms
    local, imported = core_periphery_spending_ratios(0.7, 1.0, 1.0, SIGMA, 0.75)
    assert local > imported > 0.0
    assert abs(local / imported - 0.75 ** (-2.0 * (SIGMA - 1.0))) < 1e-9
    # Eqs. 15-16: income is the peasants plus the workers' wage bill
    income_one, income_two = core_periphery_incomes(0.7, 1.1, 0.9, MU)
    assert abs(income_one - ((1.0 - MU) / 2.0 + 1.1 * MU * 0.7)) < 1e-12
    assert abs(income_two - ((1.0 - MU) / 2.0 + 0.9 * MU * 0.3)) < 1e-12
    assert abs(core_periphery_real_wage(1.2, 2.0, MU) - 1.2 * 2.0**-MU) < 1e-12


def test_the_relative_real_wage_reproduces_figure_one() -> None:
    """Fig. 1: with sigma = 4 and mu = 0.3, the relative real wage falls with the share of
    workers when tau = 0.5 and rises when tau = 0.75."""
    shares = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    costly = np.array([np.divide(*core_periphery_real_wages(float(f), MU, SIGMA, 0.5))
                       for f in shares])
    cheap = np.array([np.divide(*core_periphery_real_wages(float(f), MU, SIGMA, 0.75))
                      for f in shares])
    assert float(np.diff(costly).max()) < 0.0        # falls all the way
    assert float(np.diff(cheap).min()) > 0.0         # rises all the way
    assert abs(costly[2] - 1.0) < 1e-9 and abs(cheap[2] - 1.0) < 1e-9
    # the figure's axis runs from about 0.92 to 1.12, and both curves sit inside it
    assert 1.05 < costly[0] < 1.12 and 0.92 < costly[-1] < 0.96
    assert 0.94 < cheap[0] < 0.97 and 1.04 < cheap[-1] < 1.08
    # the engine reports the same curve
    run = simulate(M, None, {}, seed=1, max_steps=2)
    curve = np.asarray(run.node["real_wage_ratio"])
    assert float(np.diff(curve).min()) > 0.0
    assert abs(float(curve[len(curve) // 2]) - 1.0) < 1e-6


def test_high_transport_costs_bring_the_regions_together() -> None:
    """When shipping eats a quarter of a cargo, competition for the local peasants wins and
    the manufacturing spreads out evenly."""
    run = simulate(M, None, {"transport": 0.5}, seed=1)
    share = np.asarray(run.series["share of workers in region one"])
    assert share[0] > 0.5                              # it starts tipped towards region one
    assert run.scalars["even"] is True
    assert abs(float(share[-1]) - 0.5) < 0.005
    assert run.scalars["wage_gap_slope"] < 0.0         # the real wage gap closes with the share
    assert run.scalars["concentration_holds"] is False
    # the price index still favours the bigger region: it is the nominal wage that turns
    nudged = simulate(M, None, {"transport": 0.5, "start": 0.8}, seed=1, max_steps=2)
    assert float(np.asarray(nudged.series["price index ratio"])[0]) < 1.0
    assert float(np.asarray(nudged.series["nominal wage ratio"])[0]) < 1.0


def test_low_transport_costs_pull_a_core_away_from_a_periphery() -> None:
    """When only a tenth of a cargo is lost, the home market and the price index win and all
    the manufacturing ends up in one region."""
    run = simulate(M, None, {}, seed=1)
    share = np.asarray(run.series["share of workers in region one"])
    assert run.scalars["concentrated"] is True
    assert float(share[-1]) > 0.99
    assert float(np.diff(share).min()) >= 0.0          # it only ever moves one way
    assert run.scalars["wage_gap_slope"] > 0.0
    # the other region is the periphery: it keeps its peasants and loses its factories, so
    # the incomes stand at the (1 + mu) to (1 - mu) of Eq. 21
    assert abs(float(np.asarray(run.series["income ratio"])[-1])
               - (1.0 + MU) / (1.0 - MU)) < 0.01
    # tipped the other way it goes the other way, which is the source's point that the choice
    # of core is arbitrary
    other = simulate(M, None, {"start": 0.48}, seed=1)
    assert float(np.asarray(other.series["share of workers in region one"])[-1]) < 0.01
    # chasing the money wage alone is not enough: the price-index effect is part of the pull
    nominal = simulate(M, None, {}, seed=1, variant="nominal_wages")
    assert nominal.scalars["share"] < run.scalars["share"]


def test_the_defecting_firm_decides_whether_a_core_can_hold() -> None:
    """Section IV: a region holding all of manufacturing keeps it when v of Eq. 26 is below
    one, which is a question about the three parameters and nothing else."""
    assert core_periphery_defection_index(MU, SIGMA, 0.75) < 1.0
    assert core_periphery_defection_index(MU, SIGMA, 0.5) > 1.0
    # Eq. 26 is Eq. 25 divided by the wage the defector must pay, tau^-mu
    sales = core_periphery_defection_sales(MU, SIGMA, 0.6)
    assert abs(core_periphery_defection_index(MU, SIGMA, 0.6) - sales * 0.6**MU) < 1e-12
    # Eq. 27: a larger share spent on manufactures always makes defecting harder
    for transport in (0.3, 0.5, 0.75, 0.9):
        assert core_periphery_defection_slope(MU, SIGMA, transport) < 0.0
        step = 1e-6
        numeric = (core_periphery_defection_index(MU + step, SIGMA, transport)
                   - core_periphery_defection_index(MU - step, SIGMA, transport)) / (2 * step)
        assert abs(numeric - core_periphery_defection_slope(MU, SIGMA, transport)) < 1e-5
    # the boundary found by bisection is where v passes one, and it agrees with the run
    point = core_periphery_sustain_point(MU, SIGMA)
    assert abs(core_periphery_defection_index(MU, SIGMA, point) - 1.0) < 1e-6
    assert 0.5 < point < 0.75
    assert core_periphery_concentration_holds(MU, SIGMA, point + 0.01)
    assert not core_periphery_concentration_holds(MU, SIGMA, point - 0.01)
    run = simulate(M, None, {}, seed=1, max_steps=2)
    assert abs(run.scalars["sustain_point"] - point) < 1e-6
    # a bigger manufacturing share makes a core easier to hold, which is the forward linkage
    assert core_periphery_sustain_point(0.5, SIGMA) < point
