"""PM-478, the over-the-counter search market.

Checked against D. Duffie, N. Garleanu and L. H. Pedersen,
'Over-the-Counter Markets', Econometrica 73 (2005) 1815-1847: the mass
dynamics of Eqs. 3-6 with the steady state of Eq. A.2, the prices of
Theorem 2 and Eqs. A.6-A.7, the numerical example of Fig. 1 and the
limits of Section 4.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from unde import simulate
from unde.analytic_otc import (
    otc_allocation,
    otc_flow,
    otc_high_share,
    otc_prices,
    otc_reservation_values,
    otc_spread,
    otc_steady_masses,
    otc_steady_prices,
    otc_walrasian,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-478")

# the parameters of the source's Fig. 1; the holding cost is not printed there
S, R, DELTA, LAM, Q = 0.8, 0.05, 1.0, 26.0, 0.5
UP, DOWN = 1.0, 0.1


def test_the_steady_masses_solve_the_flow_equations() -> None:
    """Eq. A.2 against Eqs. 3-6, on both sides of the source's Condition 1."""
    assert abs(otc_high_share(UP, DOWN) - 1.0 / 1.1) < 1e-12
    for supply in (0.2, S, 0.95):                      # 0.95 is above the high-type share
        masses = otc_steady_masses(supply, LAM, 10.0, UP, DOWN)
        assert abs(sum(masses) - 1.0) < 1e-12                        # Eq. 1
        assert abs(masses[0] + masses[2] - supply) < 1e-12           # Eq. 2
        assert abs(masses[0] + masses[3] - DOWN / (UP + DOWN)) < 1e-12
        assert all(x >= 0.0 for x in masses)
        assert max(abs(x) for x in otc_flow(masses, LAM, 10.0, UP, DOWN)) < 1e-12
    # with no search at all the low owners are only drained by the intrinsic-type changes
    stuck = otc_steady_masses(S, 0.0, 0.0, UP, DOWN)
    assert abs(stuck[0] - S * DOWN / (UP + DOWN)) < 1e-12
    # easier search in either form leaves fewer of the assets in the wrong hands
    assert (otc_steady_masses(S, LAM, 0.0, UP, DOWN)[0]
            > otc_steady_masses(S, LAM, 10.0, UP, DOWN)[0]
            > otc_steady_masses(S, LAM, 1000.0, UP, DOWN)[0])


def test_the_run_settles_on_that_steady_state_from_a_bad_allocation() -> None:
    """Proposition 1: from any admissible start the masses converge to the steady state."""
    run = simulate(M, None, {}, seed=1, max_steps=60)
    s = run.scalars
    assert s["settled"] is True
    assert abs(s["low_owners"] - s["steady_low_owners"]) < 1e-9
    low = np.asarray(run.series["low owners"])
    assert abs(low[0] - DOWN / (UP + DOWN)) < 1e-12          # every low type starts holding
    assert low[0] > 10.0 * s["steady_low_owners"]
    assert np.all(np.diff(low) <= 0.0)                       # and the market works it down
    assert np.all(np.diff(low[:10]) < 0.0)
    # the price rises as the allocation improves, and the holding cost falls with it
    price = np.asarray(run.series["inter-investor price"])
    assert np.all(np.diff(price) >= 0.0)
    assert np.all(np.diff(price[:10]) > 0.0)
    assert price[0] < 16.0 < price[-1] < s["walrasian"]
    assert abs(s["holding_cost"] - otc_allocation(s["low_owners"], S, DELTA)) < 1e-12
    # the four masses keep their identities all the way
    total = sum(np.asarray(run.series[k]) for k in ("low owners", "high non-owners",
                                                    "high owners", "low non-owners"))
    assert np.max(np.abs(total - 1.0)) < 1e-12


def test_the_prices_reproduce_the_numerical_example() -> None:
    """Fig. 1, both panels, at the ends of the range of dealer intensities it plots."""
    assert otc_walrasian(R) == 20.0
    low = otc_steady_prices(S, R, DELTA, LAM, 1.0, UP, DOWN, Q, 0.8)
    assert abs(low[0] - 18.3308) < 1e-3
    assert abs(low[1] - 18.3948) < 1e-3
    assert abs(low[2] - 18.5014) < 1e-3
    high = otc_steady_prices(S, R, DELTA, LAM, 1000.0, UP, DOWN, Q, 0.8)
    assert all(abs(x - 20.0) < 0.02 for x in high)           # 'the prices increase to 1/r'
    assert high[2] - high[0] < 0.005                         # 'the bid-ask spread decreases
    #                                                          to zero'
    # the monopolistic panel: the spread widens and the prices stay away from 1/r
    for intensity, spread in ((1.0, 0.2228), (10.0, 0.2364), (1000.0, 0.2506)):
        assert abs(otc_spread(S, R, DELTA, LAM, intensity, UP, DOWN, Q, 1.0) - spread) < 1e-3
    assert all(x < 19.5 for x in otc_steady_prices(S, R, DELTA, LAM, 1000.0, UP, DOWN, Q,
                                                   1.0))
    # the bid is below the inter-investor price, which is below the ask, everywhere
    run = simulate(M, None, {}, seed=1, max_steps=5)
    node = run.node
    assert np.all(np.asarray(node["bid"]) < np.asarray(node["inter-investor price"]))
    assert np.all(np.asarray(node["inter-investor price"]) < np.asarray(node["ask"]))
    assert np.all(np.diff(np.asarray(node["inter-investor price"])) > 0.0)


def test_easier_search_closes_the_spread_unless_the_dealer_has_all_the_power() -> None:
    """Section 2: the spread falls in lambda, and in rho only while z < 1."""
    competing = [otc_spread(S, R, DELTA, LAM, x, UP, DOWN, Q, 0.8)
                 for x in (1.0, 10.0, 100.0, 1000.0)]
    assert all(b < a for a, b in pairwise(competing))
    monopoly = [otc_spread(S, R, DELTA, LAM, x, UP, DOWN, Q, 1.0)
                for x in (1.0, 10.0, 100.0, 1000.0)]
    assert all(b > a for a, b in pairwise(monopoly))
    direct = [otc_spread(S, R, DELTA, x, 10.0, UP, DOWN, Q, 0.8)
              for x in (1.0, 26.0, 260.0)]
    assert all(b < a for a, b in pairwise(direct))
    # and the spread is the marketmaker's share of the gains from trade
    masses = otc_steady_masses(S, LAM, 10.0, UP, DOWN)
    values = otc_reservation_values(masses[0], masses[1], S, R, DELTA, LAM, 10.0, UP, DOWN,
                                    Q, 0.8)
    assert values[0] < values[1]                             # 'note also that dV_l < dV_h'
    assert abs(otc_spread(S, R, DELTA, LAM, 10.0, UP, DOWN, Q, 0.8)
               - 0.8 * (values[1] - values[0])) < 1e-12
    # every price is linear in the holding cost, so the shape of Fig. 1 does not need it
    doubled = otc_steady_prices(S, R, DELTA * 2.0, LAM, 10.0, UP, DOWN, Q, 0.8)
    single = otc_steady_prices(S, R, DELTA, LAM, 10.0, UP, DOWN, Q, 0.8)
    assert all(abs((20.0 - d) - 2.0 * (20.0 - o)) < 1e-9
               for d, o in zip(doubled, single, strict=True))


def test_the_price_goes_to_its_frictionless_value_as_search_gets_fast() -> None:
    """Section 4: both kinds of search, taken far enough, give the Walrasian outcome."""
    fast = otc_steady_prices(S, R, DELTA, 1e6, 10.0, UP, DOWN, Q, 0.8)
    assert all(abs(x - 20.0) < 1e-3 for x in fast)
    dealt = otc_steady_prices(S, R, DELTA, LAM, 1e6, UP, DOWN, Q, 0.8)
    assert all(abs(x - 20.0) < 1e-3 for x in dealt)
    # with a monopolistic marketmaker only investor search gets there
    assert abs(otc_steady_prices(S, R, DELTA, 1e6, 10.0, UP, DOWN, Q, 1.0)[1] - 20.0) < 1e-3
    assert otc_steady_prices(S, R, DELTA, LAM, 1e6, UP, DOWN, Q, 1.0)[1] < 19.5
    run = simulate(M, None, {"investors": 1e5, "dealers": 1e5}, seed=1, max_steps=20).scalars
    assert run["illiquidity_discount"] < 1e-3
    assert run["steady_low_owners"] < 1e-5                   # and the allocation is efficient


def test_without_marketmakers_the_investors_have_to_find_each_other() -> None:
    """The source's own special case of an over-the-counter market with rho = 0."""
    bare = simulate(M, None, {}, seed=1, max_steps=60, variant="no_marketmakers").scalars
    served = simulate(M, None, {}, seed=1, max_steps=60).scalars
    assert bare["settled"] is True
    assert bare["low_owners"] > 2.0 * served["low_owners"]   # worse allocation
    assert bare["price"] < served["price"]                   # and a lower price
    assert bare["trades"] < served["trades"]
    masses = otc_steady_masses(S, LAM, 0.0, UP, DOWN)
    assert abs(bare["low_owners"] - masses[0]) < 1e-9
    assert abs(bare["trades"] - 2.0 * LAM * masses[0] * masses[1]) < 1e-9
    # the monopolistic case trades as much as the competitive one but takes more of the gains
    tough = simulate(M, None, {}, seed=1, max_steps=60, variant="monopolistic").scalars
    assert abs(tough["trades"] - served["trades"]) < 1e-9
    assert tough["spread"] > served["spread"]
    assert tough["price"] < served["price"]
    assert abs(otc_prices(served["low_owners"], served["high_non_owners"], S, R, DELTA, LAM,
                          10.0, UP, DOWN, Q, 0.8)[1] - served["price"]) < 1e-12
