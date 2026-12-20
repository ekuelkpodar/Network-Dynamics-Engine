"""Closed forms for the over-the-counter search market of PM-478 (D.
Duffie, N. Garleanu and L. H. Pedersen, 'Over-the-Counter Markets',
Econometrica 73 (2005) 1815-1847).

A unit mass of investors holds a supply ``supply`` of an asset that
pays one unit of dividend a unit of time.  An investor is at any
moment of a high intrinsic type, who values the dividend in full, or
of a low one, who pays a holding cost ``cost`` on top; types switch at
the intensities ``up`` and ``down``.  So the four types of investor are
high owners, high non-owners, low owners and low non-owners, and the
gains from trade lie between the last-but-one and the second: a low
owner wants to sell and a high non-owner wants to buy.

Nobody can trade at once.  Two investors with gains from trade meet
each other at the intensity ``investors`` (the source's lambda), and
either meets a marketmaker at the intensity ``dealers`` (its rho).
When they meet they bargain, the seller holding a share ``seller`` of
the bargaining power against another investor and the marketmaker
holding ``dealer`` of it against either.  Marketmakers carry no
inventory: they lay a trade off at once in an interdealer market whose
price is the reservation value of whichever side of the market is
rationed.

Eqs. 3-6 are the flow of the four masses, Eq. A.2 their steady state,
and Eqs. A.6-A.7 the three prices: the inter-investor price, and the
bid and ask a marketmaker quotes.  Each is the Walrasian value
``1/r`` of the dividend less an illiquidity discount.
"""

from __future__ import annotations

import math


def otc_high_share(up: float, down: float) -> float:
    """The share of investors of high intrinsic type, lambda_u/(lambda_u + lambda_d)."""
    total = up + down
    if total <= 0.0:
        raise ValueError("the intrinsic type must change at some intensity")
    return float(up / total)


def otc_flow(masses: tuple[float, float, float, float], investors: float, dealers: float,
             up: float, down: float) -> tuple[float, float, float, float]:
    """Eqs. 3-6, the rate of change of (low owners, high non-owners, high owners, low
    non-owners).

    The trades are the meetings between low owners and high non-owners,
    which happen at twice ``investors`` times the product of the two
    masses because either side may do the finding, plus the meetings
    with marketmakers, which are limited by the short side of the
    market because marketmakers hold no inventory.
    """
    low_owner, high_none, high_owner, low_none = masses
    traded = 2.0 * investors * high_none * low_owner + dealers * min(low_owner, high_none)
    return (float(-traded - up * low_owner + down * high_owner),
            float(-traded + up * low_none - down * high_none),
            float(traded + up * low_owner - down * high_owner),
            float(traded - up * low_none + down * high_none))


def otc_steady_masses(supply: float, investors: float, dealers: float, up: float,
                      down: float) -> tuple[float, float, float, float]:
    """The steady state of Eqs. 3-6, from the quadratic of Eq. A.2.

    The share of low-type investors settles at ``1 - y`` whatever else
    happens, which leaves one quadratic for the mass of low owners;
    its positive root is the steady state, and every other mass
    follows from the two accounting identities.
    """
    if not 0.0 <= supply <= 1.0:
        raise ValueError("the supply is a share of a unit mass of investors")
    share = otc_high_share(up, down)
    linear = 2.0 * investors * (share - supply) + dealers + up + down
    constant = -(down * supply + dealers * max(0.0, supply - share))
    if investors == 0.0:
        low_owner = -constant / linear
    else:
        low_owner = ((-linear + math.sqrt(linear * linear - 8.0 * investors * constant))
                     / (4.0 * investors))
    high_none = share - supply + low_owner
    return (float(low_owner), float(high_none), float(supply - low_owner),
            float(1.0 - share - low_owner))


def otc_reservation_values(low_owner: float, high_none: float, supply: float, rate: float,
                           cost: float, investors: float, dealers: float, up: float,
                           down: float, seller: float, dealer: float) -> tuple[float, float]:
    """Eq. A.7: the reservation values of a low owner and of a high non-owner.

    ``psi_d`` is how fast a low owner expects to be rid of the asset
    and ``psi_u`` how fast a high non-owner expects to get hold of
    one; the marketmakers' term belongs to whichever of them is on the
    short side, because the other side is rationed.
    """
    if rate <= 0.0:
        raise ValueError("the interest rate must be positive")
    share = otc_high_share(up, down)
    short = 1.0 if supply < share else 0.0
    down_rate = (down + 2.0 * investors * low_owner * (1.0 - seller)
                 + (1.0 - short) * dealers * (1.0 - dealer))
    up_rate = up + 2.0 * investors * high_none * seller + short * dealers * (1.0 - dealer)
    total = rate + up_rate + down_rate
    return (float(1.0 / rate - cost / rate * (rate + down_rate) / total),
            float(1.0 / rate - cost / rate * down_rate / total))


def otc_prices(low_owner: float, high_none: float, supply: float, rate: float, cost: float,
               investors: float, dealers: float, up: float, down: float, seller: float,
               dealer: float) -> tuple[float, float, float]:
    """Eqs. 14-16 (Eq. A.6 in general): the bid, the inter-investor price and the ask.

    The interdealer price is the reservation value of the rationed
    side, so the marketmaker's own outside option is that side's
    valuation and the bid-ask spread is what its bargaining power
    takes out of the gains from trade.
    """
    low, high = otc_reservation_values(low_owner, high_none, supply, rate, cost, investors,
                                       dealers, up, down, seller, dealer)
    middle = high if supply < otc_high_share(up, down) else low
    return (float(low * dealer + middle * (1.0 - dealer)),
            float(low * (1.0 - seller) + high * seller),
            float(high * dealer + middle * (1.0 - dealer)))


def otc_steady_prices(supply: float, rate: float, cost: float, investors: float,
                      dealers: float, up: float, down: float, seller: float,
                      dealer: float) -> tuple[float, float, float]:
    """The three prices of Eqs. 14-16 at the steady-state masses."""
    low_owner, high_none = otc_steady_masses(supply, investors, dealers, up, down)[:2]
    return otc_prices(low_owner, high_none, supply, rate, cost, investors, dealers, up, down,
                      seller, dealer)


def otc_spread(supply: float, rate: float, cost: float, investors: float, dealers: float,
               up: float, down: float, seller: float, dealer: float) -> float:
    """The bid-ask spread at the steady state, A - B.

    It is ``dealer`` times the gains from trade, so it closes as
    investors find each other or other marketmakers more easily --
    unless the marketmaker has all the bargaining power, in which case
    easier access to it widens the spread instead.
    """
    bid, _price, ask = otc_steady_prices(supply, rate, cost, investors, dealers, up, down,
                                         seller, dealer)
    return float(ask - bid)


def otc_walrasian(rate: float) -> float:
    """1/r, the price of the asset in a frictionless market."""
    if rate <= 0.0:
        raise ValueError("the interest rate must be positive")
    return float(1.0 / rate)


def otc_allocation(low_owner: float, supply: float, cost: float) -> float:
    """The dividend a unit of time the whole economy loses to the low owners' holding cost."""
    del supply
    return float(low_owner * cost)
