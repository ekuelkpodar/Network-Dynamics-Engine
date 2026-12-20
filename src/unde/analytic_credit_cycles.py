"""Closed forms for the credit-cycle model of PM-452 (N. Kiyotaki and
J. Moore, 'Credit Cycles', Journal of Political Economy 105 (1997)
211-248).

Two kinds of firm use the same fixed stock of land.  The farmers are
more productive but cannot be made to work, so nobody will lend them
more than the value of the land they put up as collateral; the
gatherers face diminishing returns but can borrow freely.  Land is
therefore priced by the gatherers, at the discounted stream of its
user cost

    u_t = q_t - q_{t+1} / R = u(K_t),                        (Eq. 12)

which is what the farmers must find as a down payment.  A shock to
productivity moves the farmers' net worth, which moves how much land
they can hold, which moves the user cost and so the land price, which
moves their net worth again: the loop is the model.

With durable trees (``trees``, the source's phi) and only a fraction
``investing`` (its pi) of the farmers able to invest in any period,
the aggregate system is Eqs. 12, 23 and 24, whose steady state is Eq.
25.  Near that steady state the land price lies on a two-dimensional
stable manifold (Eq. 26), the system turns into the predator-prey
pair of Eq. 28, and it decays at the rate of Eq. 27 while oscillating.
The impact of a one-off shock follows from Eqs. 29-30; Section II's
simpler model, with no trees and every farmer investing, has the
impacts of Eqs. 17-18 and no cycle at all.

Every function here takes the parameters as plain numbers, the user
cost being the source's linear ``u(K) = K - nu`` of the numerical
example, so that ``elasticity``, the elasticity of the residual supply
of land to the farmers, fixes the steady-state landholding at
``u* / elasticity`` (footnote 14).
"""

from __future__ import annotations

import math


def credit_cycles_user_cost(interest: float, durability: float, investing: float,
                            productivity: float, trees: float) -> float:
    """u* of Eq. 25a, the steady-state user cost of a unit of land."""
    choke = (1.0 - durability) * (1.0 - interest + investing * interest)
    bottom = durability * investing + choke
    if bottom <= 0.0:
        raise ValueError("the steady state of Eq. 25a is not defined for these parameters")
    return float((investing * productivity - choke * trees) / bottom)


def credit_cycles_steady_state(interest: float, durability: float, investing: float,
                               productivity: float, trees: float,
                               elasticity: float) -> dict[str, float]:
    """The steady state of Eq. 25: user cost, land price, landholding, intercept and debt.

    ``nu`` is the intercept of the source's ``u(K) = K - nu``, fixed
    by the requirement that the elasticity of the residual supply of
    land to the farmers be ``elasticity`` at the steady state
    (footnote 14 reads that elasticity as ``u* / K*`` for this ``u``).
    """
    if interest <= 1.0:
        raise ValueError("the gross interest rate must exceed one")
    if elasticity <= 0.0:
        raise ValueError("the residual supply of land must slope upwards")
    cost = credit_cycles_user_cost(interest, durability, investing, productivity, trees)
    if cost <= 0.0:
        raise ValueError("the steady-state user cost must be positive")
    land = cost / elasticity
    return {
        "user_cost": cost,
        "price": float(interest * cost / (interest - 1.0)),
        "land": float(land),
        "intercept": float(land - cost),
        "debt": float((productivity - trees * (1.0 - durability)) * land / (interest - 1.0)),
    }


def credit_cycles_next_period(land: float, debt: float, price: float, productivity: float,
                              interest: float, durability: float, investing: float,
                              trees: float, intercept: float) -> tuple[float, float, float]:
    """One period of Eqs. 12, 23 and 24: (K_t, B_t, q_{t+1}) from (K_{t-1}, B_{t-1}, q_t).

    Eq. 23 divides the investing farmers' net worth by the down
    payment ``trees + q_t - q_{t+1}/R``, and Eq. 12 turns that down
    payment into ``trees + u(K_t)``, so the two together are a
    quadratic in ``K_t``; its positive root is taken.  Eq. 24 is then
    the flow of funds, and Eq. 12 run forwards gives the next price.
    """
    worth = (productivity + price + durability * trees) * land - interest * debt
    held = (1.0 - investing) * durability * land
    gap = trees - intercept
    # K^2 + K (gap - held) - held * gap - investing * worth = 0
    linear = gap - held
    constant = -held * gap - investing * worth
    disc = linear * linear - 4.0 * constant
    if disc < 0.0:
        raise ValueError("no non-negative landholding clears the land market this period")
    nxt = 0.5 * (-linear + math.sqrt(disc))
    cost = nxt - intercept
    return (float(nxt),
            float(interest * debt + price * (nxt - land)
                  + trees * (nxt - durability * land) - productivity * land),
            float(interest * (price - cost)))


def credit_cycles_theta(user_cost: float, trees: float) -> float:
    """theta of Section III, the user cost as a share of the whole down payment."""
    return float(user_cost / (trees + user_cost))


def credit_cycles_decay_rate(interest: float, durability: float, investing: float,
                             elasticity: float, theta: float) -> float:
    """The decay rate of Eq. 27, how much of a deviation is shed each period."""
    carry = durability * interest * (1.0 - investing)
    choke = 1.0 + theta * (1.0 - durability + durability * investing) / elasticity
    return float(1.0 - math.sqrt(carry / choke))


def credit_cycles_stability_bounds(interest: float, durability: float, investing: float,
                                   theta: float) -> tuple[float, float]:
    """The bounds eta_2 < eta < eta_1 of Section III for a damped oscillation.

    Outside them the two stable eigenvalues are real and the system
    returns to the steady state without cycling.
    """
    first = durability * durability * investing
    inner = first + durability * (1.0 - durability) * (1.0 - interest + investing * interest)
    outer = first - (1.0 - durability) ** 2
    if inner < 0.0 or outer < 0.0:
        raise ValueError("the bounds of Section III are not real for these parameters")
    rest = 1.0 - durability * interest * (1.0 - investing)
    scale = interest * (1.0 - investing) * theta
    upper = scale * ((math.sqrt(inner) + math.sqrt(outer)) / rest) ** 2
    lower = scale * ((math.sqrt(inner) - math.sqrt(outer)) / rest) ** 2
    return (float(lower), float(upper))


def credit_cycles_manifold(price: float, land: float, debt: float, user_cost: float,
                           trees: float, durability: float, investing: float,
                           elasticity: float) -> tuple[float, float]:
    """mu_K and mu_B of footnote 25, the slopes of the stable manifold of Eq. 26."""
    bottom = elasticity * (1.0 - durability + durability * investing) * (trees + user_cost)
    return (float(investing * (trees + price) / bottom),
            float(investing * debt / (bottom * land)))


def credit_cycles_price_impact(interest: float, durability: float, investing: float,
                               productivity: float, trees: float, elasticity: float,
                               shock: float) -> float:
    """The land price's impact response of Eq. 29, as a proportional deviation."""
    top = durability * investing + (1.0 - durability) * (1.0 - interest + investing * interest)
    spread = 1.0 - durability + durability * investing
    return float(top / (elasticity * spread) * productivity
                 / (productivity + durability * trees) * shock)


def credit_cycles_land_impact(interest: float, durability: float, investing: float,
                              productivity: float, trees: float, elasticity: float,
                              theta: float, shock: float) -> float:
    """The farmers' landholding at impact, Eq. 30, as a proportional deviation."""
    spread = 1.0 - durability + durability * investing
    leverage = 1.0 + (interest / (interest - 1.0)) * (investing / spread) * theta / elasticity
    top = durability * investing + (1.0 - durability) * (1.0 - interest + investing * interest)
    return float(leverage / (1.0 + theta * spread / elasticity) * top * productivity
                 / (productivity + durability * trees) * shock)


def credit_cycles_basic_impacts(interest: float, elasticity: float,
                                shock: float) -> tuple[float, float]:
    """Eqs. 17-18, the impacts of Section II's model: no trees, every farmer investing.

    The second of them is the headline multiplier of the paper: the
    leverage factor ``R/(R-1)`` makes the land response far larger
    than the shock itself.
    """
    price = shock / elasticity
    land = (1.0 + (interest / (interest - 1.0)) / elasticity) / (1.0 + 1.0 / elasticity) * shock
    return (float(price), float(land))


def credit_cycles_basic_decay(elasticity: float) -> float:
    """The decay factor eta/(1+eta) of Eq. 15b, Section II's geometric decay."""
    return float(elasticity / (1.0 + elasticity))


def credit_cycles_debt_ratios(price: float, land: float, debt: float, trees: float,
                              interest: float) -> tuple[float, float]:
    """The aggregate and marginal debt/asset ratios defined before the simulations.

    The first is ``B_t / [(q_t + phi) K_t]`` for the whole farming
    sector, the second ``q_{t+1} / [R (q_t + phi)]`` for a farmer
    investing now; in the steady state the price does not move.
    """
    return (float(debt / ((price + trees) * land)),
            float(price / (interest * (price + trees))))


def credit_cycles_output(land: float, stock: float, intercept: float, productivity: float,
                         nontradable: float, interest: float) -> float:
    """Total fruit, the farmers' ``(a + c) K`` plus the gatherers' ``G(Kbar - K)``.

    The source never writes ``G`` down, but Eq. 11 fixes its slope,
    ``G'(Kbar - K) = R u(K)``, which integrates to the quadratic used
    here; the whole stock of land ``stock`` is what the farmers and
    the gatherers divide between them.
    """
    rest = stock - land
    if rest < 0.0:
        raise ValueError("the farmers cannot hold more land than there is")
    gathered = interest * ((stock - intercept) * rest - 0.5 * rest * rest)
    return float((productivity + nontradable) * land + gathered)
