"""Closed forms for the core-periphery model of PM-422 (P. Krugman,
'Increasing Returns and Economic Geography', Journal of Political
Economy 99 (1991) 483-499).

Two regions.  Peasants are stuck where they are, half in each, and
make an agricultural good that travels free.  Workers are free to
move and make manufactures under increasing returns; a fraction tau
of anything shipped between the regions arrives, the rest melting
away.  A share mu of all spending goes on manufactures, and the
varieties substitute for one another with elasticity sigma.

Given how the workers are divided, Eqs. 11-16 fix the two wages, Eqs.
17-18 the two price indices and Eqs. 19-20 the real wages.  Whether
the two regions pull apart is then a question about those real wages:
workers go where the real wage is higher.  Section IV answers a
related question in closed form, by asking whether a single firm
could profitably defect from a region holding all of manufacturing;
the answer is the index v of Eq. 26.
"""

from __future__ import annotations

import math


def core_periphery_spending_ratios(share: float, first: float, second: float, elasticity: float,
                                   transport: float) -> tuple[float, float]:
    """z_11 and z_12 of Eqs. 11-12, how each region divides its spending on manufactures."""
    if share <= 0.0 or share >= 1.0:
        raise ValueError("both regions must hold some workers for the ratios to be defined")
    workers = share / (1.0 - share)
    power = -(elasticity - 1.0)
    return (float(workers * (first * transport / second) ** power),
            float(workers * (first / (second * transport)) ** power))


def core_periphery_incomes(share: float, first: float, second: float,
                           manufacturing: float) -> tuple[float, float]:
    """Y_1 and Y_2 of Eqs. 15-16, each region's income, peasants included."""
    peasants = (1.0 - manufacturing) / 2.0
    return (float(peasants + first * manufacturing * share),
            float(peasants + second * manufacturing * (1.0 - share)))


def core_periphery_wages(share: float, manufacturing: float, elasticity: float,
                         transport: float, rounds: int = 2000,
                         damping: float = 0.3) -> tuple[float, float]:
    """Solve Eqs. 11-16 for the two nominal wages at a given division of the workers.

    The system is a fixed point rather than a formula, so it is found
    by damped iteration from equal wages, which is what the source
    means by solving the model numerically.
    """
    first = second = 1.0
    workers_one = manufacturing * share
    workers_two = manufacturing * (1.0 - share)
    for _ in range(rounds):
        local, imported = core_periphery_spending_ratios(share, first, second, elasticity,
                                                         transport)
        income_one, income_two = core_periphery_incomes(share, first, second, manufacturing)
        next_one = manufacturing * (local / (1.0 + local) * income_one
                                    + imported / (1.0 + imported) * income_two) / workers_one
        next_two = manufacturing * (income_one / (1.0 + local)
                                    + income_two / (1.0 + imported)) / workers_two
        first = (1.0 - damping) * first + damping * next_one
        second = (1.0 - damping) * second + damping * next_two
    return float(first), float(second)


def core_periphery_price_index(share: float, first: float, second: float, elasticity: float,
                               transport: float, region: int = 1) -> float:
    """P_1 or P_2 of Eqs. 17-18, what a basket of manufactures costs in one region."""
    power = -(elasticity - 1.0)
    if region == 1:
        total = share * first**power + (1.0 - share) * (second / transport) ** power
    else:
        total = share * (first / transport) ** power + (1.0 - share) * second**power
    return float(total ** (-1.0 / (elasticity - 1.0)))


def core_periphery_real_wage(wage: float, price_index: float, manufacturing: float) -> float:
    """omega = w P^-mu of Eqs. 19-20, the wage in what it will buy."""
    return float(wage * price_index**-manufacturing)


def core_periphery_real_wages(share: float, manufacturing: float, elasticity: float,
                              transport: float, rounds: int = 2000,
                              damping: float = 0.3) -> tuple[float, float]:
    """The two real wages at a given division of the workers, the whole short run in one call."""
    first, second = core_periphery_wages(share, manufacturing, elasticity, transport, rounds,
                                         damping)
    index_one = core_periphery_price_index(share, first, second, elasticity, transport, 1)
    index_two = core_periphery_price_index(share, first, second, elasticity, transport, 2)
    return (core_periphery_real_wage(first, index_one, manufacturing),
            core_periphery_real_wage(second, index_two, manufacturing))


def core_periphery_defection_sales(manufacturing: float, elasticity: float,
                                   transport: float) -> float:
    """V_2 / V_1 of Eq. 25, what a firm defecting to the empty region would sell."""
    gap = elasticity - 1.0
    return float(0.5 * transport ** (manufacturing * gap)
                 * ((1.0 + manufacturing) * transport**gap
                    + (1.0 - manufacturing) * transport**-gap))


def core_periphery_defection_index(manufacturing: float, elasticity: float,
                                   transport: float) -> float:
    """v of Eq. 26: the defector's sales against the higher wage it must pay.

    Below one, a region holding all of manufacturing keeps it.
    """
    gap = elasticity - 1.0
    return float(0.5 * transport ** (manufacturing * elasticity)
                 * ((1.0 + manufacturing) * transport**gap
                    + (1.0 - manufacturing) * transport**-gap))


def core_periphery_defection_slope(manufacturing: float, elasticity: float,
                                   transport: float) -> float:
    """dv / dmu of Eq. 27, which the source shows is always negative."""
    gap = elasticity - 1.0
    index = core_periphery_defection_index(manufacturing, elasticity, transport)
    return float(index * elasticity * math.log(transport)
                 + 0.5 * transport ** (elasticity * manufacturing)
                 * (transport**gap - transport**-gap))


def core_periphery_concentration_holds(manufacturing: float, elasticity: float,
                                       transport: float) -> bool:
    """Whether everything in one region is an equilibrium: v < 1."""
    return bool(core_periphery_defection_index(manufacturing, elasticity, transport) < 1.0)


def core_periphery_sustain_point(manufacturing: float, elasticity: float,
                                 tolerance: float = 1e-10) -> float:
    """The transport cost at which concentration becomes sustainable: the smallest tau with
    v = 1.  Below it the core cannot hold, above it it can."""
    low, high = 1e-6, 1.0 - 1e-12
    if core_periphery_defection_index(manufacturing, elasticity, high) >= 1.0:
        return float("nan")                   # no amount of cheap transport will hold it
    while high - low > tolerance:
        middle = 0.5 * (low + high)
        if core_periphery_defection_index(manufacturing, elasticity, middle) >= 1.0:
            low = middle
        else:
            high = middle
    return float(0.5 * (low + high))
