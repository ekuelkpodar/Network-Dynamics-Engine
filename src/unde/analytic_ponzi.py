"""Closed forms for the Ponzi-scheme model of PM-426 (M. Artzrouni,
'The mathematics of Ponzi schemes', Mathematical Social Sciences 58
(2009) 190-201).

A fund takes a deposit K at the start, then a flow s(t) = s_0 e^(r_i t)
of new money, earns the real rate r_n on what it holds, promises r_p,
and pays out withdrawals at r_w of the promised capital (Eq. 1).  The
amount in the fund then solves

    dS/dt = r_n S + s(t) - W(t),                                 (Eq. 3)

whose solution is the sum of three exponentials of Eqs. 7-12.  The
promised capital of Eq. 26 is the same solution with r_n replaced by
r_p and C by K, and the withdrawals are r_w times it.

Whether the fund survives comes down to the number of positive zeros
of that sum, which Proposition 1 settles from the signs of a few
combinations of its coefficients.
"""

from __future__ import annotations

import math


def ponzi_rate(doubling_time: float) -> float:
    """The annualised rate behind a promise to double the money in a given time."""
    return float(math.log(2.0) / doubling_time)


def ponzi_inflow(time: float, inflow: float, investment: float) -> float:
    """s(t) = s_0 e^(r_i t), the density of new deposits (Eq. 4)."""
    return float(inflow * math.exp(investment * time))


def ponzi_promised(time: float, deposit: float, inflow: float, investment: float,
                   withdrawal: float, promised: float) -> float:
    """S_p(t) of Eq. 26, the capital the fund has promised its investors."""
    gap = promised - investment - withdrawal
    grown = math.exp((promised - withdrawal) * time)
    if abs(gap) < 1e-12:
        spread = inflow * time * grown
    else:
        spread = inflow * (grown - math.exp(investment * time)) / gap
    return float(spread + deposit * grown)


def ponzi_withdrawals(time: float, deposit: float, inflow: float, investment: float,
                      withdrawal: float, promised: float) -> float:
    """W(t) of Eqs. 1 and 5, which is r_w times the promised capital."""
    return float(withdrawal * ponzi_promised(time, deposit, inflow, investment, withdrawal,
                                             promised))


def ponzi_coefficients(deposit: float, start: float, inflow: float, investment: float,
                       withdrawal: float, promised: float, nominal: float
                       ) -> tuple[float, float, float, float, float]:
    """(a, b, c, d, alpha) of Eqs. 8-12, the coefficients of the closed-form solution."""
    a = (withdrawal * (inflow - (investment - promised + withdrawal) * deposit)
         / ((promised - nominal - withdrawal) * (investment - promised + withdrawal)))
    b = promised - nominal - withdrawal
    c = (inflow * (investment - promised)
         / ((investment - nominal) * (investment - promised + withdrawal)))
    d = investment - nominal
    alpha = start - ponzi_critical_start(deposit, inflow, investment, withdrawal, promised,
                                         nominal)
    return float(a), float(b), float(c), float(d), float(alpha)


def ponzi_amount(time: float, deposit: float, start: float, inflow: float, investment: float,
                 withdrawal: float, promised: float, nominal: float) -> float:
    """S(t) of Eq. 7: a e^((b + r_n) t) + c e^((d + r_n) t) + alpha e^(r_n t)."""
    a, b, c, d, alpha = ponzi_coefficients(deposit, start, inflow, investment, withdrawal,
                                           promised, nominal)
    return float(a * math.exp((b + nominal) * time) + c * math.exp((d + nominal) * time)
                 + alpha * math.exp(nominal * time))


def ponzi_critical_start(deposit: float, inflow: float, investment: float, withdrawal: float,
                         promised: float, nominal: float) -> float:
    """C_1(K) of Eq. 17, the starting capital above which alpha is positive."""
    return float((inflow * (nominal - promised) + deposit * withdrawal * (investment - nominal))
                 / ((investment - nominal) * (nominal - promised + withdrawal)))


def ponzi_growth_ratio(deposit: float, inflow: float, investment: float, withdrawal: float,
                       promised: float) -> float:
    """Z(K) of Eq. 18, whose logarithm places the turning point of the fund."""
    return float((deposit / inflow * (withdrawal + investment - promised) - 1.0)
                 / ((investment - promised) / withdrawal))


def ponzi_turning_point(deposit: float, start: float, inflow: float, investment: float,
                        withdrawal: float, promised: float, nominal: float
                        ) -> tuple[float, float] | None:
    """(t_c, m) of Eqs. 14-15, the time and value of the fund's extremum, or None.

    The extremum lies at a positive time exactly when Condition 13
    holds, which is when the growth of new money and the size of the
    initial deposit pull in the same direction.
    """
    a, b, c, d, alpha = ponzi_coefficients(deposit, start, inflow, investment, withdrawal,
                                           promised, nominal)
    if a == 0.0 or b == 0.0 or c == 0.0 or d == 0.0 or b == d:
        return None
    ratio = -c * d / (a * b)
    if ratio <= 0.0 or (1.0 + c * d / (a * b)) / (b - d) >= 0.0:
        return None
    turning = math.log(ratio) / (b - d)
    value = a * ratio ** (b / (b - d)) + c * ratio ** (d / (b - d)) + alpha
    return float(turning), float(value)


def ponzi_positive_zeros(deposit: float, start: float, inflow: float, investment: float,
                         withdrawal: float, promised: float, nominal: float) -> int:
    """The number of positive zeros of S(t), by cases A1 to A4 of Proposition 1.

    None means a solvent fund; one means it collapses; two mean it
    collapses and would come back if the hole were filled.
    """
    a, b, c, d, alpha = ponzi_coefficients(deposit, start, inflow, investment, withdrawal,
                                           promised, nominal)
    turning = ponzi_turning_point(deposit, start, inflow, investment, withdrawal, promised,
                                  nominal)
    slope = a * b + c * d                 # the derivative of g at zero
    if turning is not None:
        extremum = turning[1]
        if slope < 0:                     # case A1
            if extremum > 0:
                return 0
            if b < 0 and d < 0 and alpha < 0:
                return 1
            return 2
        if b < 0 and d < 0 and alpha > 0:  # case A2
            return 0
        return 1
    if slope < 0:                         # case A3
        return 0 if (b < 0 and d < 0 and alpha > 0) else 1
    return 0                              # case A4
