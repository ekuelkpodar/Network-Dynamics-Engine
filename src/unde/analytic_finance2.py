"""Closed-form results for the bank run model of Diamond and Dybvig (PM-253).
The functions are re-exported by :mod:`unde.analytic`.

Each function says whether its result is a formula of the source or a
calculation made here.
"""

from __future__ import annotations

__all__ = [
    "demand_deposit_equilibria", "demand_deposit_optimal_sharing_crra",
    "demand_deposit_period1_payoff", "demand_deposit_period2_payoff",
    "demand_deposit_run_threshold",
]


def demand_deposit_period1_payoff(place: float, promise: float, suspension: float = 1.0) -> float:
    """Payment in period 1 per unit withdrawn by a depositor before whom the
    share ``place`` of all deposits has been served.

    Source: Diamond & Dybvig, Eq. 2 (``promise`` if place < 1/promise, else 0)
    and the suspension contract of Sec. III (nothing once the share
    ``suspension`` has been served).  The source writes the suspension rule
    with '<=' and the contract of Eq. 2 with '<'; on a continuum of depositors
    the two agree, and '<' is used here for both.
    """
    if not promise >= 1.0:
        raise ValueError("the promised payment must be at least 1")
    return float(promise) if place < min(1.0 / promise, suspension) else 0.0


def demand_deposit_period2_payoff(withdrawn: float, promise: float, long_return: float,
                                  suspension: float = 1.0) -> float:
    """Payment in period 2 per unit not withdrawn when the share ``withdrawn``
    of deposits is tendered in period 1.

    Source: Diamond & Dybvig, Eq. 3, V2 = max{R (1 - r1 f) / (1 - f), 0}, and
    its form under suspension at the share f^ (Sec. III), which is Eq. 3
    evaluated at min(f, f^).  At f = 1 the value is the limit: 0 for r1 > 1
    and R for r1 = 1.
    """
    if not promise >= 1.0:
        raise ValueError("the promised payment must be at least 1")
    if not 0.0 <= withdrawn <= 1.0:
        raise ValueError("the withdrawn share must lie in [0, 1]")
    served = min(float(withdrawn), float(suspension))
    if served >= 1.0:
        return float(long_return) if promise == 1.0 else 0.0
    return max(long_return * (1.0 - promise * served) / (1.0 - served), 0.0)


def demand_deposit_run_threshold(promise: float, long_return: float) -> float:
    """The share of deposits withdrawn at which waiting and withdrawing pay a
    patient depositor the same: (R - r1) / (r1 (R - 1)).

    Source: Diamond & Dybvig, Sec. III, where it is the upper end of the
    suspension points that rule out runs; it is the solution of
    r1 = R (1 - r1 f) / (1 - f) (Eqs. 2 and 3).  Above it a patient depositor
    does better by withdrawing.  It is 1 for r1 = 1 (no run is possible) and
    falls to 0 as r1 rises to R.
    """
    if not long_return > 1.0 or not promise >= 1.0:
        raise ValueError("needs R > 1 and r1 >= 1")
    return max((long_return - promise) / (promise * (long_return - 1.0)), 0.0)


def demand_deposit_equilibria(promise: float, long_return: float, impatient_share: float,
                              suspension: float = 1.0) -> tuple[float, ...]:
    """The shares of deposits withdrawn in the pure-strategy equilibria of the
    contract, in increasing order.

    The impatient always withdraw.  The patient withdraw exactly when the
    promise exceeds what waiting pays (Eqs. 2 and 3 of the source), so the
    candidates are 'only the impatient' and 'everybody'.  A calculation made
    here from the source's payoffs; it reproduces the source's statements:
    two equilibria for every r1 > 1 without suspension (Sec. II), one for
    r1 = 1, and one with suspension at any share from t to the run threshold
    (Sec. III).
    """
    t = float(impatient_share)
    out = []
    for share in (t, 1.0):
        waits_pays = demand_deposit_period2_payoff(share, promise, long_return, suspension)
        patient_withdraw = promise > waits_pays
        if patient_withdraw == (share == 1.0):
            out.append(share)
    return tuple(out)


def demand_deposit_optimal_sharing_crra(long_return: float, impatient_share: float,
                                        risk_aversion: float, discount: float = 1.0) -> tuple[float, float]:
    """Optimal consumption (c1*, c2*) of the impatient and the patient for the
    utility u(c) = c^(1 - g) / (1 - g) with relative risk aversion g > 1.

    Source: Diamond & Dybvig, Eqs. 1a to 1c: u'(c1) = rho R u'(c2) and
    t c1 + (1 - t) c2 / R = 1.  The source leaves u general (increasing,
    strictly concave, relative risk aversion above 1); the power utility is a
    family chosen here that meets those conditions, for which the two
    equations give c2 = (rho R)^(1/g) c1 and
    c1 = 1 / (t + (1 - t) (rho R)^(1/g) / R).  The source requires
    1 >= rho > 1/R.
    """
    r, t, g, rho = float(long_return), float(impatient_share), float(risk_aversion), float(discount)
    if not r > 1.0 or not 0.0 < t < 1.0 or not g > 1.0 or not 1.0 / r < rho <= 1.0:
        raise ValueError("needs R > 1, 0 < t < 1, risk aversion > 1 and 1/R < rho <= 1")
    ratio = (rho * r) ** (1.0 / g)
    c1 = 1.0 / (t + (1.0 - t) * ratio / r)
    return c1, ratio * c1
