"""Closed-form results for the order-up-to retailer with correlated demand
(PM-141) and for adaptive walks on an uncorrelated fitness landscape
(PM-207).

**PM-141** (Lee, Padmanabhan and Whang 1997, Sec. 3.1).  Demand follows
D_t = d + rho D_(t-1) + u_t with -1 < rho < 1 and u_t normal with mean 0 and
variance sigma^2.  A retailer who waits nu periods for a delivery orders
(Eq. 3.3)

    z_t = a (D_(t-1) - D_(t-2)) + D_(t-1),   a = rho (1 - rho^(nu+1)) / (1 - rho),

and the variance of the orders is (Eq. 3.5)

    Var(z) = Var(D) + 2 rho (1 - rho^(nu+1)) (1 - rho^(nu+2)) sigma^2 / ((1 + rho) (1 - rho)^2),

with Var(D) = sigma^2 / (1 - rho^2).

**PM-207** (Kauffman and Levin 1987, 'Adaptation on an uncorrelated
landscape').  Every sequence has D one-mutant neighbours and a fitness drawn
independently of all others.  A sequence is a local optimum with probability
1 / (D + 1) (Eq. 1); with N positions of B letters, D = (B - 1) N and the
expected number of local optima is B^N / (D + 1) (Eqs. 2 and 4).  The source's
estimate of the length of a walk through fitter neighbours from the least fit
sequence is log2(D - 1) steps.
"""

from __future__ import annotations

import math


# ------------------------------------------------------------------ PM-141
def _check_correlation(correlation: float) -> float:
    rho = float(correlation)
    if not -1.0 < rho < 1.0:
        raise ValueError("the correlation of the demand must lie strictly between -1 and 1")
    return rho


def _check_lead_time(lead_time: float) -> int:
    nu = float(lead_time)
    if nu != int(nu) or nu < 0:
        raise ValueError("the lead time must be a whole number of periods, 0 or more")
    return int(nu)


def correlated_demand_mean(mean: float, correlation: float) -> float:
    """Long-run mean d / (1 - rho) of the demand D_t = d + rho D_(t-1) + u_t."""
    return float(mean) / (1.0 - _check_correlation(correlation))


def correlated_demand_variance(correlation: float, noise: float) -> float:
    """Long-run variance sigma^2 / (1 - rho^2) of the demand (stated below Eq. 3.4)."""
    rho = _check_correlation(correlation)
    return float(noise) ** 2 / (1.0 - rho * rho)


def order_up_to_signal_weight(correlation: float, lead_time: float) -> float:
    """The factor a = rho (1 - rho^(nu+1)) / (1 - rho) of Eq. 3.3.

    The order is the last demand plus a times the last change of the demand.
    """
    rho, nu = _check_correlation(correlation), _check_lead_time(lead_time)
    return rho * (1.0 - rho ** (nu + 1)) / (1.0 - rho)


def order_up_to_order_variance(correlation: float, noise: float, lead_time: float) -> float:
    """Variance of the orders, Eq. 3.5."""
    rho, nu = _check_correlation(correlation), _check_lead_time(lead_time)
    extra = (2.0 * rho * (1.0 - rho ** (nu + 1)) * (1.0 - rho ** (nu + 2))
             / ((1.0 + rho) * (1.0 - rho) ** 2))
    return correlated_demand_variance(rho, noise) + extra * float(noise) ** 2


def order_up_to_amplification(correlation: float, lead_time: float) -> float:
    """Variance of the orders over variance of the demand (Eq. 3.5 divided by Var(D)).

    Equal to 1 + 2 rho (1 - rho^(nu+1)) (1 - rho^(nu+2)) / (1 - rho): above 1
    for 0 < rho < 1 and growing with the lead time (Theorem 1), exactly 1 for
    rho = 0.
    """
    rho, nu = _check_correlation(correlation), _check_lead_time(lead_time)
    return 1.0 + 2.0 * rho * (1.0 - rho ** (nu + 1)) * (1.0 - rho ** (nu + 2)) / (1.0 - rho)


def lead_time_demand_mean(mean: float, correlation: float, lead_time: float, last_demand: float) -> float:
    """Expected total demand of the next nu + 1 periods given the last demand (M of Sec. 3.1).

    M = d sum_(k=1..nu+1) (1 - rho^k) / (1 - rho) + a D_0, with a from
    :func:`order_up_to_signal_weight`.
    """
    rho, nu = _check_correlation(correlation), _check_lead_time(lead_time)
    drift = sum((1.0 - rho ** k) / (1.0 - rho) for k in range(1, nu + 2))
    return float(mean) * drift + order_up_to_signal_weight(rho, nu) * float(last_demand)


def lead_time_demand_variance(correlation: float, noise: float, lead_time: float, *,
                              as_printed: bool = False) -> float:
    """Variance of the total demand of the next nu + 1 periods given the last demand.

    The total is sum_k D_k = M + sum_(i=1..nu+1) u_i (1 - rho^(nu+2-i)) / (1 - rho),
    so its variance is sigma^2 sum_i ((1 - rho^(nu+2-i)) / (1 - rho))^2.  With
    ``as_printed`` the function returns what the source prints instead (the
    quantity it calls Sigma, above Eq. 3.2): sigma^2 sum_(k=1..nu+1)
    sum_(i=1..k) rho^(2(k-i)), the sum of the variances of the single
    demands, which leaves out the covariances between them.  The two agree
    for nu = 0 and for rho = 0.  The orders (Eq. 3.3) do not depend on this
    quantity: it enters the order-up-to level as a constant.
    """
    rho, nu = _check_correlation(correlation), _check_lead_time(lead_time)
    if as_printed:
        total = sum(rho ** (2 * (k - i)) for k in range(1, nu + 2) for i in range(1, k + 1))
    else:
        total = sum(((1.0 - rho ** (nu + 2 - i)) / (1.0 - rho)) ** 2 for i in range(1, nu + 2))
    return float(noise) ** 2 * total


# ------------------------------------------------------------------ PM-207
def _check_neighbours(neighbours: float) -> int:
    d = float(neighbours)
    if d != int(d) or d < 1:
        raise ValueError("the number of neighbours must be a whole number, 1 or more")
    return int(d)


def uncorrelated_optimum_probability(neighbours: float) -> float:
    """Probability 1 / (D + 1) that a sequence is fitter than all its D neighbours (Eq. 1)."""
    return 1.0 / (_check_neighbours(neighbours) + 1)


def uncorrelated_local_optima(sites: float, letters: float = 2, mutations: int = 1) -> float:
    """Expected number of local optima of an uncorrelated landscape.

    ``sites`` positions of ``letters`` letters; a local optimum is fitter than
    every sequence within ``mutations`` changes.  One change: B^N / ((B - 1) N
    + 1) (Eqs. 2 and 4).  The source gives more than one change for two
    letters only: 2^N over the number of sequences within ``mutations``
    changes, the sequence itself included (Eq. 3 and the sum below it).
    """
    n, b, k = int(sites), int(letters), int(mutations)
    if n != float(sites) or b != float(letters) or n < 1 or b < 2:
        raise ValueError("sites must be a whole number, 1 or more, and letters a whole number, 2 or more")
    if not 1 <= k <= n:
        raise ValueError("mutations must be between 1 and the number of sites")
    if k == 1:
        return float(b ** n / ((b - 1) * n + 1))
    if b != 2:
        raise ValueError("the source gives more than one mutation for two letters only")
    return float(2 ** n / sum(math.comb(n, j) for j in range(k + 1)))


def uncorrelated_optimum_probability_at_rank(rank: int, total: int, neighbours: int) -> float:
    """Probability that the sequence of a given rank is a local optimum (Eq. 5b).

    Ranks run from 1 (least fit) to ``total``.  The D neighbours must all be
    among the ``rank`` - 1 less fit of the other ``total`` - 1 sequences:
    (X - 1)! (T - D - 1)! / ((T - 1)! (X - D - 1)!), which is 0 for rank <= D.
    """
    x, t, d = int(rank), int(total), _check_neighbours(neighbours)
    if not 1 <= x <= t or d > t - 1:
        raise ValueError("need 1 <= rank <= total and at most total - 1 neighbours")
    return math.comb(x - 1, d) / math.comb(t - 1, d)


def adaptive_walk_length_bound(neighbours: float) -> float:
    """The source's estimate log2(D - 1) of the length of a walk from the least fit sequence.

    Derived there by placing the walk, after every step, half way between its
    rank and the top; the source calls it an upper bound on the average
    length.  Needs D >= 2.
    """
    d = _check_neighbours(neighbours)
    if d < 2:
        raise ValueError("the estimate needs at least 2 neighbours")
    return math.log2(d - 1)


def adaptive_walk_survival_bound(steps: int, neighbours: float) -> float:
    """The source's bound P_K on the probability that a walk goes on for K steps (Eq. 6).

    P_K = prod_(R=0..K) [1 - ((2^R - 1) / 2^R)^(D - 1)]: after R steps the walk
    is taken to sit at relative rank 1 - 2^(-R) and to be a local optimum
    with that rank to the power D - 1.
    """
    k, d = int(steps), _check_neighbours(neighbours)
    if k < 0:
        raise ValueError("steps must be 0 or more")
    out = 1.0
    for r in range(k + 1):
        out *= 1.0 - (1.0 - 0.5 ** r) ** (d - 1)
    return out


def greedy_walk_first_stop_probability(neighbours: float) -> float:
    """The source's chance ((D - 1) / D)^(D - 1) that a greedy walk from the least fit
    sequence ends after one step (it tends to 1 / e)."""
    d = _check_neighbours(neighbours)
    return float(((d - 1) / d) ** (d - 1))


def greedy_walk_first_stop_exact(neighbours: float) -> float:
    """Chance D / (2 D - 1) that a greedy walk from the least fit sequence ends after one
    step, on a large landscape with two letters.

    Not in the source, which evaluates the chance at the average position of
    the fittest neighbour (:func:`greedy_walk_first_stop_probability`).  The
    fittest of D neighbours has relative rank x with density D x^(D-1); its
    other D - 1 neighbours, none of them seen before when there are two
    letters, are all less fit with probability x^(D-1); the integral of the
    product over x from 0 to 1 is D / (2 D - 1), which tends to 1/2.
    """
    d = _check_neighbours(neighbours)
    return d / (2.0 * d - 1.0)


def accessible_optima_bound(neighbours: float) -> float:
    """The source's upper bound D^((log2 D - 1) / 2) on the number of local optima that
    walks from the least fit sequence can reach (Eq. 7)."""
    d = _check_neighbours(neighbours)
    return float(d ** ((math.log2(d) - 1.0) / 2.0))


__all__ = [
    "accessible_optima_bound",
    "adaptive_walk_length_bound",
    "adaptive_walk_survival_bound",
    "correlated_demand_mean",
    "correlated_demand_variance",
    "greedy_walk_first_stop_exact",
    "greedy_walk_first_stop_probability",
    "lead_time_demand_mean",
    "lead_time_demand_variance",
    "order_up_to_amplification",
    "order_up_to_order_variance",
    "order_up_to_signal_weight",
    "uncorrelated_local_optima",
    "uncorrelated_optimum_probability",
    "uncorrelated_optimum_probability_at_rank",
]
