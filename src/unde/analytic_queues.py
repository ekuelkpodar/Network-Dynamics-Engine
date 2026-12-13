"""Closed-form results for the zero-intelligence order book (PM-223).  The
functions are re-exported by :mod:`unde.analytic`.

Each function says whether its result is exact, a formula of the source, or
an approximation the source reports.
"""

from __future__ import annotations

__all__ = ["order_book_far_depth", "order_book_scales", "order_book_spread_approximation"]


def order_book_scales(market_rate: float, limit_density: float, cancel_rate: float,
                      order_size: float, tick: float) -> dict[str, float]:
    """The characteristic scales and the two ratios of the model (Farmer,
    Patelli, Zovko, Supplementary Material, 'Additional background information
    on the model'): price p_c = μ/α, shares N_c = μ/δ, time t_c = 1/δ, the
    granularity ε = σ δ / μ and the tick in units of the price scale,
    dp / p_c = α dp / μ.  Definitions of the source; the source states that
    the market's properties depend on the five parameters only through the
    two ratios once prices, shares and times are measured in these scales.
    """
    return {"price": market_rate / limit_density, "shares": market_rate / cancel_rate,
            "time": 1.0 / cancel_rate, "granularity": order_size * cancel_rate / market_rate,
            "tick_scaled": limit_density * tick / market_rate}


def order_book_spread_approximation(market_rate: float, limit_density: float, cancel_rate: float,
                                    order_size: float) -> float:
    """The source's approximation of the mean bid-ask spread for a vanishing
    tick, its Eq. (1) with the function given below it:
    (μ/α) (0.28 + 1.86 ε^(3/4)), ε = σ δ / μ.

    The source calls this the prediction of a mean field theory.  It is not
    the mean spread of the simulated rule: simulations of the rule as this
    library reads it gave between 0.59 and 0.76 of this value for ε from
    0.002 to 0.3 (REGISTRY_ISSUES 17.C.2).
    """
    granularity = order_size * cancel_rate / market_rate
    return float(market_rate / limit_density * (0.28 + 1.86 * granularity ** 0.75))


def order_book_far_depth(limit_density: float, cancel_rate: float, order_size: float,
                         tick: float) -> dict[str, float]:
    """Orders waiting on a price level far from the best prices.

    Such a level receives limit orders of one side at the rate α dp / σ and
    loses each by cancellation at the rate δ; market orders never reach it.
    The number of orders on it is then Poisson with mean α dp / (σ δ), and the
    shares waiting there average α dp / δ.  Exact for the rule (the
    stationary law of a queue with unlimited servers); derived here, not
    taken from the source.
    """
    mean = limit_density * tick / (order_size * cancel_rate)
    return {"mean_orders": mean, "mean_shares": mean * order_size}
