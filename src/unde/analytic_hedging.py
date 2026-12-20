"""Closed forms for the dynamic-hedging feedback model of PM-552 (R.
Frey and A. Stremme, 'Market volatility and feedback effects from
dynamic hedging', Mathematical Finance 7 (1997) 351-374).

A share ``weight`` of the market (the source's rho) is run by program
traders who replicate option payoffs with Black-Scholes strategies.
Their demand for the underlying is therefore a function of its price,
and because the market is only finitely elastic, that demand moves the
price.  The feedback is self-reinforcing: a fall in the price makes
the replicating portfolios sell, which pushes the price down further.

In the limit of continuous trading the price is a diffusion whose
volatility is no longer the reference volatility ``reference`` (the
source's eta) of the underlying economy but

    v(sigma, x) = (1 - rho phi) / (1 - rho phi - rho Gamma),   (Eq. 3.15)

where ``phi`` is the aggregate hedge demand of Eq. 4.18, a mixture of
Black-Scholes deltas over a distribution of strike prices and times to
maturity, and ``Gamma = x dphi/dx`` of the same mixture.  So the
feedback is governed by the gamma of the hedged book, and it is
diluted exactly to the extent that the book is spread over different
strikes and maturities, which is the source's main point (Proposition
4.1).

Because the hedging strategies are themselves computed from a constant
input volatility ``sigma``, the input and the outcome have to be made
consistent: the super-volatility of Definition 4.3 is the smallest
input volatility that is never below the market volatility it
produces, and hedging with it makes the tracking error of Eq. 4.20
positive, so the replicating portfolio covers the payoff.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr

_ROOT_TWO_PI = math.sqrt(2.0 * math.pi)


def _normal_cdf(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(ndtr(x), dtype=np.float64)


def _normal_pdf(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(np.exp(-0.5 * x * x) / _ROOT_TWO_PI, dtype=np.float64)


def hedging_delta(volatility: float, strike: float, maturity: float, price: float) -> float:
    """The strategy function of Eq. 4.17, the Black-Scholes delta of a call at zero rates."""
    if maturity <= 0.0:
        return float(price > strike)
    root = volatility * math.sqrt(maturity)
    return float(_normal_cdf(np.asarray(
        math.log(price / strike) / root + 0.5 * root, dtype=np.float64)))


def hedging_call(volatility: float, strike: float, maturity: float, price: float) -> float:
    """The Black-Scholes value of that call, the solution of Eq. 4.16."""
    if maturity <= 0.0:
        return max(price - strike, 0.0)
    root = volatility * math.sqrt(maturity)
    first = math.log(price / strike) / root + 0.5 * root
    return float(price * hedging_delta(volatility, strike, maturity, price)
                 - strike * float(_normal_cdf(np.asarray(first - root, dtype=np.float64))))


def hedging_gamma(volatility: float, strike: float, maturity: float, price: float) -> float:
    """The second price derivative of that call."""
    if maturity <= 0.0 or price <= 0.0:
        return 0.0
    root = volatility * math.sqrt(maturity)
    first = math.log(price / strike) / root + 0.5 * root
    return float(_normal_pdf(np.asarray(first, dtype=np.float64)) / (price * root))


def hedging_book(centre: float, spread: float, maturity: float, strikes: int = 61,
                 maturities: int = 21) -> tuple[NDArray[np.float64], NDArray[np.float64],
                                                NDArray[np.float64]]:
    """A quadrature for the distribution nu of Assumption (A.6).

    The source never prints the distribution it used, only that
    spreading the book over strikes and maturities is what tames the
    feedback.  The family used here is the natural one: strike prices
    lognormal about ``centre`` with log-standard-deviation ``spread``,
    and times to maturity uniform on ``(0, maturity]``.  Returns the
    strike nodes, the maturity nodes and the weights of the product
    rule, which sum to one.
    """
    if centre <= 0.0 or spread <= 0.0 or maturity <= 0.0:
        raise ValueError("the book needs a positive centre, spread and longest maturity")
    logs = np.linspace(math.log(centre) - 4.0 * spread, math.log(centre) + 4.0 * spread,
                       strikes)
    density = np.exp(-0.5 * ((logs - math.log(centre)) / spread) ** 2) / (spread * _ROOT_TWO_PI)
    density = density / density.sum()
    times = np.linspace(maturity / maturities, maturity, maturities)
    weights = np.outer(density, np.full(maturities, 1.0 / maturities))
    return (np.exp(logs), times, np.asarray(weights, dtype=np.float64))


def hedging_demand(volatility: float, price: float, centre: float, spread: float,
                   maturity: float, static: float = 0.0) -> tuple[float, float]:
    """phi and Gamma of Eqs. 4.18 and its footnote, the hedge demand and its elasticity.

    ``phi`` is the share of the underlying the program traders hold at
    this price, and ``Gamma = x dphi/dx`` is how fast that share grows
    with the price; the second is what the feedback feeds on.
    """
    strikes, times, weights = hedging_book(centre, spread, maturity)
    root = volatility * np.sqrt(times)[None, :]
    first = np.log(price / strikes)[:, None] / root + 0.5 * root
    demand = float((weights * _normal_cdf(first)).sum()) + static
    slope = float((weights * _normal_pdf(first) / root).sum())
    return (demand, slope)


def hedging_volatility(volatility: float, price: float, weight: float, centre: float,
                       spread: float, maturity: float, static: float = 0.0) -> float:
    """v(sigma, x) of Eq. 3.15, the market volatility as a multiple of the reference one.

    One when no one is hedging, and larger the more of the market is,
    the more concentrated the book, and the closer the price is to
    where that book has its gamma.
    """
    demand, slope = hedging_demand(volatility, price, centre, spread, maturity, static)
    held = 1.0 - weight * demand
    bottom = held - weight * slope
    if bottom <= 0.0:
        raise ValueError("the hedging demand has broken the market: no equilibrium price "
                         "clears at this weight")
    return float(held / bottom)


def hedging_prices(centre: float, prices: int = 201) -> NDArray[np.float64]:
    """The price grid the volatility surface is reported on, half to double the book's centre."""
    if centre <= 0.0:
        raise ValueError("the book needs a positive centre")
    return np.asarray(centre * np.exp(np.linspace(-0.7, 0.7, prices)), dtype=np.float64)


def hedging_super_volatility(reference: float, weight: float, centre: float, spread: float,
                             maturity: float, static: float = 0.0, prices: int = 201,
                             rounds: int = 200) -> float:
    """The super-volatility of Definition 4.3, the smallest sigma with sigma >= eta v.

    Found as the fixed point of Proposition 4.4: the map that takes an
    input volatility to the largest market volatility it produces is a
    contraction when the feedback is not too strong, so iterating it
    from the reference volatility converges on the smallest solution.
    """
    grid = hedging_prices(centre, prices)
    guess = reference
    for _ in range(rounds):
        worst = max(hedging_volatility(guess, float(x), weight, centre, spread, maturity,
                                       static) for x in grid)
        step = reference * worst
        if abs(step - guess) < 1e-12 * reference:
            return float(step)
        guess = step
    return float(guess)


def hedging_bound(spread: float) -> float:
    """The bound of Proposition 4.1 (i) on the hedge demand's elasticity Gamma.

    The integral of ``|d(K g(K, tau))/dK|`` over the book, which for
    the lognormal strikes used here is ``2 / (spread sqrt(2 pi))``: it
    depends on the distribution alone, not on the price or on the
    input volatility, so the whole feedback is controlled by how
    heterogeneous the hedged contracts are.
    """
    if spread <= 0.0:
        raise ValueError("the book needs a positive spread of strike prices")
    return float(2.0 / (spread * _ROOT_TWO_PI))


def hedging_tracking_rate(input_volatility: float, reference: float, price: float,
                          weight: float, centre: float, spread: float, maturity: float,
                          strike: float, left: float, static: float = 0.0) -> float:
    """The integrand of Eq. 4.20, the rate at which the tracking error accrues.

    Half the gap between the squared input volatility and the squared
    market volatility, times the dollar gamma of the option being
    hedged.  It is positive wherever the input volatility is the
    larger, which is why hedging with the super-volatility covers the
    payoff.
    """
    market = reference * hedging_volatility(input_volatility, price, weight, centre, spread,
                                            maturity, static)
    gamma = hedging_gamma(input_volatility, strike, left, price)
    return float(0.5 * (input_volatility ** 2 - market ** 2) * price * price * gamma)
