"""Closed forms for the latent order book of PM-569 (J. Donier, J.
Bonart, I. Mastromatteo and J.-P. Bouchaud, 'A fully consistent,
minimal model for non-linear market impact', Quantitative Finance 15
(2015) 1109-1121).

The orders that would be placed if the price moved far enough are
treated as a density on the price axis: buy intentions below the
price, sell intentions above it.  They drift and diffuse as their
owners reassess them, they are cancelled at a rate, new ones rain
down, and a buy meeting a sell is a transaction, which removes both.
The difference of the two densities, ``phi``, obeys a linear equation
(the source's Eq. 2) whatever the reaction rate, and its zero is the
price.

In the stationary state that equation gives the shape of Eq. 4, which
is linear near the price with slope ``-liquidity``; the whole paper is
about zooming into that linear region, where the only parameters left
are the diffusion constant ``diffusion`` and the transacted volume per
unit time ``current``, with ``liquidity = current / diffusion``.

A meta-order is an extra flow of orders deposited at the price itself,
and the price it causes solves the self-consistent integral equation
of Eq. 9.  At a constant rate that equation has the exact square-root
solution ``y = amplitude sqrt(diffusion t)``, with the amplitude
solving Eq. 12 -- and so the impact of a meta-order of size Q goes as
the square root of Q, which is the law the paper exists to explain.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def llob_width(diffusion: float, cancellation: float) -> float:
    """1/gamma of Eq. 4, the width of the linear region of the book."""
    if diffusion <= 0.0 or cancellation <= 0.0:
        raise ValueError("the diffusion constant and the cancellation rate must be positive")
    return float(math.sqrt(diffusion / cancellation))


def llob_deposition(current: float, diffusion: float, cancellation: float) -> float:
    """The rain intensity lambda that Eq. 5 pairs with a given transacted current."""
    if current <= 0.0:
        raise ValueError("the transacted current must be positive")
    return float(current / llob_width(diffusion, cancellation))


def llob_liquidity(current: float, diffusion: float) -> float:
    """L = J / D of Eq. 6, the slope of the book at the price: the market's latent liquidity."""
    if current <= 0.0 or diffusion <= 0.0:
        raise ValueError("the transacted current and the diffusion constant must be positive")
    return float(current / diffusion)


def llob_stationary_shape(prices: NDArray[np.float64], current: float, diffusion: float,
                          cancellation: float) -> NDArray[np.float64]:
    """phi of Eq. 4, the stationary shape of the book around the price."""
    gamma = 1.0 / llob_width(diffusion, cancellation)
    height = llob_deposition(current, diffusion, cancellation) / cancellation
    far = np.asarray(prices, dtype=np.float64)
    return np.asarray(-np.sign(far) * height * (1.0 - np.exp(-gamma * np.abs(far))),
                      dtype=np.float64)


def llob_amplitude(intensity: float, rounds: int = 200, nodes: int = 4001) -> float:
    """The constant A of Eq. 12, for a meta-order traded at ``intensity`` times the current.

    Eq. 12 is a fixed point in A; the map is a contraction, so
    iterating it from the small-rate guess converges.  The integral is
    taken with the substitution ``1 - u = v^2``, which cancels the
    square-root singularity at the upper end exactly.
    """
    if intensity < 0.0:
        raise ValueError("the trading intensity cannot be negative")
    if intensity == 0.0:
        return 0.0
    v = np.linspace(0.0, 1.0, nodes)
    root = np.sqrt(np.maximum(1.0 - v * v, 0.0))
    guess = intensity / math.sqrt(math.pi)
    for _ in range(rounds):
        kernel = np.exp(-guess * guess * (1.0 - root) / (4.0 * (1.0 + root)))
        value = float(intensity * np.trapezoid(kernel, v) / math.sqrt(math.pi))
        if abs(value - guess) < 1e-14 * max(1.0, guess):
            return float(value)
        guess = 0.5 * (guess + value)
    return float(guess)


def llob_impact(intensity: float, volume: float, current: float,
                diffusion: float) -> float:
    """I(Q) of Eq. 15, the price change at the end of a meta-order of size ``volume``."""
    if volume < 0.0:
        raise ValueError("the meta-order's volume cannot be negative")
    if intensity <= 0.0:
        return 0.0
    amplitude = llob_amplitude(intensity)
    return float(amplitude * math.sqrt(diffusion * volume / (intensity * current)))


def llob_impact_limits(intensity: float, volume: float, current: float,
                       diffusion: float) -> tuple[float, float]:
    """The two limits of Eq. 15: the slow propagator one and the fast square-root one."""
    liquidity = llob_liquidity(current, diffusion)
    slow = math.sqrt(intensity / math.pi) * math.sqrt(volume / liquidity)
    fast = math.sqrt(2.0) * math.sqrt(volume / liquidity)
    return (float(slow), float(fast))


def llob_propagator_impact(intensity: float, time: float, current: float,
                           diffusion: float) -> float:
    """The linear propagator of Eq. 10 at a constant rate: impact as the square root of time."""
    if time < 0.0:
        raise ValueError("the time cannot be negative")
    rate = intensity * current
    liquidity = llob_liquidity(current, diffusion)
    return float(rate * math.sqrt(time) / (liquidity * math.sqrt(math.pi * diffusion)))


def llob_decay(duration: float, time: float) -> float:
    """The relaxation of Eq. 17, as a share of the impact at the end of the meta-order."""
    if duration <= 0.0:
        raise ValueError("the meta-order must last a positive time")
    if time <= duration:
        return 1.0
    return float((math.sqrt(time) - math.sqrt(time - duration)) / math.sqrt(duration))


def llob_path_impact(volume: float, current: float, diffusion: float) -> float:
    """Eq. 19: at a large trading intensity the impact depends on the volume alone."""
    if volume < 0.0:
        raise ValueError("the meta-order's volume cannot be negative")
    return float(math.sqrt(2.0 * volume / llob_liquidity(current, diffusion)))


def llob_volume_price(volume: float, current: float, diffusion: float) -> float:
    """The distance to the price at which ``volume`` can be filled, Eq. 11 at equilibrium."""
    if volume < 0.0:
        raise ValueError("the volume cannot be negative")
    return float(math.sqrt(2.0 * volume / llob_liquidity(current, diffusion)))


def llob_reversal_time(intensity: float, duration: float) -> float:
    """When a reversed meta-order brings the price back, measured from the reversal.

    In the propagator limit of a slow execution the impact of Eq. 10
    is proportional to ``2 sqrt(t) - 4 sqrt(t - T)``, which vanishes a
    third of the duration after the reversal.  (Section VI of the
    source prints a quarter of the duration instead; a third is what
    its own Eq. 10 gives, and what the book returns.)  At a large
    intensity Section VI gives the much shorter ``T / (2 m_0 / J)``,
    because a fast buy order leaves almost no liquidity behind the
    price for the reversal to eat into.
    """
    if duration <= 0.0:
        raise ValueError("the meta-order must last a positive time")
    if intensity <= 0.0:
        return float(duration / 3.0)
    return float(min(1.0 / 3.0, 0.5 / intensity) * duration)
