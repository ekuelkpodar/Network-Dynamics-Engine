"""Explanations for the zero-intelligence order book (PM-223).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_queues as closed
from .spec import ModelSpec, OrderBookRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if not isinstance(rule, OrderBookRule):
        return None
    mu, alpha = _sym(spec, rule.market_rate), _sym(spec, rule.limit_density)
    delta, sigma = _sym(spec, rule.cancel_rate), _sym(spec, rule.order_size)
    tick, levels = _sym(spec, rule.tick), _sym(spec, rule.levels)
    return [
        "There is no network to supply: the model is one market for one stock. Prices lie on a "
        f"row of levels {tick} apart. Orders to buy wait at the lower prices and orders to sell "
        "at the higher ones. The highest price somebody is waiting to buy at is the best bid, "
        "the lowest price somebody is waiting to sell at is the best ask, and the gap between "
        "them is the spread.",
        f"Every order is for {sigma} shares, and all orders arrive at random moments, "
        "independently of the prices and of each other. Nobody in this market thinks.",
        f"Market orders want to trade at once. They arrive at the rate {mu} (shares per unit of "
        "time), half of them buying and half selling. A market order to buy takes one waiting "
        "sell order at the best ask; a market order to sell takes one waiting buy order at the "
        "best bid. When the last order at a best price is taken, that best price moves away.",
        f"Limit orders wait. Buy limit orders arrive at the rate {alpha} per unit of price at "
        "every price below the best ask, and sell limit orders at the same rate at every price "
        "above the best bid. An order that lands inside the spread becomes the new best bid or "
        "ask and makes the spread smaller.",
        f"Every waiting order is withdrawn at the rate {delta}, whatever its price.",
        f"The model has prices without end in both directions. The simulation keeps {levels} "
        "price levels around the best prices and moves this window when the prices move; levels "
        "that come into view are filled as they would be if the prices had never been near them.",
        "The process has no end of its own: you must set a time limit, and the run lasts until "
        "then. It starts with a book that is full everywhere except for one empty level in the "
        "middle.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if not isinstance(rule, OrderBookRule):
        return None
    return [
        "The spread against time. It jumps up when a market order or a withdrawal empties a "
        "best price and falls when a limit order lands inside it; its average over time is the "
        "cost of trading at once.",
        "The mean spread over the second half of the run, also in units of the price scale "
        "(market order rate divided by limit order rate). In those units it depends on little "
        "else than how fast orders are withdrawn compared with how fast they are taken.",
        "The mid price (halfway between best bid and best ask) against time. It wanders like a "
        "random walk, but a move up is more often followed by a move down than by another move "
        "up: the scalar for this is negative.",
        "Counts of market orders, limit orders and withdrawals, and the book at the end of the "
        "run (shares waiting at each price, in the results of a single run). Far from the best "
        "prices the book is full; near them it is thinned out by the market orders.",
        "How often the price window had to move. If that happens many times per unit of time, "
        "use more price levels.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to the scales of the source."""
    rule: Any = spec.rule
    if not isinstance(rule, OrderBookRule):
        return []
    mu, alpha = float(p[rule.market_rate]), float(p[rule.limit_density])
    delta, sigma = float(p[rule.cancel_rate]), float(p[rule.order_size])
    tick, levels = float(p[rule.tick]), float(p[rule.levels])
    if min(mu, alpha, delta, sigma, tick) <= 0.0:
        return []
    scales = closed.order_book_scales(mu, alpha, delta, sigma, tick)
    far = closed.order_book_far_depth(alpha, delta, sigma, tick)
    approx = closed.order_book_spread_approximation(mu, alpha, delta, sigma)
    return [
        f"The source's scales here: price {scales['price']:.3g}, shares {scales['shares']:.3g}, "
        f"time {scales['time']:.3g}. Its two ratios: granularity (order size x withdrawal rate / "
        f"market order rate) {scales['granularity']:.3g} and tick over price scale "
        f"{scales['tick_scaled']:.3g}. Markets with the same two ratios behave alike once prices, "
        "shares and times are measured in these scales.",
        f"The source's approximation for the mean spread gives {approx:.3g}. Expect less: "
        "simulations of this rule gave about 0.6 to 0.75 of that approximation.",
        f"Far from the best prices a level holds {far['mean_orders']:.3g} orders on average. The "
        f"price window is {levels * tick:.3g} wide, {levels * tick / approx:.3g} times the "
        "approximate spread; results did not depend on the window from about 15 spreads upwards. "
        "Allow a time limit of several times the time scale for the book to settle.",
    ]
