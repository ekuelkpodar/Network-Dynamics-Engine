"""Engine E9, a limit order book fed by random orders.

Executes :class:`~unde.spec.OrderBookRule`.  There is no network: the model is
one market, a row of price levels one tick apart on which buy and sell orders
of one size wait.

Stored buy orders (bids) lie below stored sell orders (asks).  The highest
price with a buy order is the best bid b, the lowest with a sell order the
best ask a; the spread is a - b.  Time is continuous and the process is
simulated exactly, event by event.  With every order of ``order_size`` shares:

* market orders arrive at ``market_rate`` shares per unit of time in all, half
  of them buying and half selling.  A market buy order removes one sell order
  at the best ask, a market sell order one buy order at the best bid;
* limit buy orders arrive at ``limit_density`` shares per unit of price and
  of time at every price below the best ask, limit sell orders at the same
  density at every price above the best bid, and stay where they arrive.  One
  that arrives between the best prices becomes the new best bid or ask;
* every stored order is cancelled at ``cancel_rate`` per unit of time.

The price axis of the model has no end.  The engine keeps ``levels`` price
levels and moves this window with the prices: when a best price comes within a
quarter of the window from an edge, the window is put back around the middle
of the best prices; levels that leave are dropped and each level that enters
receives a Poisson number of orders with mean
limit_density x tick / (order_size x cancel_rate).  That is the exact
stationary law of a level that has never been a best price (orders arrive at
a constant rate and leave by cancellation only), so the window changes nothing
as long as levels that far from the best prices have not been reached before;
the run reports how often the window moved.  A run starts from the same law
on every level, buy orders below the middle of the window and sell orders
above it, the middle level empty.

One step of the engine is ``EVENTS_PER_STEP`` events (fewer when the time
limit falls inside the step).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, OrderBookRule
from .base import Compiled
from .rng import exponential, seed_state, uniform
from .stepped import SteppedEngine, SteppedState
from .variates import poisson

#: events in one step of the engine
EVENTS_PER_STEP = 1000
#: most price levels in the window (the window is rebuilt whenever it moves)
MAX_LEVELS = 1_000_000
#: the window must hold at least this many orders on average when undisturbed
MIN_MEAN_ORDERS = 100.0
#: the window must be at least this many times the spread of Eq. (1) of the source
MIN_SPREADS = 20.0
#: one call of the kernel moves the window at most this often, then returns
_MOVES_PER_CALL = 8

# whole-number state and counters
(_BID, _ASK, _ORDERS, _OFFSET, _EVENTS, _MARKET, _UNFILLED, _LIMIT, _CANCEL, _MOVED, _CHANGES,
 _N_COUNTERS) = range(12)
# real-valued state: the time now, the integral of the spread (in ticks) over time, the sum of
# squared changes of the mid price (in ticks), the sum of products of successive changes, the
# last change
_NOW, _SPREAD, _SQUARES, _PRODUCTS, _LAST, _N_REALS = range(6)


@njit(cache=True, nogil=True)
def _add(tree, i, delta):  # type: ignore[no-untyped-def]
    """Add ``delta`` to entry ``i`` of a binary indexed tree (entries from 0)."""
    i += 1
    while i < tree.shape[0]:
        tree[i] += delta
        i += i & (-i)


@njit(cache=True, nogil=True)
def _locate(tree, target, top):  # type: ignore[no-untyped-def]
    """The entry in which the cumulative sum first exceeds ``target`` (0 <= target < total)."""
    pos = 0
    step = top
    while step > 0:
        nxt = pos + step
        if nxt < tree.shape[0] and tree[nxt] <= target:
            pos = nxt
            target -= tree[nxt]
        step >>= 1
    return pos


@njit(cache=True, nogil=True)
def fill_book(depth, tree, c, mean, rng):  # type: ignore[no-untyped-def]
    """The starting book: a Poisson number of orders with the given mean on
    every level except the middle one, bids below it and asks above."""
    n = depth.shape[0]
    middle = n // 2
    tree[:] = 0
    c[_ORDERS] = 0
    for j in range(n):
        depth[j] = 0 if j == middle else poisson(rng, mean)
        if depth[j]:
            _add(tree, j, depth[j])
            c[_ORDERS] += depth[j]
    bid = middle - 1
    while bid >= 0 and depth[bid] == 0:
        bid -= 1
    ask = middle + 1
    while ask < n and depth[ask] == 0:
        ask += 1
    c[_BID], c[_ASK] = bid, ask


@njit(cache=True, nogil=True)
def _move_window(depth, tree, c, mean, rng):  # type: ignore[no-untyped-def]
    """Put the window around the middle of the best prices (around the one
    best price if the other side of the window is empty).  Returns whether the
    window moved."""
    n = depth.shape[0]
    bid, ask = c[_BID], c[_ASK]
    if bid >= 0 and ask < n:
        centre = (bid + ask) // 2
    elif ask < n:
        centre = ask
    elif bid >= 0:
        centre = bid
    else:
        return False
    shift = centre - n // 2
    if shift == 0:
        return False
    if shift > 0:
        for j in range(n):
            depth[j] = depth[j + shift] if j + shift < n else poisson(rng, mean)
    else:
        for j in range(n - 1, -1, -1):
            depth[j] = depth[j + shift] if j + shift >= 0 else poisson(rng, mean)
    tree[:] = 0
    c[_ORDERS] = 0
    for j in range(n):
        if depth[j]:
            _add(tree, j, depth[j])
            c[_ORDERS] += depth[j]
    # levels up to the old best bid hold buy orders, levels from the old best ask sell orders;
    # levels that entered at the bottom lie below the first, at the top above the second
    bid = min(bid - shift, n - 1)
    while bid >= 0 and depth[bid] == 0:
        bid -= 1
    ask = max(ask - shift, 0)
    while ask < n and depth[ask] == 0:
        ask += 1
    c[_BID], c[_ASK] = bid, ask
    c[_OFFSET] += shift
    c[_MOVED] += 1
    return True


@njit(cache=True, nogil=True)
def book_events(n_events, until, market, per_level, cancel, margin, depth, tree, top, c, f, rng):  # type: ignore[no-untyped-def]
    """Let up to ``n_events`` events happen, stopping at the time ``until``.

    ``market`` is the rate of market orders (both sides together), ``per_level``
    the rate of limit orders of one side on one level and ``cancel`` the rate
    at which one stored order is cancelled.  ``depth[j]`` is the number of
    orders on level j of the window; ``c[_BID]`` and ``c[_ASK]`` are the levels
    of the best bid and ask, -1 and the number of levels when that side of the
    window is empty.  ``tree`` is a binary indexed tree over ``depth``.  The
    window follows the prices when ``margin`` is not negative: it moves when a
    best price is fewer than ``margin`` levels from an edge.  Returns True if
    the time limit stopped the events.
    """
    n = depth.shape[0]
    mean = per_level / cancel
    moves = 0
    for _ in range(n_events):
        bid, ask = c[_BID], c[_ASK]
        rate_buy = per_level * ask
        rate_sell = per_level * (n - 1 - bid)
        total = market + rate_buy + rate_sell + cancel * c[_ORDERS]
        wait = exponential(rng, total)
        if f[_NOW] + wait >= until:
            f[_SPREAD] += (until - f[_NOW]) * (ask - bid)
            f[_NOW] = until
            return True
        f[_SPREAD] += wait * (ask - bid)
        f[_NOW] += wait
        c[_EVENTS] += 1
        u = uniform(rng) * total
        if u < market:
            c[_MARKET] += 1
            if u < 0.5 * market:  # a market buy order takes one sell order at the best ask
                if ask < n:
                    depth[ask] -= 1
                    _add(tree, ask, -1)
                    c[_ORDERS] -= 1
                    while ask < n and depth[ask] == 0:
                        ask += 1
                else:
                    c[_UNFILLED] += 1
            elif bid >= 0:  # a market sell order takes one buy order at the best bid
                depth[bid] -= 1
                _add(tree, bid, -1)
                c[_ORDERS] -= 1
                while bid >= 0 and depth[bid] == 0:
                    bid -= 1
            else:
                c[_UNFILLED] += 1
        elif u < market + rate_buy + rate_sell:
            c[_LIMIT] += 1
            if u < market + rate_buy:  # a limit buy order on a level below the best ask
                j = min(int((u - market) / per_level), ask - 1)
                if j > bid:
                    bid = j
            else:  # a limit sell order on a level above the best bid
                j = min(bid + 1 + int((u - market - rate_buy) / per_level), n - 1)
                if j < ask:
                    ask = j
            depth[j] += 1
            _add(tree, j, 1)
            c[_ORDERS] += 1
        else:
            c[_CANCEL] += 1
            j = _locate(tree, min(int(uniform(rng) * c[_ORDERS]), c[_ORDERS] - 1), top)
            depth[j] -= 1
            _add(tree, j, -1)
            c[_ORDERS] -= 1
            if j == bid:
                while bid >= 0 and depth[bid] == 0:
                    bid -= 1
            elif j == ask:
                while ask < n and depth[ask] == 0:
                    ask += 1
        if c[_BID] >= 0 and c[_ASK] < n and bid >= 0 and ask < n:
            change = 0.5 * (bid + ask - c[_BID] - c[_ASK])
            if change != 0.0:
                c[_CHANGES] += 1
                f[_SQUARES] += change * change
                f[_PRODUCTS] += change * f[_LAST]
                f[_LAST] = change
        else:
            f[_LAST] = 0.0
        c[_BID], c[_ASK] = bid, ask
        if margin >= 0 and (bid < margin or ask > n - 1 - margin) and _move_window(depth, tree, c, mean, rng):
            moves += 1
            if moves >= _MOVES_PER_CALL:
                return False
    return False


class OrderBookEngine(SteppedEngine):
    """Engine E9 for :class:`~unde.spec.OrderBookRule` (see the module docstring)."""

    code = "E9"
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, OrderBookRule)
        for name in (rule.market_rate, rule.limit_density, rule.cancel_rate, rule.order_size, rule.tick):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be greater than 0")
        levels = float(params[rule.levels])
        if levels != int(levels) or not 16 <= levels <= MAX_LEVELS:
            raise ValueError(f"{spec.id}: {rule.levels} must be a whole number between 16 and {MAX_LEVELS}")
        mu, alpha = float(params[rule.market_rate]), float(params[rule.limit_density])
        delta, sigma = float(params[rule.cancel_rate]), float(params[rule.order_size])
        tick = float(params[rule.tick])
        mean = alpha * tick / (sigma * delta)
        if levels * mean < MIN_MEAN_ORDERS:
            raise ValueError(
                f"{spec.id}: the price window would hold only {levels * mean:.3g} orders on average "
                f"(at least {MIN_MEAN_ORDERS:.0f} are needed for both sides of the book to exist); "
                f"use more {rule.levels}")
        # the source's approximation of the mean spread, used only to size the window
        spread = mu / alpha * (0.28 + 1.86 * (sigma * delta / mu) ** 0.75)
        if levels * tick < MIN_SPREADS * spread:
            raise ValueError(
                f"{spec.id}: the price window ({levels * tick:.3g}) must be at least {MIN_SPREADS:.0f} "
                f"times the expected spread (about {spread:.3g}); use more {rule.levels} or a larger "
                f"{rule.tick}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, OrderBookRule)
        mu, alpha = float(params[rule.market_rate]), float(params[rule.limit_density])
        delta, sigma = float(params[rule.cancel_rate]), float(params[rule.order_size])
        tick, levels = float(params[rule.tick]), int(float(params[rule.levels]))
        top = 1
        while top * 2 <= levels:
            top *= 2
        return {"market": mu / sigma, "per_level": alpha * tick / sigma, "cancel": delta, "tick": tick,
                "levels": levels, "top": top, "price_scale": mu / alpha, "size": sigma}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("bid-ask spread", "mid price", "orders in the price window")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = seed_state(np.uint64(state.seed))
        depth = np.zeros(c["levels"], np.int64)
        tree = np.zeros(c["levels"] + 1, np.int64)
        counters = np.zeros(_N_COUNTERS, np.int64)
        fill_book(depth, tree, counters, c["per_level"] / c["cancel"], rng)
        state.data.update(rng=rng, depth=depth, tree=tree, counters=counters,
                          reals=np.zeros(_N_REALS, np.float64), spread_integral=[0.0])

    def _mid(self, state: SteppedState) -> float:
        """Mid price relative to the middle of the starting window."""
        c, k = state.compiled.data, state.data["counters"]
        return float((0.5 * (k[_BID] + k[_ASK]) + k[_OFFSET] - c["levels"] // 2) * c["tick"])

    def _row(self, state: SteppedState) -> list[float]:
        c, k = state.compiled.data, state.data["counters"]
        return [float((k[_ASK] - k[_BID]) * c["tick"]), self._mid(state), float(k[_ORDERS])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        until = math.inf if stop.max_time is None else float(stop.max_time)
        book_events(EVENTS_PER_STEP, until, c["market"], c["per_level"], c["cancel"], c["levels"] // 4,
                    d["depth"], d["tree"], c["top"], d["counters"], d["reals"], d["rng"])
        state.time = float(d["reals"][_NOW])
        d["spread_integral"].append(float(d["reals"][_SPREAD]) * c["tick"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        k, f = d["counters"], d["reals"]
        steps = len(state.rows) - 1
        half = steps // 2
        span = state.times[steps] - state.times[half]
        late = ((d["spread_integral"][steps] - d["spread_integral"][half]) / span
                if span > 0.0 else float("nan"))
        return {
            "time": float(f[_NOW]), "events": int(k[_EVENTS]),
            "mean_spread": float(f[_SPREAD] * c["tick"] / f[_NOW]) if f[_NOW] > 0.0 else float("nan"),
            "mean_spread_late": float(late),
            "mean_spread_late_scaled": float(late / c["price_scale"]),
            "spread": float((k[_ASK] - k[_BID]) * c["tick"]), "mid_price": self._mid(state),
            "orders_in_window": int(k[_ORDERS]),
            "market_orders": int(k[_MARKET]), "market_orders_unfilled": int(k[_UNFILLED]),
            "limit_orders": int(k[_LIMIT]), "cancellations": int(k[_CANCEL]),
            "mid_price_changes": int(k[_CHANGES]),
            "mid_price_change_autocorrelation": (float(f[_PRODUCTS] / f[_SQUARES]) if f[_SQUARES] > 0.0
                                                 else float("nan")),
            "window_moves": int(k[_MOVED]),
        }

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The book at the end of the run: price of every level relative to the
        mid price, and the shares waiting there (negative for buy orders)."""
        c, d = state.compiled.data, state.data
        k = d["counters"]
        levels = np.arange(c["levels"], dtype=np.float64)
        signed = np.where(levels <= k[_BID], -d["depth"], d["depth"]).astype(np.float64)
        return {"book_price": (levels - 0.5 * (k[_BID] + k[_ASK])) * c["tick"],
                "book_shares": signed * c["size"]}
