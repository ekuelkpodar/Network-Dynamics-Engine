"""Engine E4, the locally linear latent order book of Donier, Bonart,
Mastromatteo and Bouchaud (Quantitative Finance 15 (2015) 1109-1121).

Executes :class:`~unde.spec.LatentBookRule` with no network: the state
is a density on the price axis, not on nodes.

The field integrated is the source's ``phi`` -- the density of latent
buy intentions less that of latent sell intentions -- in the frame of
the unimpacted price.  Its zero is the price.  Away from the price the
book is the stationary linear one of Eq. 6, with slope minus the
latent liquidity; close to it, a meta-order deposits an extra flow of
orders exactly at the price, which is the source's Eq. 7.

The engine integrates Eq. 7 directly rather than solving the integral
equation of Eq. 9, which the source itself recommends (its footnote 6)
for anything but a constant trading rate: an explicit diffusion step
for the book, a point source at the current price, and the price read
back off the field by interpolating its zero.  The price it gives is
therefore a solution of Eq. 9 whatever the schedule.

At a constant rate the price should be the exact square-root solution
``y = A sqrt(D t)`` of Eq. 12, so the run reports the amplitude it
measures against that equation, which is how the square-root impact
law of Eq. 15 is checked.  After the meta-order ends the impact decays
(Eq. 17); with ``reversal`` set the meta-order turns round instead,
which lays bare how little liquidity a fast execution leaves behind
the price; with ``front_loaded`` set the same volume is traded on a
schedule that starts at twice the rate and ramps to nothing, which is
the path independence of Eq. 19.

Along the way it also reports the volume-weighted bid and ask of Eq.
11 -- how far from the price a given volume could be filled on either
side -- which is where the asymmetry a meta-order leaves behind it
shows up, and the running cost of the execution, which Section VIII
proves cannot be negative on a closed round trip.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_llob import (
    llob_amplitude,
    llob_deposition,
    llob_impact,
    llob_impact_limits,
    llob_liquidity,
    llob_path_impact,
    llob_reversal_time,
    llob_stationary_shape,
    llob_volume_price,
    llob_width,
)
from ..run.config import InitSpec, StopSpec
from ..spec import LatentBookRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("diffusion", "current", "cancellation", "intensity", "duration", "probe", "span",
         "cells", "step", "block")


class LatentBookEngine(SteppedEngine):
    """Engine E4 for the latent order book (see the module docstring)."""

    code = "E4"
    default_max_steps = 40
    substrate_kinds = ("none",)
    time_label = "Days"

    def _values(self, params: dict[str, Any], rule: LatentBookRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LatentBookRule)
        v = self._values(params, rule)
        if v["diffusion"] <= 0.0 or v["current"] <= 0.0:
            raise ValueError(f"{spec.id}: the diffusion constant and the transacted current "
                             "must be positive")
        if v["cancellation"] <= 0.0:
            raise ValueError(f"{spec.id}: the cancellation rate must be positive")
        if v["intensity"] <= 0.0:
            raise ValueError(f"{spec.id}: the meta-order must trade at a positive rate")
        if v["duration"] <= 0.0:
            raise ValueError(f"{spec.id}: the meta-order must last a positive time")
        if v["probe"] <= 0.0:
            raise ValueError(f"{spec.id}: the volume the bid and ask are quoted for must be "
                             "positive")
        if v["span"] <= 0.0 or v["cells"] < 16:
            raise ValueError(f"{spec.id}: the book needs a positive half-width and at least "
                             "sixteen cells")
        if v["step"] <= 0.0 or v["block"] < v["step"]:
            raise ValueError(f"{spec.id}: the step must be positive and no longer than the "
                             "time between recorded rows")
        gap = 2.0 * v["span"] / float(int(v["cells"]))
        if v["step"] > 0.5 * gap * gap / v["diffusion"]:
            raise ValueError(
                f"{spec.id}: the explicit diffusion step is unstable at this resolution; "
                f"the step must not exceed {0.5 * gap * gap / v['diffusion']:.3g}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LatentBookRule)
        v = self._values(params, rule)
        cells = int(v["cells"])
        gap = 2.0 * v["span"] / cells
        grid = np.linspace(-v["span"] + 0.5 * gap, v["span"] - 0.5 * gap, cells)
        liquidity = llob_liquidity(v["current"], v["diffusion"])
        volume = v["intensity"] * v["current"] * v["duration"]
        return {**v, "cells": cells, "gap": gap, "grid": grid, "liquidity": liquidity,
                "rate": v["intensity"] * v["current"], "volume": volume,
                "amplitude": llob_amplitude(v["intensity"]),
                "impact": llob_impact(v["intensity"], volume, v["current"], v["diffusion"]),
                "limits": llob_impact_limits(v["intensity"], volume, v["current"],
                                             v["diffusion"]),
                "path_impact": llob_path_impact(volume, v["current"], v["diffusion"]),
                "reversal": llob_reversal_time(v["intensity"], v["duration"]),
                "width": llob_width(v["diffusion"], v["cancellation"]),
                "deposition": llob_deposition(v["current"], v["diffusion"],
                                              v["cancellation"]),
                "reverses": bool(rule.reversal), "ramped": bool(rule.front_loaded)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("price", "trading rate", "traded volume", "bid", "ask", "book slope",
                "execution cost", "square-root prediction")

    # ------------------------------------------------------------------ the schedule

    def _rate(self, c: dict[str, Any], t: float) -> float:
        """The signed trading intensity m_t of the meta-order at time ``t``."""
        span = c["duration"]
        if t < span:
            if c["ramped"]:
                return float(2.0 * c["rate"] * (1.0 - t / span))
            return float(c["rate"])
        if c["reverses"] and t < 2.0 * span:
            if c["ramped"]:
                return float(-2.0 * c["rate"] * (1.0 - (t - span) / span))
            return float(-c["rate"])
        return 0.0

    # ------------------------------------------------------------------ the book

    def _price(self, c: dict[str, Any], book: NDArray[Any]) -> float:
        """The zero of phi, interpolated between the two cells that bracket it."""
        grid = c["grid"]
        sign = np.sign(book)
        crossings = np.nonzero(sign[:-1] > 0.0)[0]
        if crossings.size == 0:
            return float(grid[0])
        i = int(crossings[-1])
        if i + 1 >= grid.size:
            return float(grid[-1])
        left, right = float(book[i]), float(book[i + 1])
        if left == right:
            return float(grid[i])
        return float(grid[i] + (grid[i + 1] - grid[i]) * left / (left - right))

    def _quotes(self, c: dict[str, Any], book: NDArray[Any], price: float,
                ) -> tuple[float, float]:
        """y_t^-(q) and y_t^+(q) of Eq. 11: where a volume ``probe`` could be filled."""
        grid, gap, probe = c["grid"], c["gap"], c["probe"]
        below = grid < price
        buys = np.cumsum((np.maximum(book, 0.0) * gap)[below][::-1])
        sells = np.cumsum((np.maximum(-book, 0.0) * gap)[~below])
        bid = price
        if buys.size and buys[-1] >= probe:
            bid = float(grid[below][::-1][int(np.searchsorted(buys, probe))])
        ask = price
        if sells.size and sells[-1] >= probe:
            ask = float(grid[~below][int(np.searchsorted(sells, probe))])
        return (bid, ask)

    # ------------------------------------------------------------------ the run

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(book=np.asarray(-c["liquidity"] * c["grid"], dtype=np.float64),
                          t=0.0, traded=0.0, cost=0.0, crossed=-1.0, peak=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        book = d["book"]
        price = self._price(c, book)
        bid, ask = self._quotes(c, book, price)
        t = float(d["t"])
        slope = float(np.gradient(book, c["gap"])[int(np.searchsorted(c["grid"], price))]) \
            if 0 < np.searchsorted(c["grid"], price) < c["cells"] - 1 else -c["liquidity"]
        predicted = float(c["amplitude"] * math.sqrt(c["diffusion"] * min(t, c["duration"])))
        return [price, self._rate(c, t), float(d["traded"]), bid, ask, slope,
                float(d["cost"]), predicted]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        gap, dt, diffusion = c["gap"], c["step"], c["diffusion"]
        grid, liquidity = c["grid"], c["liquidity"]
        left = c["block"]
        book = d["book"]
        ratio = diffusion * dt / (gap * gap)
        while left > 1e-15:
            step = min(dt, left)
            scale = diffusion * step / (gap * gap) if step != dt else ratio
            inner = book.copy()
            inner[1:-1] = book[1:-1] + scale * (book[2:] - 2.0 * book[1:-1] + book[:-2])
            inner[0] = -liquidity * grid[0]
            inner[-1] = -liquidity * grid[-1]
            price = self._price(c, inner)
            rate = self._rate(c, float(d["t"]))
            if rate != 0.0:
                i = int(np.searchsorted(grid, price))
                i = min(max(i, 1), c["cells"] - 1)
                share = (price - grid[i - 1]) / gap
                inner[i - 1] += rate * step * (1.0 - share) / gap
                inner[i] += rate * step * share / gap
                d["traded"] = float(d["traded"]) + abs(rate) * step
                d["cost"] = float(d["cost"]) + rate * step * price
            book = inner
            d["t"] = float(d["t"]) + step
            if float(d["t"]) <= c["duration"]:
                d["peak"] = max(float(d["peak"]), self._price(c, book))
            elif float(d["crossed"]) < 0.0 and c["reverses"] \
                    and self._price(c, book) <= 0.0:
                d["crossed"] = float(d["t"]) - c["duration"]
            left -= step
        d["book"] = book
        state.time = float(d["t"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        book = d["book"]
        price = self._price(c, book)
        bid, ask = self._quotes(c, book, price)
        measured = float(d["peak"] / math.sqrt(c["diffusion"] * c["duration"]))
        slow, fast = c["limits"]
        return {
            "impact": float(d["peak"]),
            "predicted_impact": float(c["impact"]),
            "amplitude": measured,
            "predicted_amplitude": float(c["amplitude"]),
            "slow_limit": float(slow),
            "fast_limit": float(fast),
            "path_impact": float(c["path_impact"]),
            "square_root_law": bool(abs(measured - c["amplitude"])
                                    < 0.05 * max(c["amplitude"], 1e-12)),
            "price": price,
            "decayed": float(price / d["peak"]) if d["peak"] > 0.0 else 0.0,
            "bid": bid,
            "ask": ask,
            "bid_distance": float(price - bid),
            "ask_distance": float(ask - price),
            "quote_asymmetry": float((price - bid) / (ask - price)) if ask > price else 0.0,
            "equilibrium_quote": float(llob_volume_price(c["probe"], c["current"],
                                                         c["diffusion"])),
            "traded": float(d["traded"]),
            "volume": float(c["volume"]),
            "cost": float(d["cost"]),
            "manipulation_free": bool(d["cost"] >= -1e-9),
            "reversal_time": float(d["crossed"]),
            "predicted_reversal_time": float(c["reversal"]),
            "liquidity": float(c["liquidity"]),
            "linear_width": float(c["width"]),
            "deposition": float(c["deposition"]),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The book as it stands, against the stationary shape of Eq. 4 it started from."""
        c, d = state.compiled.data, state.data
        grid = c["grid"]
        return {"price level": np.asarray(grid, dtype=np.float64),
                "book": np.asarray(d["book"], dtype=np.float64),
                "linear book": np.asarray(-c["liquidity"] * grid, dtype=np.float64),
                "stationary book": llob_stationary_shape(
                    np.asarray(grid, dtype=np.float64), c["current"], c["diffusion"],
                    c["cancellation"])}
