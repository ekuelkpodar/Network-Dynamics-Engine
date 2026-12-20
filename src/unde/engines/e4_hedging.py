"""Engine E4, the dynamic-hedging feedback of Frey and Stremme
(Mathematical Finance 7 (1997) 351-374).

Executes :class:`~unde.spec.HedgingFeedbackRule` with no network: the
market is a continuum of traders, a share ``weight_param`` of whom
follow Black-Scholes replication strategies, and the rest of whom
absorb their trades at a finite elasticity.

The source's result is that in the limit of continuous trading the
price of the underlying is still a diffusion, but with the volatility
of Eq. 3.15,

    eta v(sigma, x),   v = (1 - rho phi) / (1 - rho phi - rho Gamma),

where ``phi`` is the hedge demand of Eq. 4.18 -- a mixture of
Black-Scholes deltas over a distribution of strikes and maturities --
and ``Gamma = x dphi/dx`` is how steeply that demand rises with the
price.  Both are computed by :mod:`unde.analytic_hedging`.

The engine does two things with that volatility.  It walks a price
grid and reports the whole volatility surface, which is the source's
Figs. 1-2 and Table 1; and it runs one path of the feedback diffusion,
hedging a single call option along it with a self-financing
Black-Scholes portfolio, so that the tracking error of Proposition 4.2
can be watched as it accrues.  The run reports both the realised error
(the hedge portfolio less the option's value) and the integral of the
Eq. 4.20 rate, which is what the proposition says it converges to.

By default the hedge is run at the super-volatility of Definition 4.3,
the smallest input volatility that is never below the market
volatility it produces, so the integrand is non-negative everywhere
and the replicating portfolio covers the payoff.  With
``reference_input`` set the hedge is run at the reference volatility
instead, which is the mistake the source warns about: the market is
more volatile than the hedge assumes and the portfolio falls short.
With ``no_program_traders`` set nobody hedges, the feedback is gone
and the price is an ordinary geometric Brownian motion.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_hedging import (
    hedging_bound,
    hedging_call,
    hedging_delta,
    hedging_demand,
    hedging_gamma,
    hedging_prices,
    hedging_super_volatility,
    hedging_tracking_rate,
    hedging_volatility,
)
from ..run.config import InitSpec, StopSpec
from ..spec import HedgingFeedbackRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("reference", "weight", "centre", "spread", "maturity", "static", "strike",
         "start", "step", "block")


class HedgingFeedbackEngine(SteppedEngine):
    """Engine E4 for the dynamic-hedging feedback (see the module docstring)."""

    code = "E4"
    default_max_steps = 50
    substrate_kinds = ("none",)
    time_label = "Years"

    def _values(self, params: dict[str, Any], rule: HedgingFeedbackRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, HedgingFeedbackRule)
        v = self._values(params, rule)
        if v["reference"] <= 0.0:
            raise ValueError(f"{spec.id}: the reference volatility must be positive")
        if not 0.0 <= v["weight"] < 1.0:
            raise ValueError(f"{spec.id}: the program traders' share of the market is a "
                             "share, and cannot be the whole of it")
        if v["centre"] <= 0.0 or v["strike"] <= 0.0 or v["start"] <= 0.0:
            raise ValueError(f"{spec.id}: the strike prices and the starting price must be "
                             "positive")
        if v["spread"] <= 0.0:
            raise ValueError(f"{spec.id}: the book needs a positive spread of strikes; a "
                             "single strike is the source's degenerate case, in which the "
                             "feedback is unbounded")
        if v["maturity"] <= 0.0:
            raise ValueError(f"{spec.id}: the longest hedged maturity must be positive")
        if v["static"] < 0.0:
            raise ValueError(f"{spec.id}: the statically held share cannot be negative")
        if v["step"] <= 0.0 or v["block"] < v["step"]:
            raise ValueError(f"{spec.id}: the step must be positive and no longer than the "
                             "time between recorded rows")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, HedgingFeedbackRule)
        v = self._values(params, rule)
        if rule.no_program_traders:
            v = {**v, "weight": 0.0}
        life = v["maturity"]
        if v["weight"] <= 0.0:
            inputs = v["reference"]
        elif rule.reference_input:
            inputs = v["reference"]
        else:
            inputs = hedging_super_volatility(v["reference"], v["weight"], v["centre"],
                                              v["spread"], v["maturity"], v["static"])
        return {**v, "input": float(inputs), "life": life,
                "super": float(hedging_super_volatility(
                    v["reference"], v["weight"], v["centre"], v["spread"], v["maturity"],
                    v["static"])) if v["weight"] > 0.0 else float(v["reference"]),
                "bound": hedging_bound(v["spread"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("price", "market volatility", "hedge demand", "demand elasticity",
                "option value", "hedge portfolio", "tracking error", "predicted error")

    # ------------------------------------------------------------------ the surface

    def _market(self, c: dict[str, Any], price: float) -> float:
        if c["weight"] <= 0.0:
            return float(c["reference"])
        return float(c["reference"] * hedging_volatility(
            c["input"], price, c["weight"], c["centre"], c["spread"], c["maturity"],
            c["static"]))

    # ------------------------------------------------------------------ the run

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        price = c["start"]
        left = c["life"]
        value = hedging_call(c["input"], c["strike"], left, price)
        state.data.update(
            price=price, left=left, cash=value - hedging_delta(
                c["input"], c["strike"], left, price) * price,
            shares=hedging_delta(c["input"], c["strike"], left, price),
            predicted=0.0, t=0.0, rng=generator(state.seed))

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        price, left = float(d["price"]), float(d["left"])
        demand, slope = (hedging_demand(c["input"], price, c["centre"], c["spread"],
                                        c["maturity"], c["static"])
                         if c["weight"] > 0.0 else (0.0, 0.0))
        value = hedging_call(c["input"], c["strike"], left, price)
        portfolio = float(d["cash"]) + float(d["shares"]) * price
        return [price, self._market(c, price), demand, slope, value, portfolio,
                portfolio - value, float(d["predicted"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        dt = c["step"]
        left_in_block = min(c["block"], float(d["left"]))
        while left_in_block > 1e-15:
            step = min(dt, left_in_block)
            price, left = float(d["price"]), float(d["left"])
            market = self._market(c, price)
            d["predicted"] = float(d["predicted"]) + step * hedging_tracking_rate(
                c["input"], c["reference"], price, c["weight"], c["centre"], c["spread"],
                c["maturity"], c["strike"], left, c["static"])
            shock = float(d["rng"].normal(0.0, math.sqrt(step)))
            moved = price * math.exp(-0.5 * market * market * step + market * shock)
            # the hedge is self-financing: the cash account absorbs each rebalancing
            d["price"] = moved
            d["left"] = max(left - step, 0.0)
            held = hedging_delta(c["input"], c["strike"], float(d["left"]), moved)
            d["cash"] = float(d["cash"]) + (float(d["shares"]) - held) * moved
            d["shares"] = held
            left_in_block -= step
            d["t"] = float(d["t"]) + step
        state.time = float(d["t"])
        if float(d["left"]) <= 1e-15:
            return "the hedged option has expired"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        price = float(d["price"])
        portfolio = float(d["cash"]) + float(d["shares"]) * price
        payoff = max(price - c["strike"], 0.0)
        grid = hedging_prices(c["centre"])
        ratios = [self._market(c, float(x)) / c["reference"] for x in grid]
        slopes = [hedging_demand(c["input"], float(x), c["centre"], c["spread"],
                                 c["maturity"], c["static"])[1] for x in grid]
        return {
            "input_volatility": float(c["input"]),
            "super_volatility": float(c["super"]),
            "reference_volatility": float(c["reference"]),
            "hedges_above_the_market": bool(c["input"] >= max(ratios) * c["reference"]
                                            - 1e-9),
            "hedge_covers_payoff": bool(float(d["predicted"]) >= -1e-12),
            "max_volatility_ratio": float(max(ratios)),
            "min_volatility_ratio": float(min(ratios)),
            "max_elasticity": float(max(slopes)),
            "elasticity_bound": float(c["bound"]),
            "bound_holds": bool(max(slopes) <= c["bound"] + 1e-9),
            "price": price,
            "payoff": float(payoff),
            "hedge_portfolio": float(portfolio),
            "tracking_error": float(portfolio - payoff),
            "predicted_error": float(d["predicted"]),
            "expired": bool(float(d["left"]) <= 1e-15),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The source's Fig. 1: the volatility and the hedge demand against the price."""
        c = state.compiled.data
        grid = hedging_prices(c["centre"], 61)
        return {
            "price": np.asarray(grid, dtype=np.float64),
            "market volatility": np.asarray([self._market(c, float(x)) for x in grid],
                                            dtype=np.float64),
            "volatility ratio": np.asarray(
                [self._market(c, float(x)) / c["reference"] for x in grid],
                dtype=np.float64),
            "hedge demand": np.asarray(
                [hedging_demand(c["input"], float(x), c["centre"], c["spread"],
                                c["maturity"], c["static"])[0] for x in grid],
                dtype=np.float64),
            "demand elasticity": np.asarray(
                [hedging_demand(c["input"], float(x), c["centre"], c["spread"],
                                c["maturity"], c["static"])[1] for x in grid],
                dtype=np.float64),
            "option gamma": np.asarray(
                [hedging_gamma(c["input"], c["strike"], c["life"], float(x)) for x in grid],
                dtype=np.float64),
        }
