"""Engine E4, one retailer under an order-up-to policy with demand that is
correlated from period to period (Lee, Padmanabhan and Whang 1997, Sec. 3.1).

Executes :class:`~unde.spec.OrderUpToRule`.  The model has no network: it is
one retailer and the supplier the retailer orders from.

*Demand.*  D_t = d + rho D_(t-1) + u_t, the u_t independent and normal with
mean 0 and standard deviation sigma.

*One period t* (the source's timing: the order is decided at the start of
the period, from the demands seen so far; the demand of the period comes
last):

    z_t = D_(t-1) + a (D_(t-1) - D_(t-2)),      (Eq. 3.3)
    a = rho (1 - rho^(nu+1)) / (1 - rho),

then D_t is drawn.  The order is the amount that brings stock on hand plus
stock on order to the order-up-to level of Eq. 3.2; the constant part of
that level (the safety stock, set by the costs) cancels in the difference of
two levels and is not simulated.  As in the source an order can be negative
(stock is returned at no cost), and the demand is not kept from being
negative; both are counted.

*Start.*  The source's variances are those of the demand in its long-run
(stationary) state, so the two demands before period 0 are drawn from it:
D_(-2) normal with mean d / (1 - rho) and variance sigma^2 / (1 - rho^2),
then D_(-1) by the recursion.  Period 0 is the state a run starts in; every
step is one further period, and the run ends ('absorbed') after ``periods``
steps.

The variances reported are mean squared distances from the known long-run
mean d / (1 - rho) over the periods so far (periods 0 to t), so that they
estimate the source's variances without the bias of a sample mean.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..analytic_supply import (
    correlated_demand_mean,
    correlated_demand_variance,
    order_up_to_amplification,
    order_up_to_order_variance,
    order_up_to_signal_weight,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, OrderUpToRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: longest run in periods (one recorded row per period)
MAX_PERIODS = 200_000
#: longest lead time in periods
MAX_LEAD_TIME = 1000


def order_quantity(last: float, before: float, weight: float) -> float:
    """The order of Eq. 3.3 from the last two demands and the factor a."""
    return last + weight * (last - before)


class OrderUpToEngine(SteppedEngine):
    """Engine E4 for :class:`~unde.spec.OrderUpToRule` (see the module docstring)."""

    code = "E4"
    #: more than the longest run (``MAX_PERIODS`` steps)
    default_max_steps = 1_000_000
    time_label = "Period"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, OrderUpToRule)
        rho = float(params[rule.correlation])
        if not -1.0 < rho < 1.0:
            raise ValueError(f"{spec.id}: {rule.correlation} must lie strictly between -1 and 1")
        if not float(params[rule.noise]) >= 0.0:
            raise ValueError(f"{spec.id}: {rule.noise} must be 0 or more")
        if not math.isfinite(float(params[rule.mean])):
            raise ValueError(f"{spec.id}: {rule.mean} must be a number")
        nu = float(params[rule.lead_time])
        if nu != int(nu) or not 0 <= nu <= MAX_LEAD_TIME:
            raise ValueError(f"{spec.id}: {rule.lead_time} must be a whole number from 0 to {MAX_LEAD_TIME}")
        periods = float(params[rule.periods])
        if periods != int(periods) or not 1 <= periods <= MAX_PERIODS:
            raise ValueError(f"{spec.id}: {rule.periods} must be a whole number from 1 to {MAX_PERIODS}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, OrderUpToRule)
        d, rho = float(params[rule.mean]), float(params[rule.correlation])
        sigma, nu = float(params[rule.noise]), int(params[rule.lead_time])
        return {"d": d, "rho": rho, "sigma": sigma, "nu": nu, "periods": int(params[rule.periods]),
                "weight": order_up_to_signal_weight(rho, nu),
                "level": correlated_demand_mean(d, rho),
                "demand_variance": correlated_demand_variance(rho, sigma),
                "order_variance": order_up_to_order_variance(rho, sigma, nu),
                "amplification": order_up_to_amplification(rho, nu)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("demand", "order")

    def _period(self, state: SteppedState) -> None:
        """Place the order of the next period, then draw its demand."""
        c, s = state.compiled.data, state.data
        order = order_quantity(s["last"], s["before"], c["weight"])
        demand = c["d"] + c["rho"] * s["last"] + c["sigma"] * float(s["rng"].standard_normal())
        s["before"], s["last"], s["order"] = s["last"], demand, order
        s["n"] += 1
        s["sum_demand"] += demand
        s["sum_order"] += order
        s["sq_demand"] += (demand - c["level"]) ** 2
        s["sq_order"] += (order - c["level"]) ** 2
        s["negative_demands"] += demand < 0.0
        s["negative_orders"] += order < 0.0

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        before = c["level"] + math.sqrt(c["demand_variance"]) * float(rng.standard_normal())
        last = c["d"] + c["rho"] * before + c["sigma"] * float(rng.standard_normal())
        state.data.update(rng=rng, before=before, last=last, order=math.nan, n=0, sum_demand=0.0,
                          sum_order=0.0, sq_demand=0.0, sq_order=0.0, negative_demands=0,
                          negative_orders=0)
        self._period(state)  # period 0

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["last"]), float(state.data["order"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        periods = state.compiled.data["periods"]
        if state.step >= periods:
            return "absorbed"
        self._period(state)
        state.time = float(state.step + 1)
        return "absorbed" if state.step + 1 >= periods else None

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.data["periods"]) // max(int(n_frames), 1))

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, s = state.compiled.data, state.data
        n = int(s["n"])
        demand_variance, order_variance = s["sq_demand"] / n, s["sq_order"] / n
        return {"periods": n,
                "demand_mean": s["sum_demand"] / n, "order_mean": s["sum_order"] / n,
                "demand_variance": demand_variance, "order_variance": order_variance,
                "variance_ratio": order_variance / demand_variance if demand_variance > 0.0 else math.nan,
                "signal_weight": c["weight"], "long_run_mean": c["level"],
                "demand_variance_theory": c["demand_variance"],
                "order_variance_theory": c["order_variance"],
                "variance_ratio_theory": c["amplification"],
                "negative_demands": int(s["negative_demands"]),
                "negative_orders": int(s["negative_orders"])}

    def node(self, state: SteppedState) -> dict[str, np.ndarray[Any, Any]]:
        return {}


__all__ = ["MAX_LEAD_TIME", "MAX_PERIODS", "OrderUpToEngine", "order_quantity"]
