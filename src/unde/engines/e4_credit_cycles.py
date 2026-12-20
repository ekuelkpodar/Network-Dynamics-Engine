"""Engine E4, the credit cycle of Kiyotaki and Moore ('Credit Cycles',
Journal of Political Economy 105 (1997) 211-248).

Executes :class:`~unde.spec.CreditCyclesRule` with no network: the
economy is two sectors and a fixed stock of land.

A period is a quarter.  The state carried from one to the next is the
farmers' landholding and debt; the land price is a jump variable, so
it is not carried but chosen, and choosing it is the whole difficulty.
The system of Eqs. 12, 23 and 24 has one explosive root, so almost
every starting price sends the path off to a bubble or a crash; the
equilibrium is the single price that leaves it on the stable manifold.
The engine finds that price the way footnote 31 says the source does,
by shooting: it runs the nonlinear system forward from a trial price
for ``horizon`` periods and bisects on the trial until the path still
sits at the steady state at the end.  What follows is then the full
nonlinear path, not the linear approximation of Section III.

The run is a single unanticipated productivity shock ``shock`` in
period one, out of a steady state, which is the experiment the source
simulates in its Fig. 3.  Output is the farmers' tradable and
nontradable fruit plus the gatherers', whose production function the
source fixes only through its slope (see
:func:`~unde.analytic_credit_cycles.credit_cycles_output`).

With ``basic_model`` set the trees and the staggering of investment
are switched off -- no trees, every farmer investing every period --
which is Section II's model, where the response decays geometrically
instead of cycling.  With ``pegged_price`` set as well the land price
of the following period is held at its steady-state value, which is
the source's thought experiment of Eqs. 17'-18': it leaves the static
multiplier and removes the dynamic one.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_credit_cycles import (
    credit_cycles_basic_decay,
    credit_cycles_basic_impacts,
    credit_cycles_debt_ratios,
    credit_cycles_decay_rate,
    credit_cycles_land_impact,
    credit_cycles_manifold,
    credit_cycles_next_period,
    credit_cycles_output,
    credit_cycles_price_impact,
    credit_cycles_stability_bounds,
    credit_cycles_steady_state,
    credit_cycles_theta,
)
from ..run.config import InitSpec, StopSpec
from ..spec import CreditCyclesRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("interest", "durability", "investing", "productivity", "trees", "elasticity",
         "nontradable", "stock", "shock", "horizon", "rounds")


class CreditCyclesEngine(SteppedEngine):
    """Engine E4 for the credit-cycle model (see the module docstring)."""

    code = "E4"
    default_max_steps = 60
    substrate_kinds = ("none",)
    time_label = "Quarters"

    def _values(self, params: dict[str, Any], rule: CreditCyclesRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CreditCyclesRule)
        v = self._values(params, rule)
        if v["interest"] <= 1.0:
            raise ValueError(f"{spec.id}: the gross interest rate must exceed one, or the "
                             "land price of Eq. 25a is not defined")
        if not 0.0 < v["durability"] <= 1.0:
            raise ValueError(f"{spec.id}: the share of trees surviving a period lies in (0, 1]")
        if not 0.0 < v["investing"] <= 1.0:
            raise ValueError(f"{spec.id}: the share of farmers who can invest lies in (0, 1]")
        if v["productivity"] <= 0 or v["trees"] < 0 or v["elasticity"] <= 0:
            raise ValueError(f"{spec.id}: productivity and the supply elasticity must be "
                             "positive and the cost of trees cannot be negative")
        if v["nontradable"] < 0:
            raise ValueError(f"{spec.id}: the nontradable crop cannot be negative")
        if v["stock"] <= 1.0:
            raise ValueError(f"{spec.id}: the gatherers must be left some land, so the whole "
                             "stock must exceed the farmers' steady-state holding")
        if v["horizon"] < 2 or v["rounds"] < 1:
            raise ValueError(f"{spec.id}: the shooting needs a horizon of at least two "
                             "periods and at least one round of bisection")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, CreditCyclesRule)
        v = self._values(params, rule)
        basic = bool(rule.basic_model) or bool(rule.pegged_price)
        if basic:
            v = {**v, "trees": 0.0, "investing": 1.0}
        state = credit_cycles_steady_state(v["interest"], v["durability"], v["investing"],
                                           v["productivity"], v["trees"], v["elasticity"])
        if state["user_cost"] <= 0.0:
            raise ValueError(f"{spec.id}: the steady-state user cost of Eq. 25a is not "
                             "positive for these parameters")
        theta = credit_cycles_theta(state["user_cost"], v["trees"])
        return {**v, "basic": basic, "pegged": bool(rule.pegged_price), "theta": theta,
                **{f"steady_{k}": x for k, x in state.items()}}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("land price", "farmers' landholding", "farmers' debt", "user cost",
                "fruit output", "land price deviation", "landholding deviation",
                "debt deviation", "output deviation")

    # ------------------------------------------------------------------ the system

    def _period(self, c: dict[str, Any], land: float, debt: float, price: float,
             productivity: float) -> tuple[float, float, float, float]:
        """One period: the landholding, the debt, the next price and the price that ruled.

        The price that ruled is the one handed in, except under the
        peg, where it is not free: the next price is fixed, so this
        one follows from the market.
        """
        if not c["pegged"]:
            nxt, owed, after = credit_cycles_next_period(
                land, debt, price, productivity, c["interest"], c["durability"],
                c["investing"], c["trees"], c["steady_intercept"])
            return (nxt, owed, after, price)
        # Eqs. 17'-18': the next period's price is held at the steady state, so the
        # down payment is q_t - q*/R = u(K_t) and K_t solves a quadratic of its own.
        rest = c["steady_price"] / c["interest"]
        linear = -(c["steady_intercept"] + land)
        constant = -(productivity + rest - c["steady_intercept"]) * land + c["interest"] * debt
        disc = linear * linear - 4.0 * constant
        if disc < 0.0:
            raise ValueError("no landholding clears the market with the price pegged")
        nxt = 0.5 * (-linear + math.sqrt(disc))
        ruled = rest + nxt - c["steady_intercept"]
        return (nxt,
                c["interest"] * debt + ruled * (nxt - land) - productivity * land,
                c["steady_price"], ruled)

    def _shoot(self, c: dict[str, Any],
               trial: float) -> tuple[list[tuple[float, float, float]], int]:
        """The nonlinear path from a trial price, and which way it ran away.

        The verdict is +1 if the path ran away upwards, -1 if it ran
        away downwards or the land market gave out, and 0 if it stayed
        in the neighbourhood of the steady state for the whole
        horizon.
        """
        land, debt, price = c["steady_land"], c["steady_debt"], trial
        band = 100.0 * abs(c["shock"]) * c["steady_price"] + 1e-12
        out: list[tuple[float, float, float]] = []
        for step in range(int(c["horizon"])):
            extra = c["shock"] if step == 0 else 0.0
            try:
                land, debt, price, ruled = self._period(c, land, debt, price,
                                                     c["productivity"] + extra)
            except ValueError:
                return (out, -1)
            out.append((land, debt, ruled))
            if not math.isfinite(price):
                return (out, 1 if price > 0 else -1)
            if abs(price - c["steady_price"]) > band:
                return (out, 1 if price > c["steady_price"] else -1)
        gap = price - c["steady_price"]
        tiny = 1e-13 * c["steady_price"]
        return (out, 0 if abs(gap) <= tiny else (1 if gap > 0 else -1))

    def _trial_price(self, c: dict[str, Any]) -> float:
        """Bisect on the shock period's land price until the path comes back to rest.

        This is the shooting method of the source's footnote 31: of
        all the prices the market might name in the shock period, one
        leaves the economy at its steady state T periods later, and
        every other sends it off along the explosive root.  Because
        that root makes the price at the far end rise with the trial,
        bisection on the sign of what is left at the end finds it.
        """
        if c["pegged"]:
            # nothing to shoot for: the path is pinned by the peg itself
            return float(c["steady_price"])
        span = 100.0 * abs(c["shock"])
        low, high = c["steady_price"] * (1.0 - span), c["steady_price"] * (1.0 + span)
        for _ in range(int(c["rounds"])):
            mid = 0.5 * (low + high)
            if self._shoot(c, mid)[1] > 0:
                high = mid
            else:
                low = mid
        return float(0.5 * (low + high))

    # ------------------------------------------------------------------ the run

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        price = self._trial_price(c)
        state.data.update(land=c["steady_land"], debt=c["steady_debt"], price=price,
                          previous=c["steady_land"], period=0, extra=c["shock"])

    def _output(self, c: dict[str, Any], land: float, extra: float) -> float:
        total = credit_cycles_output(land, c["stock"] * c["steady_land"],
                                     c["steady_intercept"], c["productivity"],
                                     c["nontradable"], c["interest"])
        # a shock to productivity raises every crop of that period in proportion
        return float(total * (1.0 + extra / c["productivity"]))

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        if d["period"] == 0:
            land, debt, price = c["steady_land"], c["steady_debt"], c["steady_price"]
            output = self._output(c, c["steady_land"], 0.0)
        else:
            land, debt, price = d["land"], d["debt"], d["shown"]
            output = d["output"]
        steady_output = self._output(c, c["steady_land"], 0.0)
        return [price, land, debt, land - c["steady_intercept"], output,
                price / c["steady_price"] - 1.0, land / c["steady_land"] - 1.0,
                debt / c["steady_debt"] - 1.0, output / steady_output - 1.0]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        extra = c["shock"] if d["period"] == 0 else 0.0
        d["previous"] = d["land"]
        try:
            land, debt, price, shown = self._period(c, d["land"], d["debt"], d["price"],
                                                 c["productivity"] + extra)
        except ValueError:
            return "the land market no longer clears"
        d.update(land=land, debt=debt, price=price, shown=shown,
                 output=self._output(c, d["previous"], extra), period=d["period"] + 1)
        state.time = float(d["period"])
        if not math.isfinite(price) or abs(price / c["steady_price"] - 1.0) > 1.0:
            return "the land price has left the neighbourhood of the steady state"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        theta = c["theta"]
        aggregate, marginal = credit_cycles_debt_ratios(c["steady_price"], c["steady_land"],
                                                        c["steady_debt"], c["trees"],
                                                        c["interest"])
        first = self._shoot(c, self._trial_price(c))[0]
        land = np.asarray([x[0] for x in first], dtype=np.float64)
        debt = np.asarray([x[1] for x in first], dtype=np.float64)
        price = np.asarray([x[2] for x in first], dtype=np.float64)
        land_dev = land / c["steady_land"] - 1.0
        debt_dev = debt / c["steady_debt"] - 1.0
        peak = int(np.argmax(land_dev)) + 1
        after = np.nonzero(land_dev[peak:] < 0.0)[0]
        out = {
            "steady_user_cost": float(c["steady_user_cost"]),
            "steady_price": float(c["steady_price"]),
            "steady_land": float(c["steady_land"]),
            "steady_debt": float(c["steady_debt"]),
            "theta": float(theta),
            "aggregate_debt_ratio": float(aggregate),
            "marginal_debt_ratio": float(marginal),
            "price_impact": float(price[0] / c["steady_price"] - 1.0),
            "land_impact": float(land_dev[0]),
            "debt_impact": float(debt_dev[0]),
            "land_peak": float(land_dev.max()),
            "land_peak_period": peak,
            "debt_peak": float(debt_dev.max()),
            "debt_peak_period": int(np.argmax(debt_dev)) + 1,
            "half_cycle": int(after[0]) + peak + 1 if after.size else 0,
        }
        if c["basic"]:
            shock_price, shock_land = credit_cycles_basic_impacts(c["interest"],
                                                                  c["elasticity"], c["shock"])
            out.update(predicted_price_impact=float(shock_price),
                       predicted_land_impact=float(shock_land),
                       decay_factor=float(credit_cycles_basic_decay(c["elasticity"])),
                       measured_decay=float(land_dev[1] / land_dev[0]) if land_dev[0] else 0.0)
            if c["pegged"]:
                out["predicted_price_impact"] = float((c["interest"] - 1.0) / c["interest"]
                                                      * c["shock"] / c["elasticity"])
                out["predicted_land_impact"] = float(c["shock"])
        else:
            lower, upper = credit_cycles_stability_bounds(c["interest"], c["durability"],
                                                          c["investing"], theta)
            slope_land, slope_debt = credit_cycles_manifold(
                c["steady_price"], c["steady_land"], c["steady_debt"], c["steady_user_cost"],
                c["trees"], c["durability"], c["investing"], c["elasticity"])
            out.update(
                decay_rate=float(credit_cycles_decay_rate(c["interest"], c["durability"],
                                                          c["investing"], c["elasticity"],
                                                          theta)),
                lower_bound=float(lower), upper_bound=float(upper),
                oscillates=bool(lower < c["elasticity"] < upper),
                manifold_land=float(slope_land), manifold_debt=float(slope_debt),
                predicted_price_impact=float(credit_cycles_price_impact(
                    c["interest"], c["durability"], c["investing"], c["productivity"],
                    c["trees"], c["elasticity"], c["shock"])),
                predicted_land_impact=float(credit_cycles_land_impact(
                    c["interest"], c["durability"], c["investing"], c["productivity"],
                    c["trees"], c["elasticity"], theta, c["shock"])),
            )
        half = out["half_cycle"]
        if half > 1:
            steady = self._output(c, c["steady_land"], 0.0)
            rise = [self._output(c, float(x), 0.0) / steady - 1.0 for x in land[:half - 1]]
            fall = [self._output(c, float(x), 0.0) / steady - 1.0
                    for x in land[half - 1:2 * (half - 1)]]
            out["output_rise"] = float(sum(rise))
            out["output_fall"] = float(sum(fall))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c = state.compiled.data
        path = self._shoot(c, self._trial_price(c))[0]
        land = np.asarray([x[0] for x in path], dtype=np.float64)
        debt = np.asarray([x[1] for x in path], dtype=np.float64)
        return {"period": np.arange(1, land.size + 1, dtype=np.float64),
                "landholding deviation": land / c["steady_land"] - 1.0,
                "debt deviation": debt / c["steady_debt"] - 1.0}
