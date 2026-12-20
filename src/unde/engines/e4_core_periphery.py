"""Engine E4, Krugman's core-periphery model (P. Krugman, 'Increasing
Returns and Economic Geography', Journal of Political Economy 99
(1991) 483-499).

Executes :class:`~unde.spec.CorePeripheryRule` with no network: there
are two regions and nothing else.

The source has no dynamics of its own.  It solves the short run, in
which the division of the workers is given and the wages and price
indices settle, and then says that workers move towards the region
with the higher real wage.  The engine does exactly that: at every
step it solves Eqs. 11-18 for the share standing, reads the two real
wages off Eqs. 19-20, and moves the share towards the better one at

    df/dt = gamma f (1 - f) (omega_1 - omega_2),

the usual replicator form, which has the property the source asks of
it and nothing more: the share only moves when the real wages differ,
and it cannot leave [0, 1].

Whether the two regions converge on an even split or pull apart into
a core and a periphery turns on whether the real-wage gap grows or
shrinks with the share, which in turn is a contest between the home
market and the price index on one side and competition for the local
peasant market on the other.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_core_periphery import (
    core_periphery_defection_index,
    core_periphery_incomes,
    core_periphery_price_index,
    core_periphery_real_wage,
    core_periphery_sustain_point,
    core_periphery_wages,
)
from ..run.config import InitSpec, StopSpec
from ..spec import CorePeripheryRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("manufacturing", "elasticity", "transport", "speed", "start", "rounds", "damping",
         "floor", "step", "block")


class CorePeripheryEngine(SteppedEngine):
    """Engine E4 for the core-periphery model (see the module docstring)."""

    code = "E4"
    default_max_steps = 300
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: CorePeripheryRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CorePeripheryRule)
        v = self._values(params, rule)
        if not 0.0 < v["manufacturing"] < 1.0:
            raise ValueError(f"{spec.id}: the share spent on manufactures lies in (0, 1)")
        if v["elasticity"] <= 1.0:
            raise ValueError(f"{spec.id}: the elasticity of substitution must exceed one, or "
                             "the firms have no market power at all")
        if not 0.0 < v["transport"] <= 1.0:
            raise ValueError(f"{spec.id}: the fraction of a shipment that arrives lies in "
                             "(0, 1]")
        if v["speed"] <= 0 or v["step"] <= 0 or v["block"] <= 0:
            raise ValueError(f"{spec.id}: the speed and the two time steps must be positive")
        if not 0.0 < v["floor"] < 0.5:
            raise ValueError(f"{spec.id}: the share is held inside a margin smaller than a half")
        if not v["floor"] <= v["start"] <= 1.0 - v["floor"]:
            raise ValueError(f"{spec.id}: the starting share must lie inside that margin")
        if v["rounds"] < 1:
            raise ValueError(f"{spec.id}: the short run needs at least one round of iteration")
        if not 0.0 < v["damping"] <= 1.0:
            raise ValueError(f"{spec.id}: the damping of that iteration lies in (0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, CorePeripheryRule)
        v = self._values(params, rule)
        return {**v, "nominal_wages": rule.nominal_wages,
                "defection_index": core_periphery_defection_index(v["manufacturing"],
                                                                  v["elasticity"],
                                                                  v["transport"]),
                "sustain_point": core_periphery_sustain_point(v["manufacturing"],
                                                              v["elasticity"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("share of workers in region one", "real wage ratio", "nominal wage ratio",
                "price index ratio", "income ratio")

    def _settle(self, c: dict[str, Any], share: float) -> tuple[float, float, float, float]:
        """The two nominal and the two real wages at a given division of the workers."""
        first, second = core_periphery_wages(share, c["manufacturing"], c["elasticity"],
                                             c["transport"], int(c["rounds"]), c["damping"])
        index_one = core_periphery_price_index(share, first, second, c["elasticity"],
                                               c["transport"], 1)
        index_two = core_periphery_price_index(share, first, second, c["elasticity"],
                                               c["transport"], 2)
        return (first, second,
                core_periphery_real_wage(first, index_one, c["manufacturing"]),
                core_periphery_real_wage(second, index_two, c["manufacturing"]))

    def _pull(self, c: dict[str, Any], share: float) -> float:
        """How fast the share moves: the replicator form on the real wage gap."""
        first, second, real_one, real_two = self._settle(c, share)
        gap = (first - second) if c["nominal_wages"] else (real_one - real_two)
        return float(c["speed"] * share * (1.0 - share) * gap)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(share=c["start"], t=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        share = d["share"]
        first, second, real_one, real_two = self._settle(c, share)
        index_one = core_periphery_price_index(share, first, second, c["elasticity"],
                                               c["transport"], 1)
        index_two = core_periphery_price_index(share, first, second, c["elasticity"],
                                               c["transport"], 2)
        income_one, income_two = core_periphery_incomes(share, first, second,
                                                        c["manufacturing"])
        return [float(share), real_one / real_two, first / second, index_one / index_two,
                income_one / income_two]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        left, dt = c["block"], c["step"]
        while left > 1e-15:
            step = min(dt, left)
            share = d["share"]
            k1 = self._pull(c, share)
            k2 = self._pull(c, min(max(share + 0.5 * step * k1, c["floor"]),
                                   1.0 - c["floor"]))
            d["share"] = min(max(share + step * k2, c["floor"]), 1.0 - c["floor"])
            left -= step
            d["t"] += step
        state.time = d["t"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        share = d["share"]
        first, second, real_one, real_two = self._settle(c, share)
        even_one, even_two = self._settle(c, 0.5)[2:]
        nudged = self._settle(c, 0.5 + 10.0 * c["floor"])[2:]
        return {
            "share": float(share),
            "real_wage_ratio": real_one / real_two,
            "nominal_wage_ratio": first / second,
            "concentrated": bool(share > 1.0 - 2.0 * c["floor"]
                                 or share < 2.0 * c["floor"]),
            "even": bool(abs(share - 0.5) < 0.01),
            "defection_index": float(c["defection_index"]),
            "concentration_holds": bool(c["defection_index"] < 1.0),
            "sustain_point": float(c["sustain_point"]),
            "real_wage_ratio_when_even": even_one / even_two,
            # the slope of the real wage ratio at the even split: positive means the regions
            # pull apart, negative that they come back together
            "wage_gap_slope": float((nudged[0] / nudged[1] - even_one / even_two)
                                    / (10.0 * c["floor"])),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        shares = np.linspace(0.05, 0.95, 19)
        ratios = []
        for share in shares:
            one, two = self._settle(c, float(share))[2:]
            ratios.append(one / two)
        del d
        return {"share": np.asarray(shares, dtype=np.float64),
                "real_wage_ratio": np.asarray(ratios, dtype=np.float64)}
