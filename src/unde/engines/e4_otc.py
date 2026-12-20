"""Engine E4, the over-the-counter search market of Duffie, Garleanu
and Pedersen (Econometrica 73 (2005) 1815-1847).

Executes :class:`~unde.spec.OtcRule` with no network: the investors
are a continuum, sorted into four types, and who meets whom is a
matter of intensities rather than of links.

The state is the mass of each of the four types.  It moves by Eqs.
3-6: low owners and high non-owners find each other and trade, either
of them finds a marketmaker and trades with it as long as that side of
the market is the short one, and intrinsic types turn over at the two
intensities.  The engine integrates those four rates with the
classical Runge-Kutta rule, holding the two accounting identities --
the masses sum to one, and the owners sum to the supply -- exactly, by
projecting any drift out of them after each step.

Along the way it prices the asset.  Given the masses, the reservation
values of the two types with something to gain from trade follow in
closed form from Eq. A.7, and the three prices from Eq. A.6: what two
investors agree between themselves, and the bid and the ask of a
marketmaker whose own outside option is the interdealer price.  So the
run shows the prices while the market is still finding its allocation,
not only at the steady state the source works with.

The run starts with the asset in the wrong hands: a share ``start`` of
the low-type investors holds one, against a steady state in which
almost none of them does.

With ``monopolistic`` set the marketmaker takes all of the bargaining
power, which is the source's Section 3; with ``no_marketmakers`` set
there are none at all, which is the source's own special case of an
over-the-counter market in which investors must find each other.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_otc import (
    otc_flow,
    otc_high_share,
    otc_prices,
    otc_spread,
    otc_steady_masses,
    otc_steady_prices,
    otc_walrasian,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, OtcRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("supply", "rate", "cost", "investors", "dealers", "up", "down", "seller", "dealer",
         "start", "step", "block")


class OtcEngine(SteppedEngine):
    """Engine E4 for the over-the-counter search market (see the module docstring)."""

    code = "E4"
    default_max_steps = 60
    substrate_kinds = ("none",)
    time_label = "Years"

    def _values(self, params: dict[str, Any], rule: OtcRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, OtcRule)
        v = self._values(params, rule)
        if not 0.0 < v["supply"] < 1.0:
            raise ValueError(f"{spec.id}: the supply is a share of the unit mass of "
                             "investors, so it lies in (0, 1)")
        if v["rate"] <= 0.0:
            raise ValueError(f"{spec.id}: the interest rate must be positive")
        if v["cost"] < 0.0:
            raise ValueError(f"{spec.id}: the low type's holding cost cannot be negative")
        if v["investors"] < 0.0 or v["dealers"] < 0.0:
            raise ValueError(f"{spec.id}: the two search intensities cannot be negative")
        if v["up"] <= 0.0 or v["down"] <= 0.0:
            raise ValueError(f"{spec.id}: both intrinsic-type intensities must be positive, "
                             "or the market has nothing to reallocate")
        if not 0.0 <= v["seller"] <= 1.0 or not 0.0 <= v["dealer"] <= 1.0:
            raise ValueError(f"{spec.id}: the two bargaining powers are shares")
        if not 0.0 <= v["start"] <= 1.0:
            raise ValueError(f"{spec.id}: the share of low types holding the asset at the "
                             "start is a share")
        if v["step"] <= 0.0 or v["block"] < v["step"]:
            raise ValueError(f"{spec.id}: the step must be positive and no longer than the "
                             "time between recorded rows")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, OtcRule)
        v = self._values(params, rule)
        if rule.monopolistic:
            v = {**v, "dealer": 1.0}
        if rule.no_marketmakers:
            v = {**v, "dealers": 0.0}
        share = otc_high_share(v["up"], v["down"])
        steady = otc_steady_masses(v["supply"], v["investors"], v["dealers"], v["up"],
                                   v["down"])
        return {**v, "high_share": share, "steady": steady,
                "steady_prices": otc_steady_prices(v["supply"], v["rate"], v["cost"],
                                                   v["investors"], v["dealers"], v["up"],
                                                   v["down"], v["seller"], v["dealer"]),
                "walrasian": otc_walrasian(v["rate"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("low owners", "high non-owners", "high owners", "low non-owners",
                "inter-investor price", "bid", "ask", "bid-ask spread", "trades a year")

    # ------------------------------------------------------------------ the masses

    def _rates(self, c: dict[str, Any], masses: NDArray[Any]) -> NDArray[Any]:
        flow = otc_flow((float(masses[0]), float(masses[1]), float(masses[2]),
                         float(masses[3])), c["investors"], c["dealers"], c["up"], c["down"])
        return np.asarray(flow, dtype=np.float64)

    def _fix(self, c: dict[str, Any], masses: NDArray[Any]) -> NDArray[Any]:
        """Hold the two identities of Eqs. 1-2 exactly, whatever the integrator does."""
        low_owner = min(max(float(masses[0]), 0.0),
                        min(c["supply"], 1.0 - c["high_share"]))
        high_none = c["high_share"] - c["supply"] + low_owner
        return np.asarray([low_owner, high_none, c["supply"] - low_owner,
                           1.0 - c["high_share"] - low_owner], dtype=np.float64)

    def _trades(self, c: dict[str, Any], masses: NDArray[Any]) -> float:
        direct = 2.0 * c["investors"] * masses[0] * masses[1]
        return float(direct + c["dealers"] * min(float(masses[0]), float(masses[1])))

    def _prices(self, c: dict[str, Any], masses: NDArray[Any]) -> tuple[float, float, float]:
        return otc_prices(float(masses[0]), float(masses[1]), c["supply"], c["rate"],
                          c["cost"], c["investors"], c["dealers"], c["up"], c["down"],
                          c["seller"], c["dealer"])

    # ------------------------------------------------------------------ the run

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        low = 1.0 - c["high_share"]
        start = min(low * c["start"], c["supply"])
        state.data.update(masses=self._fix(c, np.asarray([start, 0.0, 0.0, 0.0])), t=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        masses = d["masses"]
        bid, price, ask = self._prices(c, masses)
        return [float(masses[0]), float(masses[1]), float(masses[2]), float(masses[3]),
                price, bid, ask, ask - bid, self._trades(c, masses)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        left, dt = c["block"], c["step"]
        while left > 1e-15:
            step = min(dt, left)
            masses = d["masses"]
            first = self._rates(c, masses)
            second = self._rates(c, self._fix(c, masses + 0.5 * step * first))
            third = self._rates(c, self._fix(c, masses + 0.5 * step * second))
            fourth = self._rates(c, self._fix(c, masses + step * third))
            moved = masses + step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth)
            d["masses"] = self._fix(c, moved)
            left -= step
            d["t"] += step
        state.time = d["t"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        masses = d["masses"]
        bid, price, ask = self._prices(c, masses)
        steady_bid, steady_price, steady_ask = c["steady_prices"]
        return {
            "low_owners": float(masses[0]),
            "high_non_owners": float(masses[1]),
            "steady_low_owners": float(c["steady"][0]),
            "steady_high_non_owners": float(c["steady"][1]),
            "settled": bool(abs(masses[0] - c["steady"][0]) < 1e-6),
            "price": price,
            "bid": bid,
            "ask": ask,
            "spread": float(ask - bid),
            "steady_price": float(steady_price),
            "steady_bid": float(steady_bid),
            "steady_ask": float(steady_ask),
            "steady_spread": float(steady_ask - steady_bid),
            "walrasian": float(c["walrasian"]),
            "illiquidity_discount": float(c["walrasian"] - steady_price),
            "investors_short_side": bool(c["supply"] < c["high_share"]),
            "high_share": float(c["high_share"]),
            "trades": self._trades(c, masses),
            "holding_cost": float(masses[0] * c["cost"]),
            "steady_holding_cost": float(c["steady"][0] * c["cost"]),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The source's Fig. 1: the three prices against the intensity of meeting a dealer."""
        c = state.compiled.data
        intensities = np.logspace(0.0, 3.0, 25)
        rows = [otc_steady_prices(c["supply"], c["rate"], c["cost"], c["investors"],
                                  float(x), c["up"], c["down"], c["seller"], c["dealer"])
                for x in intensities]
        spreads = [otc_spread(c["supply"], c["rate"], c["cost"], c["investors"], float(x),
                              c["up"], c["down"], c["seller"], c["dealer"])
                   for x in intensities]
        return {"dealer intensity": intensities,
                "bid": np.asarray([r[0] for r in rows], dtype=np.float64),
                "inter-investor price": np.asarray([r[1] for r in rows], dtype=np.float64),
                "ask": np.asarray([r[2] for r in rows], dtype=np.float64),
                "bid-ask spread": np.asarray(spreads, dtype=np.float64)}
