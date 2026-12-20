"""Engine E4, Artzrouni's Ponzi-scheme model (M. Artzrouni, 'The
mathematics of Ponzi schemes', Mathematical Social Sciences 58 (2009)
190-201).

Executes :class:`~unde.spec.PonziRule` with no network.  Two sums of
money are followed: the capital the fund has promised its investors,
S_p, and the money it actually holds, S.  New deposits arrive at a
density s(t) = s_0 e^(r_i t) (Eq. 4) and go into both.  The promised
capital grows at the promised rate r_p and is drawn down by
withdrawals, which the source sets at W(t) = r_w S_p(t) (Eq. 1), so

    dS_p/dt = (r_p - r_w) S_p + s(t),                        (Eq. 26)
    dS/dt   = r_n S + s(t) - r_w S_p(t).                     (Eq. 3)

Both are linear, and the second has the closed form of Eqs. 7-12,
against which the run is checked.  The fund fails the moment S reaches
zero, however healthy the promised capital looks, and whether that
happens is Proposition 1's count of the positive zeros of S.

At ``switch_time`` the deposit flow is replaced by a second one, the
source's way of following a scheme whose intake stalls (Eqs. 27-30);
the two sums carry on from where they stood, which is what makes the
second column of its Table 1 the continuation of the first.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_ponzi import (
    ponzi_amount,
    ponzi_coefficients,
    ponzi_critical_start,
    ponzi_growth_ratio,
    ponzi_inflow,
    ponzi_positive_zeros,
    ponzi_promised,
    ponzi_turning_point,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PonziRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("deposit", "start", "inflow", "investment", "withdrawal", "promised", "nominal",
         "switch_time", "new_inflow", "new_investment", "step", "block")


class PonziEngine(SteppedEngine):
    """Engine E4 for the Ponzi-scheme model (see the module docstring)."""

    code = "E4"
    default_max_steps = 400
    substrate_kinds = ("none",)
    time_label = "Year"

    def _values(self, params: dict[str, Any], rule: PonziRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PonziRule)
        v = self._values(params, rule)
        for key in ("step", "block"):
            if v[key] <= 0:
                raise ValueError(f"{spec.id}: {key} must be positive")
        if v["deposit"] < 0 or v["start"] < 0:
            raise ValueError(f"{spec.id}: a fund cannot open owing more than nothing")
        if v["inflow"] < 0 or v["new_inflow"] < 0:
            raise ValueError(f"{spec.id}: the flow of new deposits cannot be negative")
        if v["withdrawal"] <= 0:
            raise ValueError(f"{spec.id}: investors must be able to withdraw something")
        if v["promised"] < v["nominal"]:
            raise ValueError(f"{spec.id}: a fund that promises less than it earns is not the "
                             "source's subject; set the promised rate at or above the real one")
        if not rule.no_switch and v["switch_time"] <= 0:
            raise ValueError(f"{spec.id}: the switch must come after the fund opens")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PonziRule)
        v = self._values(params, rule)
        switch = float("inf") if rule.no_switch else v["switch_time"]
        return {**v, "no_switch": rule.no_switch, "switch": switch,
                "zeros": ponzi_positive_zeros(v["deposit"], v["start"], v["inflow"],
                                              v["investment"], v["withdrawal"], v["promised"],
                                              v["nominal"]),
                "critical_start": ponzi_critical_start(v["deposit"], v["inflow"], v["investment"],
                                                       v["withdrawal"], v["promised"],
                                                       v["nominal"]),
                "growth_ratio": ponzi_growth_ratio(v["deposit"], v["inflow"], v["investment"],
                                                  v["withdrawal"], v["promised"]),
                "turning": ponzi_turning_point(v["deposit"], v["start"], v["inflow"],
                                               v["investment"], v["withdrawal"], v["promised"],
                                               v["nominal"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("fund", "promised capital", "new deposits", "withdrawals",
                "closed-form fund")

    @staticmethod
    def _deposits(c: dict[str, Any], time: float) -> float:
        """s(t) of Eq. 4, the second flow taking over at the switch."""
        if time < c["switch"]:
            return ponzi_inflow(time, c["inflow"], c["investment"])
        return ponzi_inflow(time - c["switch"], c["new_inflow"], c["new_investment"])

    def _rates(self, c: dict[str, Any], time: float,
               state: NDArray[np.float64]) -> NDArray[np.float64]:
        fund, promised = float(state[0]), float(state[1])
        deposits = self._deposits(c, time)
        return np.array([c["nominal"] * fund + deposits - c["withdrawal"] * promised,
                         (c["promised"] - c["withdrawal"]) * promised + deposits],
                        dtype=np.float64)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(y=np.array([c["start"], c["deposit"]], dtype=np.float64), t=0.0,
                          opened=np.array([c["start"], c["deposit"]], dtype=np.float64))

    def _closed_form(self, c: dict[str, Any], time: float) -> float:
        """The closed form of Eq. 7, restarted at the switch from the sums reached there."""
        if time <= c["switch"]:
            return ponzi_amount(time, c["deposit"], c["start"], c["inflow"], c["investment"],
                                c["withdrawal"], c["promised"], c["nominal"])
        at_switch = ponzi_amount(c["switch"], c["deposit"], c["start"], c["inflow"],
                                 c["investment"], c["withdrawal"], c["promised"], c["nominal"])
        promised = ponzi_promised(c["switch"], c["deposit"], c["inflow"], c["investment"],
                                 c["withdrawal"], c["promised"])
        return ponzi_amount(time - c["switch"], promised, at_switch, c["new_inflow"],
                            c["new_investment"], c["withdrawal"], c["promised"], c["nominal"])

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        fund, promised = float(d["y"][0]), float(d["y"][1])
        return [fund, promised, self._deposits(c, d["t"]), c["withdrawal"] * promised,
                self._closed_form(c, d["t"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        left, dt = c["block"], c["step"]
        while left > 1e-15:
            step = min(dt, left)
            if d["t"] < c["switch"] < d["t"] + step:
                step = c["switch"] - d["t"]      # land exactly on the switch
            y, t = d["y"], d["t"]
            k1 = self._rates(c, t, y)
            k2 = self._rates(c, t + 0.5 * step, y + 0.5 * step * k1)
            k3 = self._rates(c, t + 0.5 * step, y + 0.5 * step * k2)
            k4 = self._rates(c, t + step, y + step * k3)
            d["y"] = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            left -= step
            d["t"] = t + step
        state.time = d["t"]
        if not np.all(np.isfinite(d["y"])):
            return "the sums have grown beyond anything the arithmetic can hold"
        if float(d["y"][0]) <= 0.0:
            return ("the fund has run out of money: the withdrawals it promised are larger than "
                    "the deposits coming in")
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        fund, promised = float(d["y"][0]), float(d["y"][1])
        a, b, cc, dd, alpha = ponzi_coefficients(c["deposit"], c["start"], c["inflow"],
                                                 c["investment"], c["withdrawal"], c["promised"],
                                                 c["nominal"])
        out: dict[str, Any] = {
            "fund": fund,
            "promised_capital": promised,
            "shortfall": promised - fund,
            "closed_form_fund": self._closed_form(c, d["t"]),
            "positive_zeros": int(c["zeros"]),
            "solvent": bool(c["zeros"] == 0),
            "critical_start": float(c["critical_start"]),
            "growth_ratio": float(c["growth_ratio"]),
            "coefficient_a": a, "coefficient_b": b, "coefficient_c": cc, "coefficient_d": dd,
            "alpha": alpha,
        }
        if not c["no_switch"]:
            at_switch = ponzi_amount(c["switch"], c["deposit"], c["start"], c["inflow"],
                                     c["investment"], c["withdrawal"], c["promised"],
                                     c["nominal"])
            owed = ponzi_promised(c["switch"], c["deposit"], c["inflow"], c["investment"],
                                  c["withdrawal"], c["promised"])
            out["fund_at_switch"] = float(at_switch)
            out["promised_at_switch"] = float(owed)
            # the same test applied to the fund as it stands when the intake stalls, which is
            # the question the source's Section 4 asks of a scheme whose deposits dry up
            out["positive_zeros_after_switch"] = int(
                ponzi_positive_zeros(owed, at_switch, c["new_inflow"], c["new_investment"],
                                     c["withdrawal"], c["promised"], c["nominal"]))
            out["survives_the_switch"] = bool(out["positive_zeros_after_switch"] == 0)
            after = ponzi_turning_point(owed, at_switch, c["new_inflow"], c["new_investment"],
                                        c["withdrawal"], c["promised"], c["nominal"])
            if after is not None:
                out["turning_time_after_switch"] = float(after[0] + c["switch"])
                out["turning_value_after_switch"] = float(after[1])
        if c["turning"] is not None:
            out["turning_time"] = float(c["turning"][0])
            out["turning_value"] = float(c["turning"][1])
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"sum": np.asarray(d["y"], dtype=np.float64),
                "opening_sum": np.asarray(d["opened"], dtype=np.float64)}
