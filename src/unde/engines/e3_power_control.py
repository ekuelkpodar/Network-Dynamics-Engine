"""Engine E3, distributed autonomous power control (G. J. Foschini and Z.
Miljanic, IEEE Trans. Veh. Technol. 42 (1993)).

Executes :class:`~unde.spec.PowerControlRule` with no network.  The layout
follows Sec. IV with square cells in place of hexagons: 8 x 8 cells of side
1 on a torus, a base at each cell centre, J users placed uniformly.  Users
arrive one by one and each takes the free base with the strongest gain to
it.  The gain over distance d is (d / d0)^-gamma times a log-normal shadow
factor (standard deviation in dB), with d0 one hundredth of the distance from
a cell centre to its corner (transmit power 1 is the reference there); the
gain is at most 1.  Each step applies Eq. (13a) to every link at once.  The
run stops when every ratio is within 1% of the target (the criterion of
Sec. IV) or when a power would exceed the maximum (coexistence impossible).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_power_control import fm_rate, fm_sir, fm_step, fm_target
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PowerControlRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

SIDE = 8


def layout_gains(n_users: int, decay: float, shadow_db: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """Gain matrix A[i, j] (base of link j to user of link i) for the layout
    in the module docstring."""
    if n_users > SIDE * SIDE:
        raise ValueError(f"at most {SIDE * SIDE} users (one per base)")
    gx, gy = np.meshgrid(np.arange(SIDE) + 0.5, np.arange(SIDE) + 0.5)
    bases = np.column_stack([gx.ravel(), gy.ravel()])
    users = rng.random((n_users, 2)) * SIDE
    d0 = 0.01 * math.sqrt(0.5)
    delta = np.abs(users[:, None, :] - bases[None, :, :])
    delta = np.minimum(delta, SIDE - delta)
    dist = np.maximum(np.sqrt((delta**2).sum(-1)), d0)
    gain = (dist / d0) ** (-decay) * 10.0 ** (rng.normal(0.0, shadow_db, dist.shape) / 10.0)
    gain = np.minimum(gain, 1.0)
    free = np.ones(len(bases), bool)
    serving = np.empty(n_users, np.int64)
    for i in range(n_users):
        j = int(np.argmax(np.where(free, gain[i], -1.0)))
        serving[i] = j
        free[j] = False
    out: NDArray[np.float64] = gain[:, serving]
    return out


class PowerControlEngine(SteppedEngine):
    """Engine E3 for distributed power control (see the module docstring)."""

    code = "E3"
    default_max_steps = 1_000
    substrate_kinds = ("none",)
    time_label = "Iteration"

    def _values(self, params: dict[str, Any], rule: PowerControlRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in
                ("users", "target", "step", "noise", "decay", "shadow", "max_power")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PowerControlRule)
        v = self._values(params, rule)
        if v["users"] != int(v["users"]) or not 1 <= v["users"] <= SIDE * SIDE:
            raise ValueError(f"{spec.id}: {rule.users_param} must be a whole number from 1 to {SIDE * SIDE}")
        if not 0.0 < v["step"] < 2.0:
            raise ValueError(f"{spec.id}: {rule.step_param} must be above 0 and below 2")
        if v["decay"] <= 0 or v["shadow"] < 0 or v["max_power"] < 0:
            raise ValueError(f"{spec.id}: the decay must be positive, the shadowing and the maximum power "
                             "not negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PowerControlRule)
        v = self._values(params, rule)
        return {**v, "J": int(v["users"]), "rho": 10.0 ** (v["target"] / 10.0), "nu": 10.0 ** (v["noise"] / 10.0)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("smallest SIR / target", "largest SIR / target", "largest power", "distance to the target powers")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 558])))
        a = layout_gains(c["J"], c["decay"], c["shadow"], rng)
        target = fm_target(a, c["rho"], c["nu"])
        state.data.update(a=a, p=np.zeros(c["J"]), target=target, impossible=False, met=False)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        sir = fm_sir(d["a"], d["p"], c["nu"]) / c["rho"]
        gap = float(np.abs(d["p"] - d["target"]).max() / d["target"].max()) if d["target"] is not None else math.nan
        return [float(sir.min()), float(sir.max()), float(d["p"].max()), gap]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        p = fm_step(d["a"], d["p"], c["rho"], c["nu"], c["step"])
        state.time = float(state.step + 1)
        if c["max_power"] > 0 and float(p.max()) > c["max_power"]:
            d["impossible"] = True  # the link that would exceed the maximum learns coexistence is impossible
            d["p"] = np.minimum(p, c["max_power"])
            return "absorbed"
        d["p"] = p
        sir = fm_sir(d["a"], p, c["nu"]) / c["rho"]
        if bool(np.all(np.abs(sir - 1.0) <= 0.01)):
            d["met"] = True
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        return {"feasible": d["target"] is not None, "met_target": bool(d["met"]),
                "coexistence_impossible": bool(d["impossible"]), "iterations": int(state.time),
                "convergence_factor": fm_rate(d["a"], c["rho"], c["nu"], c["step"]),
                "largest_power": float(d["p"].max())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        t = d["target"]
        return {"power": d["p"].copy(), "sir_db": 10 * np.log10(fm_sir(d["a"], d["p"], c["nu"]) + 1e-300),
                "target_power": t.copy() if t is not None else np.full(c["J"], -1.0)}
