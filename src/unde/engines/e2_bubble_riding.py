"""Engine E2, bubbles and crashes with sequential awareness (D. Abreu and
M. K. Brunnermeier, 'Bubbles and crashes', LSE FMG Discussion Paper 401
(2002); Econometrica 71, 173-204 (2003)).

Executes :class:`~unde.spec.BubbleRidingRule` with no network.  The bubble
starts at t0, drawn from an exponential law of rate lam.  N arbitrageurs
become aware at t_i = t0 + eta (i + u_i) / N (u_i uniform on [0, 1): a mass
1 / eta of them in each unit of time, as in the source).  Each sells out
once and for good (Proposition 1): under ``equilibrium`` at t_i + tau_1 when
Proposition 2 applies, otherwise at max(t_i, eta kappa) + tau* (Proposition
3); under ``immediate`` at t_i; under ``hold`` never.  The bubble bursts when
more than kappa N have sold, or at t0 + tau_bar.  Time advances in steps of
tau_bar / 1000; the crash time itself is exact.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_bubbles import ab_beta, ab_equilibrium
from ..run.config import InitSpec, StopSpec
from ..spec import BubbleRidingRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


class BubbleRidingEngine(SteppedEngine):
    """Engine E2 for bubble riding (see the module docstring)."""

    code = "E2"
    default_max_steps = 1_000_000
    substrate_kinds = ("none",)
    time_label = "Time"
    needs_max_time = False

    def _values(self, params: dict[str, Any], rule: BubbleRidingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in
                ("hazard", "window", "absorption", "growth", "rate", "horizon", "agents")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BubbleRidingRule)
        v = self._values(params, rule)
        n = v["agents"]
        if n != int(n) or not 1 <= n <= 1_000_000:
            raise ValueError(f"{spec.id}: {rule.agents_param} must be a whole number from 1 to 1000000")
        try:
            ab_equilibrium(v["hazard"], v["window"], v["absorption"], v["growth"], v["rate"], v["horizon"])
        except ValueError as e:
            raise ValueError(f"{spec.id}: {e}") from e

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BubbleRidingRule)
        v = self._values(params, rule)
        eq = ab_equilibrium(v["hazard"], v["window"], v["absorption"], v["growth"], v["rate"], v["horizon"])
        return {**v, "N": int(v["agents"]), "eq": eq, "strategy": rule.strategy}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("log price", "aware share", "sold-out share", "bubble share of the price")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 518])))
        n, eta, kappa = c["N"], c["window"], c["absorption"]
        t0 = float(rng.exponential(1.0 / c["hazard"]))
        aware = t0 + eta * (np.arange(n) + rng.random(n)) / n
        eq = c["eq"]
        if c["strategy"] == "immediate":
            sell = aware.copy()
        elif c["strategy"] == "hold":
            sell = np.full(n, math.inf)
        elif eq["regime"] == "exogenous":
            sell = aware + float(eq["wait"])
        else:
            sell = np.maximum(aware, eta * kappa) + float(eq["wait"])
        k = math.floor(kappa * n)  # the (k + 1)-th sale makes the sold share exceed kappa
        order = np.sort(sell)
        endo = float(order[k]) if k < n else math.inf
        exo = t0 + c["horizon"]
        crash = min(endo, exo)
        d.update(t0=t0, aware=aware, sell=sell, crash=crash, endogenous=endo < exo, dt=c["horizon"] / 1000.0,
                 t=0.0, burst=False)

    def _bubble(self, state: SteppedState, t: float) -> float:
        c, d = state.compiled.data, state.data
        return ab_beta(t - d["t0"], c["growth"], c["rate"]) if t > d["t0"] else 0.0

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        t = d["t"]
        n = c["N"]
        bubble = 0.0 if d["burst"] else self._bubble(state, t)
        logp = c["growth"] * t + (math.log(1.0 - self._bubble(state, t)) if d["burst"] else 0.0)
        sold = float((d["sell"] <= min(t, d["crash"])).sum()) / n
        return [logp, float((d["aware"] <= t).sum()) / n, sold, bubble]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        t = d["t"] + d["dt"]
        if t >= d["crash"]:
            t = d["crash"]
            d["burst"] = True
        d["t"] = t
        state.time = t
        return "absorbed" if d["burst"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        eq = c["eq"]
        crash = d["crash"]
        return {"t0": d["t0"], "crash_time": crash, "crash_after_t0": crash - d["t0"],
                "endogenous_crash": bool(d["endogenous"]), "bubble_at_crash": self._bubble(state, crash),
                "sold_before_crash": int((d["sell"] < crash).sum()),
                "endogenous_regime": eq["regime"] == "endogenous", "equilibrium_wait": float(eq["wait"]),
                "predicted_crash_after_t0": float(eq["burst_after_t0"]),
                "predicted_bubble_at_crash": float(eq["bubble_at_burst"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"aware_at": d["aware"].copy(), "sells_at": np.where(np.isfinite(d["sell"]), d["sell"], -1.0)}
