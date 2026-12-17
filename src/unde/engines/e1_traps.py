"""Engine E1, one system hopping between traps with broadly distributed lifetimes.

Executes :class:`~unde.spec.TrapHoppingRule`.  There is no network: the
source (Bouchaud 1992) takes "the simple case where all states are equally
accessible".

A subsystem has S states (traps).  Trap i has a fixed lifetime τ_i, drawn once
from the density ψ(τ) = x τ0^x τ^-(1 + x) for τ >= τ0 (the source's Eq. 2; it
follows from trap depths ΔE with the exponential density of Eq. 1 and
τ = τ0 exp(ΔE / T)).  The subsystem leaves trap i at the rate 1 / τ_i (the
"simple exponential decay from single states" of the source's Eq. 9) and
lands in one of the other S - 1 traps, each equally likely.  It starts in a
trap picked uniformly at random.

The run notes which trap the subsystem is in at the waiting time t_w and how
long after t_w it leaves that trap: the dependence of that delay on t_w is
aging.  The hopping itself does not depend on t_w.  The source's further
step, a magnetisation that relaxes with a probability p "when leaving a
τ-trap" (its Eq. 9), is not part of this engine: see the spec's notes.

One step of the engine is one hop; the time axis is the time elapsed.  The
lifetime of a trap is drawn when the trap is first visited, which is the same
process as drawing all S lifetimes at the start and needs memory only for
the traps visited.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TrapHoppingRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: most states a subsystem may have (indices are drawn as 64-bit integers)
MOST_STATES = 2 ** 62


def draw_lifetime(rng: np.random.Generator, x: float, tau0: float) -> float:
    """A lifetime from the density x τ0^x τ^-(1 + x) on τ >= τ0."""
    return float(tau0 * (1.0 - rng.random()) ** (-1.0 / x))


class TrapHoppingEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.TrapHoppingRule` (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TrapHoppingRule)
        s = float(params[rule.states])
        if s != int(s) or not 2 <= s <= MOST_STATES:
            raise ValueError(f"{spec.id}: {rule.states} must be a whole number of at least 2 "
                             "(a hop goes to another state)")
        if not float(params[rule.exponent]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.exponent} must be greater than 0")
        if not float(params[rule.shortest]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.shortest} must be greater than 0")
        if not float(params[rule.waiting_time]) >= 0.0:
            raise ValueError(f"{spec.id}: {rule.waiting_time} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TrapHoppingRule)
        return {"states": int(params[rule.states]), "x": float(params[rule.exponent]),
                "tau0": float(params[rule.shortest]), "t_w": float(params[rule.waiting_time])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("lifetime of the current trap", "longest lifetime met so far", "hops made")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        here = int(rng.integers(c["states"]))
        tau = draw_lifetime(rng, c["x"], c["tau0"])
        state.data.update(
            rng=rng, here=here, tau=tau, lifetimes={here: tau}, visits={here: 1},
            stay={here: 0.0}, entered=0.0, next=float(rng.exponential(tau)), hops=0, deepest=tau,
            # the snapshot at the waiting time, and when the trap of that moment was left
            reached=False, hops_before=0, tau_at=tau, deepest_at=tau,
            exit_delay=0.0, exit_seen=False)
        if c["t_w"] <= 0.0:
            state.data["reached"] = True

    def _snapshot(self, state: SteppedState) -> None:
        d = state.data
        d.update(reached=True, hops_before=d["hops"], tau_at=d["tau"], deepest_at=d["deepest"])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["tau"], d["deepest"], float(d["hops"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        until = math.inf if stop.max_time is None else float(stop.max_time)
        t_w = c["t_w"]
        if not d["reached"] and min(d["next"], until) >= t_w:
            self._snapshot(state)  # the trap occupied at t_w is the current one
        if d["next"] > until:
            state.time = until  # no hop before the time limit
            return None
        now = d["next"]
        state.time = now
        rng: np.random.Generator = d["rng"]
        d["stay"][d["here"]] += now - d["entered"]
        if d["reached"] and now >= t_w and not d["exit_seen"]:
            d["exit_seen"] = True
            d["exit_delay"] = now - t_w
        other = int(rng.integers(c["states"] - 1))
        here = other + 1 if other >= d["here"] else other  # uniform over the other states
        if here not in d["lifetimes"]:
            d["lifetimes"][here] = draw_lifetime(rng, c["x"], c["tau0"])
            d["visits"][here] = 0
            d["stay"][here] = 0.0
        tau = d["lifetimes"][here]
        d["visits"][here] += 1
        d.update(here=here, tau=tau, entered=now, hops=d["hops"] + 1, deepest=max(d["deepest"], tau),
                 next=now + float(rng.exponential(tau)))
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        observed = max(0.0, state.time - c["t_w"])
        return {
            "hops": int(d["hops"]), "time": float(state.time),
            "traps_visited": len(d["lifetimes"]),
            "reached_waiting_time": int(d["reached"] and state.time >= c["t_w"]),
            "hops_before_waiting_time": int(d["hops_before"] if d["reached"] else d["hops"]),
            "lifetime_at_waiting_time": float(d["tau_at"] if d["reached"] else d["tau"]),
            "longest_lifetime_by_waiting_time": float(d["deepest_at"] if d["reached"] else d["deepest"]),
            "left_trap_after_waiting_time": int(d["exit_seen"]),
            "exit_delay": float(d["exit_delay"] if d["exit_seen"] else observed),
        }

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        traps = np.fromiter(d["lifetimes"].keys(), np.int64, len(d["lifetimes"]))
        stay = np.asarray([d["stay"][int(k)] for k in traps], np.float64)
        # the stay in the current trap is still running
        stay[np.flatnonzero(traps == d["here"])[0]] += state.time - d["entered"]
        return {"trap": traps,
                "trap_lifetime": np.asarray([d["lifetimes"][int(k)] for k in traps], np.float64),
                "trap_visits": np.asarray([d["visits"][int(k)] for k in traps], np.int64),
                "trap_time": stay}
