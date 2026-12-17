"""Engine E1, Chang and Roberts' election on a ring (E. Chang, R. Roberts,
'An improved algorithm for decentralized extrema-finding in circular
configurations of processes', CACM 22(5), 281-283 (1979)).

Executes :class:`~unde.spec.ChangRobertsRule` with no given network: n
processes sit at positions 0..n-1 of a one-way ring, numbered 1..n (at
random, increasing or decreasing in the direction of travel).  In one step
every message in transit crosses one link.

At step 0 the initiators mark themselves and send their own number.  A
message reaching an unmarked process first makes it mark itself and send
its own number (the source's start-up rule), then is handled: a lower own
number passes it on, a higher one discards it, an equal one means the
process is the highest and is elected.  Variants of the source's
concluding comments: ``lelann`` (every message goes all the way round,
LeLann's method), ``suppress`` (a process that first meets a higher number
never sends its own, but still discards lower numbers) and
``voluntary`` (a process reached before it started stays out of the
election and passes every message on).  A message
pass is one send.  The run stops when no message is left.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ChangRobertsRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


class ChangRobertsEngine(SteppedEngine):
    """Engine E1 for Chang-Roberts ring election (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    substrate_kinds = ("none",)
    time_label = "Step"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ChangRobertsRule)
        n, m = float(params[rule.processes_param]), float(params[rule.initiators_param])
        if n != int(n) or n < 2:
            raise ValueError(f"{spec.id}: {rule.processes_param} must be a whole number, at least 2")
        if m != int(m) or not 1 <= m <= n:
            raise ValueError(f"{spec.id}: {rule.initiators_param} must be a whole number from 1 to "
                             f"{rule.processes_param}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ChangRobertsRule)
        return {"n": int(float(params[rule.processes_param])), "m": int(float(params[rule.initiators_param])),
                "order": rule.order, "variant": rule.variant, "starters": rule.starters}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("messages in transit", "marked processes")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, m = c["n"], c["m"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 528])))
        if c["order"] == "random":
            num = rng.permutation(n) + 1
        elif c["order"] == "increasing":
            num = np.arange(1, n + 1)
        else:
            num = np.arange(n, 0, -1)
        if c["starters"] == "random":
            start = rng.choice(n, m, replace=False)
        else:  # the m processes just past the highest, or from the highest on
            top = int(np.argmax(num)) + (1 if c["starters"] == "after-highest" else 0)
            start = (top + np.arange(m)) % n
        marked = np.zeros(n, np.bool_)
        joined = np.zeros(n, np.bool_)  # sent its own number
        d = state.data
        d.update(num=num, marked=marked, joined=joined, elected=np.zeros(n, np.bool_), transit=[],
                 passes=0, msg_passes={}, elected_step=-1, initiators=np.sort(start))
        for p in start:
            self._emit(d, int(p))

    def _emit(self, d: dict[str, Any], p: int) -> None:
        d["marked"][p] = d["joined"][p] = True
        v = int(d["num"][p])
        d["transit"].append((p, v))
        d["passes"] += 1
        d["msg_passes"][v] = 1

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(len(d["transit"])), float(d["marked"].sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n, var = c["n"], c["variant"]
        num, marked = d["num"], d["marked"]
        arriving: dict[int, list[int]] = {}
        for p, v in d["transit"]:
            arriving.setdefault((p + 1) % n, []).append(v)
        d["transit"] = []
        for q in sorted(arriving):
            values = sorted(arriving[q], reverse=True)
            x = int(num[q])
            if not marked[q]:
                if var == "voluntary":
                    marked[q] = True
                elif var == "suppress" and values[0] > x:
                    marked[q] = True
                else:
                    self._emit(d, q)
            for v in values:
                if v == x:  # own number back: under LeLann every process, else only the highest
                    if var != "lelann" or x == n:
                        d["elected"][q] = True
                        d["elected_step"] = state.step + 1
                    continue
                passes_on = var == "lelann" or v > x or (var == "voluntary" and not d["joined"][q])
                if passes_on:
                    d["transit"].append((q, v))
                    d["passes"] += 1
                    d["msg_passes"][v] += 1
        state.time = float(state.step + 1)
        return "absorbed" if not d["transit"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        winners = np.flatnonzero(d["elected"])
        return {"passes": int(d["passes"]), "elected_count": int(winners.size),
                "leader_number": int(d["num"][winners[0]]) if winners.size else -1,
                "leader_position": int(winners[0]) if winners.size else -1,
                "elected_step": int(d["elected_step"]), "participants": int(d["joined"].sum())}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        mp = state.data["msg_passes"]
        keys = sorted(mp)
        return {"message_number": np.asarray(keys, np.int64),
                "message_passes": np.asarray([mp[k] for k in keys], np.int64),
                "initiators": np.asarray(state.data["initiators"], np.int64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"number": np.asarray(d["num"], np.int64), "joined": d["joined"].astype(np.int64),
                "elected": d["elected"].astype(np.int64)}
