"""Engine E1, Chandy and Lamport's distributed snapshot (K. M. Chandy,
L. Lamport, 'Distributed snapshots: determining global states of
distributed systems', ACM TOCS 3(1), 63-75 (1985)).

Executes :class:`~unde.spec.SnapshotRule` on a static network; every arc
i -> j is a channel (an undirected link gives one each way).  The
underlying computation conserves money: at rate ``rate`` a process with a
positive balance sends a random amount (1 to its balance) to a random
out-neighbour, at most ``sends`` times (0: no limit).  Deliveries take an
exponential time of mean ``delay``; channels are FIFO unless
``fifo=False``.  One step is one time unit.

Every ``interval`` time units (or as soon as the previous snapshot ends)
``initiators`` random processes record their state spontaneously.  The
marker-sending rule: after recording, a process sends a marker along each
outgoing channel before any further message.  The marker-receiving rule:
on a marker along channel c, a process that has not recorded does so and
records c as empty; otherwise it records c as the messages received along c
since it recorded.  A snapshot ends when every process has recorded and a
marker has come in on every channel.

For each snapshot the run records the recorded total (money in processes
plus channels), whether the recorded state S* occurred as an actual global
state during the snapshot, messages received before their receiver
recorded but sent after their sender recorded (none with FIFO channels),
messages sent before their sender recorded and received after their
receiver recorded (the messages the channel states should hold),
and the stable property 'computation has terminated' (no message in
transit, and no process can send: no sends left or no money) in S*, at the
start and at the end.  The run stops when a snapshot has detected
termination.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SnapshotRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

_SNAP_FIELDS = ("start", "end", "recorded_total", "true_total", "definite", "y_start", "y_end", "orphans",
                "channel_messages", "in_flight", "seen")


class SnapshotEngine(SteppedEngine):
    """Engine E1 for the Chandy-Lamport snapshot (see the module docstring)."""

    code = "E1"
    default_max_steps = 500
    substrate_kinds = ("static",)
    time_label = "Time"
    needs_max_time = False
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SnapshotRule)
        for name in (rule.rate_param, rule.delay_param, rule.interval_param):
            if float(params[name]) <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        for name, low in ((rule.money_param, 1), (rule.sends_param, 0), (rule.initiators_param, 1)):
            x = float(params[name])
            if x != int(x) or x < low:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least {low}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SnapshotRule)
        n = graph.n_nodes
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        arcs = sorted({(u, int(v)) for u in range(n) for v in idx[ptr[u]:ptr[u + 1]] if int(v) != u})
        out_arcs: list[list[int]] = [[] for _ in range(n)]
        in_arcs: list[list[int]] = [[] for _ in range(n)]
        for a, (u, v) in enumerate(arcs):
            out_arcs[u].append(a)
            in_arcs[v].append(a)
        m = int(float(params[rule.initiators_param]))
        if m > n:
            raise ValueError(f"{spec.id}: more initiators than processes")
        return {"n": n, "arcs": arcs, "out": out_arcs, "in": in_arcs, "fifo": rule.fifo,
                "rate": float(params[rule.rate_param]), "delay": float(params[rule.delay_param]),
                "money": int(float(params[rule.money_param])), "sends": int(float(params[rule.sends_param])),
                "interval": float(params[rule.interval_param]), "initiators": m}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("messages in transit", "processes recorded", "snapshots completed")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n, n_a = c["n"], len(c["arcs"])
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 529])))
        d.update(rng=rng, heap=[], seq=0, bal=np.full(n, c["money"], np.int64),
                 budget=np.full(n, c["sends"] if c["sends"] > 0 else -1, np.int64),
                 chan_sum=np.zeros(n_a, np.int64), chan_count=np.zeros(n_a, np.int64), last=np.zeros(n_a),
                 active=False, pending=False, snaps={k: [] for k in _SNAP_FIELDS}, detected=False, snap=None)
        for i in range(n):
            self._push(d, float(rng.exponential(1 / c["rate"])), ("act", i))
        self._push(d, c["interval"], ("initiate",))

    def _push(self, d: dict[str, Any], t: float, item: tuple[Any, ...]) -> None:
        d["seq"] += 1
        heapq.heappush(d["heap"], (t, d["seq"], item))

    def _transmit(self, state: SteppedState, t: float, arc: int, item: tuple[Any, ...]) -> None:
        c, d = state.compiled.data, state.data
        arrive = t + float(d["rng"].exponential(c["delay"]))
        if c["fifo"]:
            arrive = max(arrive, float(d["last"][arc]))
            d["last"][arc] = arrive
        self._push(d, arrive, item)

    def _terminated(self, d: dict[str, Any], bal: NDArray[np.int64], budget: NDArray[np.int64],
                    in_channels: int) -> bool:
        return in_channels == 0 and bool(np.all((budget == 0) | (bal == 0)))

    # ---- the snapshot -----------------------------------------------------------------------------
    def _start(self, state: SteppedState, t: float) -> None:
        c, d = state.compiled.data, state.data
        n, n_a = c["n"], len(c["arcs"])
        d["active"], d["pending"] = True, False
        d["snap"] = {"start": t, "recorded": np.zeros(n, np.bool_), "rec_bal": np.zeros(n, np.int64),
                     "rec_budget": np.zeros(n, np.int64), "open": np.zeros(n_a, np.bool_),
                     "marker": np.zeros(n_a, np.bool_), "chan": [[] for _ in range(n_a)], "orphans": 0, "in_flight": 0,
                     "seen": set(), "y_start": self._terminated(d, d["bal"], d["budget"], int(d["chan_count"].sum()))}
        self._observe(d)
        d["initiators"] = np.sort(d["rng"].choice(n, c["initiators"], replace=False))
        for p in d["initiators"]:
            if not d["snap"]["recorded"][p]:
                self._record_state(state, t, int(p))

    def _observe(self, d: dict[str, Any]) -> None:
        if d["active"]:
            d["snap"]["seen"].add((d["bal"].tobytes(), d["chan_sum"].tobytes()))

    def _record_state(self, state: SteppedState, t: float, p: int) -> None:
        c, d = state.compiled.data, state.data
        s = d["snap"]
        s["recorded"][p] = True
        s["rec_bal"][p], s["rec_budget"][p] = d["bal"][p], d["budget"][p]
        for a in c["in"][p]:
            if not s["marker"][a]:
                s["open"][a] = True
        for a in c["out"][p]:  # marker-sending rule
            self._transmit(state, t, a, ("marker", a))

    def _finish(self, state: SteppedState, t: float) -> None:
        d = state.data
        s = d["snap"]
        chan = np.asarray([sum(x) for x in s["chan"]], np.int64)
        n_msgs = sum(len(x) for x in s["chan"])
        definite = self._terminated(d, s["rec_bal"], s["rec_budget"], n_msgs)
        row = {"start": s["start"], "end": t, "recorded_total": int(s["rec_bal"].sum() + chan.sum()),
               "true_total": int(d["bal"].sum() + d["chan_sum"].sum()), "definite": definite,
               "y_start": s["y_start"],
               "y_end": self._terminated(d, d["bal"], d["budget"], int(d["chan_count"].sum())),
               "orphans": s["orphans"], "channel_messages": n_msgs, "in_flight": s["in_flight"],
               "seen": (s["rec_bal"].tobytes(), chan.tobytes()) in s["seen"]}
        for k in _SNAP_FIELDS:
            d["snaps"][k].append(row[k])
        d["last_recorded"] = s["rec_bal"].copy()
        d["active"] = False
        d["detected"] = d["detected"] or definite
        if d["pending"] and not definite:
            self._start(state, t)

    # ---- events -----------------------------------------------------------------------------------
    def _handle(self, state: SteppedState, t: float, item: tuple[Any, ...]) -> None:
        c, d = state.compiled.data, state.data
        kind = item[0]
        if kind == "act":
            p = item[1]
            self._push(d, t + float(d["rng"].exponential(1 / c["rate"])), item)
            if d["bal"][p] > 0 and d["budget"][p] != 0 and c["out"][p]:
                a = int(d["rng"].choice(c["out"][p]))
                amount = int(d["rng"].integers(1, int(d["bal"][p]) + 1))
                d["bal"][p] -= amount
                if d["budget"][p] > 0:
                    d["budget"][p] -= 1
                d["chan_sum"][a] += amount
                d["chan_count"][a] += 1
                post = bool(d["active"] and d["snap"]["recorded"][p])
                self._transmit(state, t, a, ("money", a, amount, post, d["snap"]["start"] if d["active"] else -1.0))
        elif kind == "money":
            _, a, amount, post, snap_start = item
            q = c["arcs"][a][1]
            d["bal"][q] += amount
            d["chan_sum"][a] -= amount
            d["chan_count"][a] -= 1
            if d["active"]:
                s = d["snap"]
                if s["recorded"][q] and s["open"][a]:
                    s["chan"][a].append(amount)
                mine = post and snap_start == s["start"]  # sent after its sender recorded, this snapshot
                if not s["recorded"][q] and mine:
                    s["orphans"] += 1
                if s["recorded"][q] and not mine:
                    s["in_flight"] += 1
        elif kind == "marker":
            a = item[1]
            q = c["arcs"][a][1]
            s = d["snap"]
            if not s["recorded"][q]:  # marker-receiving rule
                s["marker"][a] = True
                self._record_state(state, t, q)
            else:
                s["marker"][a] = True
                s["open"][a] = False
            if s["recorded"].all() and s["marker"].all():
                self._finish(state, t)
        else:  # initiate
            self._push(d, t + c["interval"], item)
            if d["active"]:
                d["pending"] = True
            elif not d["detected"]:
                self._start(state, t)
        self._observe(d)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        rec = float(d["snap"]["recorded"].sum()) if d["active"] else 0.0
        return [float(d["chan_count"].sum()), rec, float(len(d["snaps"]["start"]))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        end = float(state.step + 1)
        heap = d["heap"]
        while heap and heap[0][0] < end:
            t, _, item = heapq.heappop(heap)
            self._handle(state, t, item)
            if d["detected"]:
                break
        state.time = end
        return "absorbed" if d["detected"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        s = d["snaps"]
        done = len(s["start"])
        return {"snapshots": done,
                "conservation_errors": int(sum(a != b for a, b in zip(s["recorded_total"], s["true_total"],
                                                                      strict=True))),
                "orphans": int(sum(s["orphans"])), "unseen_states": int(sum(not x for x in s["seen"])),
                "false_detections": int(sum(x and not y for x, y in zip(s["definite"], s["y_end"], strict=True))),
                "missed_detections": int(sum(y and not x for x, y in zip(s["definite"], s["y_start"], strict=True))),
                "detected": bool(d["detected"]), "in_progress": bool(d["active"]),
                "recorded_now": int(d["snap"]["recorded"].sum()) if d["active"] else c["n"]}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        s = state.data["snaps"]
        out = {f"snapshot_{k}": np.asarray(s[k], np.float64 if k in ("start", "end") else
                                            (np.bool_ if k in ("definite", "y_start", "y_end", "seen") else np.int64))
               for k in _SNAP_FIELDS}
        out["initiators"] = np.asarray(state.data.get("initiators", []), np.int64)
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        rec = d.get("last_recorded", np.full(state.compiled.data["n"], -1, np.int64))
        return {"balance": np.asarray(d["bal"], np.int64), "recorded_balance": np.asarray(rec, np.int64)}
