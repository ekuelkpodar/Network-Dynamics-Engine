"""Engine E1, Lamport's clocks (L. Lamport, 'Time, clocks, and the ordering
of events in a distributed system', CACM 21(7), 558-565 (1978)).

Executes :class:`~unde.spec.LamportClockRule` on a static network (an arc
i -> j lets i send to j; an undirected link counts both ways).  Physical
time is continuous; one step is one time unit, and all events inside it are
handled in time order.

* ``logical``: each process has events at rate ``rate``; half are internal
  and half send a message to a random out-neighbour, delivered after an
  exponential delay of mean ``delay`` (so messages may overtake each
  other).  Clocks follow IR1 (add one before every event) and IR2 (a
  message carries its sending time; on receipt the clock is set to the
  larger of itself and the timestamp, then IR1 applies).
* ``mutex``: the five rules for granting one resource, among all processes
  (the source lets every process send to every other; the network's links
  are not used), with FIFO channels and the same delays.  Process 0 holds
  the resource at the start; every process makes ``requests`` requests at
  rate ``rate`` when idle and holds the resource for an exponential time of
  mean ``hold``.  Acknowledgments are always sent.
* ``physical``: clock i runs at a constant rate 1 + r_i with |r_i| <
  ``drift`` (PC1) and starts at a uniform reading in [0, ``offset``).  Every
  arc carries a message every ``period`` (random phase) with delay ``delay``
  (the known minimum mu) plus a uniform unpredictable part below
  ``jitter`` (xi); on receipt the clock is set to max(C, T_m + mu) (IR2').
  With ``synchronise=False`` messages do not reset clocks.
"""

from __future__ import annotations

import heapq
from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LamportClockRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


def directed_diameter(out: list[list[int]]) -> float:
    """Largest shortest-path arc count over ordered pairs (inf if the
    network is not strongly connected)."""
    n, best = len(out), 0
    for s in range(n):
        dist = [-1] * n
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in out[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    q.append(v)
        if min(dist) < 0:
            return float("inf")
        best = max(best, max(dist))
    return float(best)


class LamportClockEngine(SteppedEngine):
    """Engine E1 for Lamport's clocks (see the module docstring)."""

    code = "E1"
    default_max_steps = 200
    substrate_kinds = ("static",)
    time_label = "Time"
    needs_max_time = False
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LamportClockRule)
        for name in (rule.rate_param, rule.period_param, rule.hold_param):
            if float(params[name]) <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        for name in (rule.delay_param, rule.jitter_param, rule.offset_param):
            if float(params[name]) < 0:
                raise ValueError(f"{spec.id}: {name} must be at least 0")
        if not 0 <= float(params[rule.drift_param]) < 1:
            raise ValueError(f"{spec.id}: {rule.drift_param} must be in [0, 1)")
        r = float(params[rule.requests_param])
        if r != int(r) or r < 0:
            raise ValueError(f"{spec.id}: {rule.requests_param} must be a whole number")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LamportClockRule)
        n = graph.n_nodes
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        out = [sorted({int(v) for v in idx[ptr[u]:ptr[u + 1]] if int(v) != u}) for u in range(n)]
        if rule.mode == "mutex" and n < 2:
            raise ValueError(f"{spec.id}: mutual exclusion needs two processes")
        g = {k: float(params[getattr(rule, k + "_param")]) for k in
             ("rate", "delay", "jitter", "period", "drift", "offset", "hold")}
        return {"n": n, "out": out, "mode": rule.mode, "sync": rule.synchronise,
                "requests": int(float(params[rule.requests_param])),
                "diameter": directed_diameter(out) if rule.mode == "physical" else 0.0, **g}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        mode = compiled.data["mode"]
        if mode == "physical":
            return ("clock skew", "skew bound")
        if mode == "logical":
            return ("events", "messages in transit")
        return ("waiting requests", "holders")

    # ---- set-up -----------------------------------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n = c["n"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 530])))
        d.update(rng=rng, heap=[], seq=0, transit=0)
        if c["mode"] == "physical":
            kappa = c["drift"]
            d.update(rate=1 + rng.uniform(-kappa, kappa, n), base=rng.uniform(0, c["offset"], n) if c["offset"] > 0
                     else np.zeros(n), tb=np.zeros(n), skew_max=0.0, skew_hist=[], resets=0)
            for i in range(n):
                for j in c["out"][i]:
                    self._push(d, float(rng.uniform(0, c["period"])), ("tick", i, j))
            d["skew_now"] = self._skew(d, 0.0)
        elif c["mode"] == "logical":
            d.update(clock=np.zeros(n, np.int64), log=[], msg=0)
            for i in range(n):
                self._push(d, float(rng.exponential(1 / c["rate"])), ("event", i))
        else:
            d.update(clock=np.ones(n, np.int64), queue=[{0: 0} for _ in range(n)],
                     last=np.zeros((n, n), np.int64), chan=np.zeros((n, n)), holding=[False] * n,
                     requesting=[False] * n, own=[-1] * n, left=[c["requests"]] * n, grants=[],
                     requests_made=[])
            d["holding"][0] = True
            d["grants"].append([0, 0.0, -1.0, 0])
            self._push(d, float(rng.exponential(c["hold"])), ("release", 0))
            for i in range(1, n):
                if c["requests"] > 0:
                    self._push(d, float(rng.exponential(1 / c["rate"])), ("request", i))

    def _push(self, d: dict[str, Any], t: float, item: tuple[Any, ...]) -> None:
        d["seq"] += 1
        heapq.heappush(d["heap"], (t, d["seq"], item))

    # ---- physical clocks --------------------------------------------------------------------------
    @staticmethod
    def _read(d: dict[str, Any], t: float) -> NDArray[np.float64]:
        out: NDArray[np.float64] = d["base"] + d["rate"] * (t - d["tb"])
        return out

    def _skew(self, d: dict[str, Any], t: float) -> float:
        x = self._read(d, t)
        return float(x.max() - x.min())

    def _physical(self, state: SteppedState, t: float, item: tuple[Any, ...]) -> None:
        c, d = state.compiled.data, state.data
        rng = d["rng"]
        if item[0] == "tick":
            _, i, j = item
            stamp = float(self._read(d, t)[i])
            self._push(d, t + c["delay"] + float(rng.uniform(0, c["jitter"])), ("msg", j, stamp))
            self._push(d, t + c["period"], item)
            d["transit"] += 1
        else:
            _, j, stamp = item
            d["transit"] -= 1
            if not c["sync"]:
                return
            d["skew_max"] = max(d["skew_max"], self._skew(d, t))
            now = float(self._read(d, t)[j])
            if stamp + c["delay"] > now:
                d["base"][j], d["tb"][j] = stamp + c["delay"], t
                d["resets"] += 1
            d["skew_max"] = max(d["skew_max"], self._skew(d, t))

    # ---- logical clocks ---------------------------------------------------------------------------
    def _logical(self, state: SteppedState, t: float, item: tuple[Any, ...]) -> None:
        c, d = state.compiled.data, state.data
        rng, clock = d["rng"], d["clock"]
        if item[0] == "event":
            i = item[1]
            self._push(d, t + float(rng.exponential(1 / c["rate"])), item)
            clock[i] += 1  # IR1
            if c["out"][i] and rng.random() < 0.5:
                j = int(rng.choice(c["out"][i]))
                d["msg"] += 1
                d["log"].append((i, int(clock[i]), 1, d["msg"], t))
                self._push(d, t + float(rng.exponential(c["delay"])) if c["delay"] > 0 else t,
                           ("recv", j, int(clock[i]), d["msg"]))
                d["transit"] += 1
            else:
                d["log"].append((i, int(clock[i]), 0, -1, t))
        else:
            _, j, stamp, m = item
            clock[j] = max(int(clock[j]), stamp) + 1  # IR2(b), then IR1
            d["log"].append((j, int(clock[j]), 2, m, t))
            d["transit"] -= 1

    # ---- mutual exclusion -------------------------------------------------------------------------
    def _send(self, state: SteppedState, t: float, i: int, j: int, kind: str, stamp: int) -> None:
        c, d = state.compiled.data, state.data
        delay = float(d["rng"].exponential(c["delay"])) if c["delay"] > 0 else 0.0
        arrive = max(t + delay, float(d["chan"][i, j]))  # FIFO channel
        d["chan"][i, j] = arrive
        self._push(d, arrive, ("deliver", j, i, kind, stamp))
        d["transit"] += 1

    def _try_grant(self, state: SteppedState, t: float, i: int) -> None:
        c, d = state.compiled.data, state.data
        if not d["requesting"][i] or d["holding"][i]:
            return
        mine = (d["own"][i], i)
        if min((ts, p) for p, ts in d["queue"][i].items()) != mine:
            return
        if all(d["last"][i, j] > mine[0] for j in range(c["n"]) if j != i):
            d["holding"][i] = True
            d["grants"].append([i, t, -1.0, mine[0]])
            self._push(d, t + float(d["rng"].exponential(c["hold"])), ("release", i))

    def _mutex(self, state: SteppedState, t: float, item: tuple[Any, ...]) -> None:
        c, d = state.compiled.data, state.data
        n, clock = c["n"], d["clock"]
        kind = item[0]
        if kind == "request":  # rule 1
            i = item[1]
            clock[i] += 1
            stamp = int(clock[i])
            d["queue"][i][i] = stamp
            d["own"][i], d["requesting"][i] = stamp, True
            d["left"][i] -= 1
            d["requests_made"].append((i, stamp, t))
            for j in range(n):
                if j != i:
                    self._send(state, t, i, j, "request", stamp)
            self._try_grant(state, t, i)
        elif kind == "release":  # rule 3
            i = item[1]
            clock[i] += 1
            d["queue"][i].pop(i, None)
            d["holding"][i] = d["requesting"][i] = False
            for g in reversed(d["grants"]):
                if g[0] == i and g[2] < 0:
                    g[2] = t
                    break
            for j in range(n):
                if j != i:
                    self._send(state, t, i, j, "release", int(clock[i]))
            if d["left"][i] > 0:
                self._push(d, t + float(d["rng"].exponential(1 / c["rate"])), ("request", i))
        else:  # a delivery: rules 2 and 4, or an acknowledgment
            _, j, i, what, stamp = item
            d["transit"] -= 1
            clock[j] = max(int(clock[j]), stamp) + 1
            d["last"][j, i] = max(int(d["last"][j, i]), stamp)
            if what == "request":
                d["queue"][j][i] = stamp
                self._send(state, t, j, i, "ack", int(clock[j]))
            elif what == "release":
                d["queue"][j].pop(i, None)
            self._try_grant(state, t, j)

    # ---- stepping ---------------------------------------------------------------------------------
    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        if c["mode"] == "physical":
            from ..analytic_clocks import lamport_skew_bound

            return [float(d["skew_now"]), lamport_skew_bound(int(c["diameter"]) if np.isfinite(c["diameter"])
                                                             else 0, c["drift"], c["period"], c["jitter"])
                    if np.isfinite(c["diameter"]) else float("nan")]
        if c["mode"] == "logical":
            return [float(len(d["log"])), float(d["transit"])]
        return [float(sum(d["requesting"][i] and not d["holding"][i] for i in range(c["n"]))),
                float(sum(d["holding"]))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        end = float(state.step + 1)
        handler = {"physical": self._physical, "logical": self._logical, "mutex": self._mutex}[c["mode"]]
        heap = d["heap"]
        while heap and heap[0][0] < end:
            t, _, item = heapq.heappop(heap)
            handler(state, t, item)
        state.time = end
        if c["mode"] == "physical":
            d["skew_now"] = self._skew(d, end)
            d["skew_max"] = max(d["skew_max"], d["skew_now"])
            d["skew_hist"].append(d["skew_max"])
            d["skew_max"] = d["skew_now"]
        if c["mode"] == "mutex" and not heap:
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        if c["mode"] == "physical":
            from ..analytic_clocks import lamport_skew_bound

            diam = c["diameter"]
            bound = lamport_skew_bound(int(diam), c["drift"], c["period"], c["jitter"]) if np.isfinite(diam) \
                else float("inf")
            settle = int(np.ceil(c["period"] * diam)) if np.isfinite(diam) else len(d["skew_hist"])
            later = d["skew_hist"][settle + 1:]
            return {"diameter": diam, "skew_bound": bound, "final_skew": float(d["skew_now"]),
                    "max_skew_after_settling": float(max(later)) if later else float("nan"),
                    "settle_time": settle, "resets": int(d["resets"])}
        if c["mode"] == "logical":
            return {"events": len(d["log"]), "messages": int(sum(1 for e in d["log"] if e[2] == 1)),
                    "max_clock": int(d["clock"].max())}
        grants = d["grants"]
        return {"grants": len(grants), "requests": len(d["requests_made"]),
                "unreleased": int(sum(1 for g in grants if g[2] < 0))}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        if c["mode"] == "logical":
            log = np.asarray(d["log"], np.float64).reshape(-1, 5)
            return {"event_process": log[:, 0].astype(np.int64), "event_clock": log[:, 1].astype(np.int64),
                    "event_kind": log[:, 2].astype(np.int64), "event_message": log[:, 3].astype(np.int64),
                    "event_time": log[:, 4]}
        if c["mode"] == "mutex":
            g = np.asarray(d["grants"], np.float64).reshape(-1, 4)
            rq = np.asarray(d["requests_made"], np.float64).reshape(-1, 3)
            return {"grant_process": g[:, 0].astype(np.int64), "grant_time": g[:, 1], "release_time": g[:, 2],
                    "grant_stamp": g[:, 3].astype(np.int64), "request_process": rq[:, 0].astype(np.int64),
                    "request_stamp": rq[:, 1].astype(np.int64), "request_time": rq[:, 2]}
        return {"skew_per_step": np.asarray(d["skew_hist"], np.float64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        if c["mode"] == "physical":
            return {"clock": self._read(d, state.time), "rate": np.asarray(d["rate"])}
        return {"clock": np.asarray(d["clock"], np.int64)}
