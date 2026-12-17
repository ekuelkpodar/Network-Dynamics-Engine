"""Engine E1, the broadcast storm problem and the schemes that reduce
rebroadcasts (Ni, Tseng, Chen, Sheu, Proc. MobiCom '99, 151 (1999)).

Executes :class:`~unde.spec.BroadcastStormRule` with no network: n hosts
are placed uniformly at random in a square map of side L, in units of the
transmission radius; two hosts hear each other when they are within one
unit.  The hosts are placed afresh for every broadcast (standing in for
the source's roaming hosts), and the broadcasting host is picked at random.

One step is one broadcast.  A transmission takes one time unit and is
heard at its end by every host in range.  A host that hears the message
for the first time waits a random time, uniform on [0, W), and then
rebroadcasts unless its scheme inhibits it (Section 3):

* ``flooding``: always rebroadcasts;
* ``probabilistic``: rebroadcasts with probability P, decided at once;
* ``counter``: cancelled once the message has been heard C times;
* ``distance``: cancelled once a sender closer than D has been heard;
* ``location``: cancelled once the share of its range not covered by the
  senders heard is below A (estimated on a fixed sample of points).

The medium access is reduced to carrier sense: a host whose wait ends
while a neighbour is transmitting waits for the medium to clear and then
for a new random wait (so it can hear further copies first, as in the
source's Section 3.2).  There is no collision: every transmission is
received (the source simulates IEEE 802.11 CSMA/CA, with collisions).
Metrics as in Section 4: reachability RE (hosts receiving over hosts
reachable from the source), saved rebroadcast SRB = (r - t)/r, and
latency (time at which the last rebroadcast ends).
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_broadcast import bs_disk_points
from ..run.config import InitSpec, StopSpec
from ..spec import BroadcastStormRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

_POINTS = bs_disk_points(400, 456)


class BroadcastStormEngine(SteppedEngine):
    """Engine E1 for the broadcast storm schemes (see the module docstring)."""

    code = "E1"
    default_max_steps = 200
    substrate_kinds = ("none",)
    time_label = "Broadcast"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BroadcastStormRule)
        n = float(params[rule.hosts_param])
        if n != int(n) or n < 2:
            raise ValueError(f"{spec.id}: {rule.hosts_param} must be a whole number, at least 2")
        c = float(params[rule.counter_param])
        if c != int(c) or c < 1:
            raise ValueError(f"{spec.id}: {rule.counter_param} must be a whole number, at least 1")
        if not float(params[rule.map_param]) > 0:
            raise ValueError(f"{spec.id}: {rule.map_param} must be positive")
        if not 0.0 <= float(params[rule.probability_param]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.probability_param} must be in [0, 1]")
        for name in (rule.wait_param, rule.distance_param, rule.coverage_param):
            if not float(params[name]) >= 0:
                raise ValueError(f"{spec.id}: {name} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BroadcastStormRule)
        g = {k: float(params[getattr(rule, k + "_param")])
             for k in ("map", "wait", "probability", "distance", "coverage")}
        return {"n": int(float(params[rule.hosts_param])), "C": int(float(params[rule.counter_param])),
                "scheme": rule.scheme, **g}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("reachability", "saved rebroadcast", "latency")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 456])))
        state.data.update(rng=rng, last=(float("nan"), float("nan"), float("nan")), re=[], srb=[], lat=[],
                          heard=[], neighbours=[])

    def _broadcast(self, state: SteppedState) -> tuple[float, float, float]:
        c, d = state.compiled.data, state.data
        rng: np.random.Generator = d["rng"]
        n = c["n"]
        pos = rng.random((n, 2)) * c["map"]
        diff = pos[:, None, :] - pos[None, :, :]
        near = (diff ** 2).sum(axis=2) <= 1.0
        np.fill_diagonal(near, False)
        nbrs = [np.flatnonzero(near[v]) for v in range(n)]
        d["neighbours"].append(float(near.sum()) / n)
        src = int(rng.integers(n))
        # hosts reachable from the source
        seen = np.zeros(n, np.bool_)
        seen[src] = True
        stack = [src]
        while stack:
            v = stack.pop()
            for u in nbrs[v]:
                if not seen[u]:
                    seen[u] = True
                    stack.append(int(u))
        reachable = int(seen.sum()) - 1
        got = np.zeros(n, np.bool_)
        got[src] = True
        count = np.zeros(n, np.int64)
        dmin = np.full(n, np.inf)
        uncovered: dict[int, NDArray[np.bool_]] = {}
        state_of = np.zeros(n, np.int64)  # 0 idle, 1 waiting, 2 sent, 3 inhibited
        # events (time, kind 0 = hear / 1 = start sending, host, sender); the source sends at time 0
        heap: list[tuple[float, int, int, int]] = [(1.0, 0, int(u), src) for u in nbrs[src]]
        heapq.heapify(heap)
        busy = np.zeros(n)  # time until which a host senses a neighbour transmitting
        busy[nbrs[src]] = 1.0
        sent, latency = 0, 1.0
        scheme = c["scheme"]
        while heap:
            t, kind, h, s = heapq.heappop(heap)
            if kind == 1:
                if state_of[h] != 1:
                    continue
                if busy[h] > t:  # carrier sense: wait for the medium to clear, then back off again
                    heapq.heappush(heap, (busy[h] + float(rng.random()) * c["wait"], 1, h, h))
                    continue
                state_of[h] = 2
                sent += 1
                latency = max(latency, t + 1.0)
                for u in nbrs[h]:
                    heapq.heappush(heap, (t + 1.0, 0, int(u), h))
                    busy[u] = max(busy[u], t + 1.0)
                continue
            count[h] += 1
            dist = float(np.sqrt(((pos[h] - pos[s]) ** 2).sum()))
            dmin[h] = min(dmin[h], dist)
            if scheme == "location":
                pts = pos[h] + _POINTS
                free = ((pts - pos[s]) ** 2).sum(axis=1) > 1.0
                uncovered[h] = free if h not in uncovered else uncovered[h] & free
            first = not got[h]
            got[h] = True
            if h == src or state_of[h] in (2, 3):
                continue
            if first:
                go = True
                if scheme == "probabilistic":
                    go = bool(rng.random() < c["probability"])
                if go:
                    state_of[h] = 1
                    heapq.heappush(heap, (t + float(rng.random()) * c["wait"], 1, h, h))
                else:
                    state_of[h] = 3
                    continue
            if state_of[h] == 1:
                stop = ((scheme == "counter" and count[h] >= c["C"])
                        or (scheme == "distance" and dmin[h] < c["distance"])
                        or (scheme == "location" and float(uncovered[h].mean()) < c["coverage"]))
                if stop:
                    state_of[h] = 3
        r = int(got.sum()) - 1
        re = r / reachable if reachable else 1.0
        srb = (r - sent) / r if r else float("nan")
        d["heard"].append(float(count.sum()) / max(r, 1))
        return re, srb, latency

    def _row(self, state: SteppedState) -> list[float]:
        return [float(x) for x in state.data["last"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        re, srb, lat = self._broadcast(state)
        d["re"].append(re)
        d["srb"].append(srb)
        d["lat"].append(lat)
        d["last"] = (re, srb, lat)
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data

        def mean(x: list[float]) -> float:
            a = np.asarray(x, float)
            a = a[np.isfinite(a)]
            return float(a.mean()) if a.size else float("nan")

        return {"broadcasts": int(state.step), "reachability": mean(d["re"]),
                "saved_rebroadcast": mean(d["srb"]), "latency": mean(d["lat"]),
                "mean_neighbours": mean(d["neighbours"]), "receptions_per_host": mean(d["heard"])}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
