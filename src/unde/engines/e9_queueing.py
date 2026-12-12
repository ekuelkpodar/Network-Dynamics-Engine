"""Engine E9: queueing and particle models, simulated event by event.

Executes :class:`~unde.spec.QueueRule` specs.  Two processes are implemented.

``supermarket`` (continuous time).  Customers arrive as a Poisson stream of
rate ``arrival_rate * servers``; each samples ``choices`` servers and joins the
one with the fewest customers; every server works first-in first-out with
exponential service times of mean 1.  The state changes only at arrivals and
departures, and the time to the next one is exponential with rate
``arrival_rate * servers + (number of busy servers)``, so the run is sampled
exactly, event by event, with no time step.  Because service is exponential,
"the next departure is from a busy server chosen uniformly" is exact.  Every
customer's arrival time is kept (one linked list per server), so the time each
customer spends in the system is measured directly rather than inferred.

``priority-list`` (discrete time).  A list of fixed length; at each time step
one task is executed (the highest priority with probability ``p``, otherwise
one chosen uniformly from the list) and replaced by a new task with a fresh
priority, uniform on [0, 1].

A run needs an end time.  It is recorded at ``OUTPUT_STEPS`` equally spaced
instants; the recording grid does not influence the trajectory (a pending event
is carried across grid points, and random numbers are consumed in a fixed
amount per event), so a run to time T and the first half of a run to time 2T
are the same sample path.
"""

from __future__ import annotations

import math
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, QueueRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

OUTPUT_STEPS = 200
#: the shares of servers with at least 1 .. TAILS customers are tracked
TAILS = 16
#: shares reported as result tiles
SHOWN_TAILS = 5
#: events (supermarket) or time steps (priority list) per block of random numbers: the
#: first block is small, so that short runs draw little, and each next one twice as
#: large up to the maximum.  How the stream is cut into blocks does not change the run.
FIRST_BLOCK, BLOCK = 256, 16_384
#: smallest pool of customer slots (the pool doubles whenever it runs out)
MIN_SLOTS = 1024

_DONE, _NEED_RANDOM, _NEED_SLOTS = 0, 1, 2
# positions in the integer and float work arrays of the supermarket kernel
_FREE, _NBUSY, _TOTAL, _LONGEST, _POS = 0, 1, 2, 3, 4
_SUM, _SUMSQ, _COUNT, _AREA, _T, _PENDING = 0, 1, 2, 3, 4, 5


@numba.njit(cache=True, nogil=True)
def _supermarket(t_end: float, warmup: float, lam: float, d: int, without: bool,
                 u: NDArray[np.float64], qlen: NDArray[np.int64], head: NDArray[np.int64],
                 tail: NDArray[np.int64], arrived: NDArray[np.float64], nxt: NDArray[np.int64],
                 busy: NDArray[np.int64], busypos: NDArray[np.int64], perm: NDArray[np.int64],
                 m: NDArray[np.int64], area: NDArray[np.float64], iw: NDArray[np.int64],
                 fw: NDArray[np.float64]) -> int:  # pragma: no cover - compiled
    """Advance the supermarket system to ``t_end`` or until it needs more random
    numbers or more customer slots.  All state is in the arrays, so the call can
    be repeated; returns one of ``_DONE``, ``_NEED_RANDOM``, ``_NEED_SLOTS``."""
    n = qlen.size
    per_event = d + 2
    k_tails = m.size - 1
    arrival_rate = lam * n
    while True:
        pos = iw[_POS]
        rate = arrival_rate + iw[_NBUSY]
        if fw[_PENDING] < 0.0:
            if pos + per_event > u.size:
                return _NEED_RANDOM
            fw[_PENDING] = fw[_T] - math.log(1.0 - u[pos]) / rate
        t_new = min(fw[_PENDING], t_end)
        is_arrival = u[pos + 1] * rate < arrival_rate
        if fw[_PENDING] <= t_end and is_arrival and iw[_FREE] < 0:
            return _NEED_SLOTS
        dt = t_new - max(fw[_T], warmup)
        if dt > 0.0:
            fw[_AREA] += iw[_TOTAL] * dt
            for i in range(1, k_tails + 1):
                area[i] += m[i] * dt
        fw[_T] = t_new
        if fw[_PENDING] > t_end:
            return _DONE
        fw[_PENDING] = -1.0
        t = t_new
        if is_arrival:
            best = -1
            for k in range(d):
                if without:
                    j = k + int(u[pos + 2 + k] * (n - k))
                    if j >= n:
                        j = n - 1
                    c = perm[j]
                    perm[j] = perm[k]
                    perm[k] = c
                else:
                    c = int(u[pos + 2 + k] * n)
                    if c >= n:
                        c = n - 1
                if best < 0 or qlen[c] < qlen[best]:
                    best = c
            slot = iw[_FREE]
            iw[_FREE] = nxt[slot]
            arrived[slot] = t
            nxt[slot] = -1
            if qlen[best] == 0:
                head[best] = slot
                busypos[best] = iw[_NBUSY]
                busy[iw[_NBUSY]] = best
                iw[_NBUSY] += 1
            else:
                nxt[tail[best]] = slot
            tail[best] = slot
            qlen[best] += 1
            q = qlen[best]
            if q <= k_tails:
                m[q] += 1
            iw[_TOTAL] += 1
            if q > iw[_LONGEST]:
                iw[_LONGEST] = q
        else:
            b = int(u[pos + 2] * iw[_NBUSY])
            if b >= iw[_NBUSY]:
                b = iw[_NBUSY] - 1
            s = busy[b]
            slot = head[s]
            if arrived[slot] >= warmup:
                spent = t - arrived[slot]
                fw[_SUM] += spent
                fw[_SUMSQ] += spent * spent
                fw[_COUNT] += 1.0
            head[s] = nxt[slot]
            nxt[slot] = iw[_FREE]
            iw[_FREE] = slot
            q = qlen[s]
            if q <= k_tails:
                m[q] -= 1
            qlen[s] = q - 1
            iw[_TOTAL] -= 1
            if q == 1:
                tail[s] = -1
                last = busy[iw[_NBUSY] - 1]
                busy[b] = last
                busypos[last] = b
                iw[_NBUSY] -= 1
        iw[_POS] = pos + per_event


@numba.njit(cache=True, nogil=True)
def _priority_list(t: int, t_end: int, p: float, u: NDArray[np.float64], pos: int,
                   priority: NDArray[np.float64], added: NDArray[np.int64],
                   waits: NDArray[np.int64], added_out: NDArray[np.int64],
                   k: int) -> tuple[int, int, int]:  # pragma: no cover - compiled
    """Do time steps ``t + 1 .. t_end`` of the priority list, or as many as the
    random numbers allow.  Returns the time reached, the position in ``u`` and
    the number of executed tasks written to ``waits`` / ``added_out``."""
    length = priority.size
    while t < t_end and pos + 3 <= u.size:
        if u[pos] < p:
            idx = 0
            for i in range(1, length):
                if priority[i] > priority[idx]:
                    idx = i
        else:
            idx = int(u[pos + 1] * length)
            if idx >= length:
                idx = length - 1
        t += 1
        waits[k] = t - added[idx]
        added_out[k] = added[idx]
        k += 1
        priority[idx] = u[pos + 2]
        added[idx] = t
        pos += 3
    return t, pos, k


def _whole(spec: ModelSpec, params: dict[str, Any], name: str) -> int:
    v = float(params[name])
    if v != int(v):
        raise ValueError(f"{spec.id}: {name} must be a whole number")
    return int(v)


def _next_block(d: dict[str, Any]) -> int:
    size = int(d.get("block", FIRST_BLOCK))
    d["block"] = min(2 * size, BLOCK)
    return size


class QueueingEngine(SteppedEngine):
    """Engine E9.  Runs start empty (supermarket) or with a full list of new
    tasks (priority list); there is no free initial condition."""

    code = "E9"
    default_max_steps = 1_000_000
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True
    threaded = True  # the kernels release the GIL

    # ---- parameters ------------------------------------------------------
    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, QueueRule)
        if rule.process == "supermarket":
            n, d = _whole(spec, params, "servers"), _whole(spec, params, "choices")
            lam = float(params["arrival_rate"])
            if not 0.0 < lam < 1.0:
                raise ValueError(f"{spec.id}: arrival_rate must be above 0 and below 1 "
                                 "(the service rate); at 1 or more the queues grow without bound")
            if params["sampling"] == "without-replacement" and d > n:
                raise ValueError(f"{spec.id}: cannot sample {d} different servers out of {n}")
        else:
            _whole(spec, params, "list_length")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        if rule.process == "supermarket":
            return {"process": rule.process, "n": _whole(spec, params, "servers"),
                    "d": _whole(spec, params, "choices"), "lam": float(params["arrival_rate"]),
                    "without": params["sampling"] == "without-replacement",
                    "warmup": float(params["warmup"])}
        return {"process": rule.process, "L": _whole(spec, params, "list_length"),
                "p": float(params["p"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.data["process"] == "supermarket":
            return ("customers per server", "busy share", "share with 2 or more",
                    "share with 3 or more", "longest queue")
        return ("mean priority on list", "oldest task on list", "longest wait so far")

    # ---- run -------------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        d["rng"] = generator(state.seed)
        if c["process"] == "supermarket":
            n = c["n"]
            slots = max(MIN_SLOTS, 4 * n)
            nxt = np.arange(1, slots + 1, dtype=np.int64)
            nxt[-1] = -1
            iw = np.zeros(5, np.int64)
            fw = np.zeros(6, np.float64)
            fw[_PENDING] = -1.0
            d.update(qlen=np.zeros(n, np.int64), head=np.full(n, -1, np.int64),
                     tail=np.full(n, -1, np.int64), arrived=np.zeros(slots, np.float64), nxt=nxt,
                     busy=np.zeros(n, np.int64), busypos=np.zeros(n, np.int64),
                     perm=np.arange(n, dtype=np.int64), m=np.zeros(TAILS + 1, np.int64),
                     area=np.zeros(TAILS + 1, np.float64), iw=iw, fw=fw,
                     u=np.empty(0, np.float64))
        else:
            length = c["L"]
            d.update(priority=d["rng"].random(length), added=np.zeros(length, np.int64),
                     u=np.empty(0, np.float64), pos=0, t=0, waits=[], added_out=[],
                     n_done=0, n_at_once=0, sum_wait=0, longest=0)

    def _next_time(self, state: SteppedState, stop: StopSpec, whole: bool) -> float:
        if stop.max_time is None:
            raise ValueError("a queueing model has no natural end: give a max_time")
        end = float(math.floor(stop.max_time)) if whole else float(stop.max_time)
        dt = end / OUTPUT_STEPS
        if whole:
            dt = float(max(1, math.ceil(dt)))
        t1 = state.time + dt
        return end if t1 > end - 1e-9 * dt else t1

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if c["process"] == "supermarket":
            t1 = self._next_time(state, stop, whole=False)
            self._run_supermarket(c, d, t1)
        else:
            t1 = self._next_time(state, stop, whole=True)
            self._run_priority(c, d, int(t1))
        state.time = t1
        assert stop.max_time is not None
        whole_end = math.floor(stop.max_time) if c["process"] != "supermarket" else stop.max_time
        return "time-limit" if t1 >= whole_end else None

    @staticmethod
    def _run_supermarket(c: dict[str, Any], d: dict[str, Any], t1: float) -> None:
        per_event = c["d"] + 2
        while True:
            status = _supermarket(t1, c["warmup"], c["lam"], c["d"], c["without"], d["u"],
                                  d["qlen"], d["head"], d["tail"], d["arrived"], d["nxt"],
                                  d["busy"], d["busypos"], d["perm"], d["m"], d["area"],
                                  d["iw"], d["fw"])
            if status == _DONE:
                return
            if status == _NEED_RANDOM:
                d["u"] = d["rng"].random(_next_block(d) * per_event)
                d["iw"][_POS] = 0
            else:  # double the pool of customer slots; the new ones form the free list
                old = d["arrived"].size
                d["arrived"] = np.concatenate([d["arrived"], np.zeros(old, np.float64)])
                more = np.arange(old + 1, 2 * old + 1, dtype=np.int64)
                more[-1] = -1
                d["nxt"] = np.concatenate([d["nxt"], more])
                d["iw"][_FREE] = old

    @staticmethod
    def _run_priority(c: dict[str, Any], d: dict[str, Any], t1: int) -> None:
        n_steps = t1 - d["t"]
        if n_steps <= 0:
            return
        waits = np.empty(n_steps, np.int64)
        added_out = np.empty(n_steps, np.int64)
        k = 0
        while d["t"] < t1:
            if d["pos"] + 3 > d["u"].size:
                d["u"] = d["rng"].random(3 * _next_block(d))
                d["pos"] = 0
            d["t"], d["pos"], k = _priority_list(d["t"], t1, c["p"], d["u"], d["pos"],
                                                 d["priority"], d["added"], waits, added_out, k)
        d["waits"].append(waits)
        d["added_out"].append(added_out)
        d["n_done"] += n_steps
        d["n_at_once"] += int(np.count_nonzero(waits == 1))
        d["sum_wait"] += int(waits.sum())
        d["longest"] = max(d["longest"], int(waits.max()))

    # ---- output ----------------------------------------------------------
    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        if c["process"] == "supermarket":
            n = c["n"]
            return [d["iw"][_TOTAL] / n, d["m"][1] / n, d["m"][2] / n, d["m"][3] / n,
                    float(d["qlen"].max())]
        return [float(d["priority"].mean()), float(d["t"] - d["added"].min()), float(d["longest"])]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        nan = float("nan")
        if c["process"] == "supermarket":
            fw = d["fw"]
            count = float(fw[_COUNT])
            mean = float(fw[_SUM]) / count if count else nan
            var = ((float(fw[_SUMSQ]) - count * mean * mean) / (count - 1.0)) if count > 1 else nan
            span = float(fw[_T]) - c["warmup"]
            out: dict[str, Any] = {
                "mean_time": mean, "variance_time": var, "customers_served": int(count),
                "mean_customers_per_server": float(fw[_AREA]) / (span * c["n"]) if span > 0 else nan,
            }
            for i in range(1, SHOWN_TAILS + 1):
                out[f"share_{i}_or_more"] = (float(d["area"][i]) / (span * c["n"])
                                             if span > 0 else nan)
            out["longest_queue"] = int(d["iw"][_LONGEST])
            return out
        done = int(d["n_done"])
        return {"tasks_done": done,
                "mean_wait": d["sum_wait"] / done if done else nan,
                "share_done_at_once": d["n_at_once"] / done if done else nan,
                "longest_wait": int(d["longest"]),
                "oldest_task_on_list": int(d["t"] - d["added"].min())}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        if c["process"] == "supermarket":
            return {}
        empty = np.empty(0, np.int64)
        return {"waiting_time": np.concatenate(d["waits"]) if d["waits"] else empty,
                "added": np.concatenate(d["added_out"]) if d["added_out"] else empty}
