"""Engine E1, unsynchronised random access to one shared channel.

Executes :class:`~unde.spec.RandomAccessRule`.  There is no network: all
users send to one receiver over one channel.

New packets start as a Poisson process of rate (users x message rate).
Every packet lasts the packet duration tau.  Two packets overlap when their
starting times are less than tau apart; every packet that overlaps another
is lost and is started again at

    (its own end) + U x spread x tau,     U uniform on [0, 1),

independently for each lost packet.  A packet that overlaps no other is
delivered.  The simulation is exact and event by event (:func:`advance`):
starting times are taken in order from a heap of pending retransmissions
merged with the stream of new packets; because the starting times are in
order, a packet can only overlap the one before it and the one after it.

One step of the engine covers :data:`STEP_PACKETS` packet durations.  When
the channel has collapsed the number of packets waiting to be sent again
grows without end; a run stops with ``size-limit`` when it passes
:data:`MAX_BACKLOG`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RandomAccessRule
from .base import Compiled
from .rng import seed_state, uniform
from .stepped import SteppedEngine, SteppedState

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

#: packet durations covered by one step of the engine
STEP_PACKETS = 1000.0
#: packets waiting for retransmission above which a run ends with "size-limit"
MAX_BACKLOG = 20_000
#: largest number of new packets per packet duration (work per step stays bounded)
MAX_LOAD = 100.0

# positions in the real-valued state: time of the next new packet, start of the last packet
_NEXT_NEW, _LAST = 0, 1
# positions in the integer state
_SIZE, _FATE, _MESSAGES, _STARTS, _DELIVERED, _COLLIDED = 0, 1, 2, 3, 4, 5
# fate of the last packet started: lost (already rescheduled), still open, delivered (counted)
LOST, OPEN, DELIVERED = 0, 1, 2


@njit(cache=True)
def _push(heap, size, value):  # type: ignore[no-untyped-def]  # pragma: no cover - compiled
    i = size
    heap[i] = value
    while i > 0:
        parent = (i - 1) // 2
        if heap[parent] <= heap[i]:
            break
        heap[parent], heap[i] = heap[i], heap[parent]
        i = parent
    return size + 1


@njit(cache=True)
def _pop(heap, size):  # type: ignore[no-untyped-def]  # pragma: no cover - compiled
    top = heap[0]
    size -= 1
    heap[0] = heap[size]
    i = 0
    while True:
        left = 2 * i + 1
        if left >= size:
            break
        child = left
        if left + 1 < size and heap[left + 1] < heap[left]:
            child = left + 1
        if heap[i] <= heap[child]:
            break
        heap[i], heap[child] = heap[child], heap[i]
        i = child
    return top, size


@njit(cache=True, nogil=True)
def advance(heap, reals, ints, rng, until, rate, tau, spread):  # type: ignore[no-untyped-def]  # pragma: no cover
    """Process every packet that starts before ``until``.

    ``heap`` holds the starting times of the pending retransmissions (a binary
    heap of ``ints[_SIZE]`` entries), ``reals`` and ``ints`` the rest of the
    state (see the module's index constants).  ``rate`` is the rate of new
    packets, ``tau`` the packet duration, ``spread`` the largest random
    retransmission delay in packet durations.  Returns ``False`` if the heap
    became full (the run must end), else ``True``.
    """
    size = ints[_SIZE]
    capacity = heap.shape[0]
    while True:
        if size > 0 and heap[0] < reals[_NEXT_NEW]:
            if heap[0] >= until:
                break
            t, size = _pop(heap, size)
        else:
            t = reals[_NEXT_NEW]
            if t >= until:
                break
            reals[_NEXT_NEW] = t - math.log(1.0 - uniform(rng)) / rate
            ints[_MESSAGES] += 1
        ints[_STARTS] += 1
        if t - reals[_LAST] < tau:
            if size + 2 > capacity:
                ints[_SIZE] = size
                return False
            if ints[_FATE] == OPEN:
                size = _push(heap, size, reals[_LAST] + tau + uniform(rng) * spread * tau)
                ints[_COLLIDED] += 1
            size = _push(heap, size, t + tau + uniform(rng) * spread * tau)
            ints[_COLLIDED] += 1
            ints[_FATE] = LOST
        else:
            if ints[_FATE] == OPEN:
                ints[_DELIVERED] += 1
            ints[_FATE] = OPEN
        reals[_LAST] = t
    # nothing else starts before `until`: a packet that has ended by then is through
    if ints[_FATE] == OPEN and reals[_LAST] + tau <= until:
        ints[_DELIVERED] += 1
        ints[_FATE] = DELIVERED
    ints[_SIZE] = size
    return True


def overlapping(starts: Floats, tau: float) -> NDArray[np.bool_]:
    """Which packets are lost, given all starting times in increasing order:
    those that start less than ``tau`` after the packet before them or less
    than ``tau`` before the packet after them."""
    starts = np.asarray(starts, np.float64)
    if starts.size and np.any(np.diff(starts) < 0.0):
        raise ValueError("starting times must be in increasing order")
    close = np.diff(starts) < tau
    lost = np.zeros(starts.size, bool)
    lost[1:] |= close
    lost[:-1] |= close
    return lost


class RandomAccessEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.RandomAccessRule` (see the module docstring)."""

    code = "E1"
    default_max_steps = 1_000_000
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RandomAccessRule)
        users = float(params[rule.users])
        if users != int(users) or users < 1:
            raise ValueError(f"{spec.id}: {rule.users} must be a whole number, 1 or more")
        for name in (rule.message_rate, rule.packet_duration):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be greater than 0")
        if float(params[rule.retransmission_spread]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.retransmission_spread} must not be negative")
        load = users * float(params[rule.message_rate]) * float(params[rule.packet_duration])
        if load > MAX_LOAD:
            raise ValueError(f"{spec.id}: users x {rule.message_rate} x {rule.packet_duration} is "
                             f"{load:.4g} new packets per packet duration; at most {MAX_LOAD:.0f} "
                             "(the channel carries at most 0.184)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, RandomAccessRule)
        users = int(float(params[rule.users]))
        tau = float(params[rule.packet_duration])
        rate = users * float(params[rule.message_rate])
        return {"users": users, "tau": tau, "rate": rate, "offered": rate * tau,
                "spread": float(params[rule.retransmission_spread])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("channel utilization (delivered packets x duration / time)",
                "channel traffic (all packets sent x duration / time)",
                "packets waiting to be sent again")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = seed_state(np.uint64(state.seed))
        reals = np.zeros(2, np.float64)
        reals[_NEXT_NEW] = -math.log(1.0 - uniform(rng)) / c["rate"]
        reals[_LAST] = -math.inf
        ints = np.zeros(6, np.int64)
        ints[_FATE] = LOST  # no earlier packet to settle
        state.data.update(rng=rng, heap=np.empty(MAX_BACKLOG + 8, np.float64), reals=reals, ints=ints,
                          row=[0.0, 0.0, 0.0], marks=[])

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        ints = d["ints"]
        span = STEP_PACKETS * c["tau"]
        until = state.time + span
        if stop.max_time is not None and until > stop.max_time > state.time:
            until = float(stop.max_time)
        before = ints.copy()
        ok = bool(advance(d["heap"], d["reals"], ints, d["rng"], until, c["rate"], c["tau"], c["spread"]))
        elapsed = until - state.time
        state.time = until
        d["row"] = [float(ints[_DELIVERED] - before[_DELIVERED]) * c["tau"] / elapsed,
                    float(ints[_STARTS] - before[_STARTS]) * c["tau"] / elapsed, float(ints[_SIZE])]
        # counts at the end of every step, for the averages over the second half of a run
        d["marks"].append((state.time, int(ints[_DELIVERED]), int(ints[_STARTS])))
        if not ok or int(ints[_SIZE]) > MAX_BACKLOG:
            return "size-limit"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        ints, tau, t = d["ints"], c["tau"], state.time
        delivered, starts = int(ints[_DELIVERED]), int(ints[_STARTS])
        out = {"users": int(c["users"]), "offered_utilization": float(c["offered"]),
               "messages": int(ints[_MESSAGES]), "packets_sent": starts, "packets_delivered": delivered,
               "packets_lost": int(ints[_COLLIDED]), "packets_waiting": int(ints[_SIZE]),
               "utilization": delivered * tau / t if t > 0 else 0.0,
               "traffic": starts * tau / t if t > 0 else 0.0,
               "sent_per_delivered": starts / delivered if delivered else 0.0}
        # the same over the second half of the run (from the step that ended nearest to half time)
        marks = d["marks"]
        late_u = late_g = 0.0
        if len(marks) >= 2:
            k = int(np.searchsorted([m[0] for m in marks], t / 2.0))
            k = min(k, len(marks) - 2)
            t0, d0, s0 = marks[k]
            late_u = (delivered - d0) * tau / (t - t0)
            late_g = (starts - s0) * tau / (t - t0)
        out["late_utilization"] = float(late_u)
        out["late_traffic"] = float(late_g)
        out["late_traffic_formula"] = float(late_g * math.exp(-2.0 * late_g))
        return out


__all__ = ["DELIVERED", "LOST", "MAX_BACKLOG", "MAX_LOAD", "OPEN", "STEP_PACKETS", "RandomAccessEngine",
           "advance", "overlapping"]
