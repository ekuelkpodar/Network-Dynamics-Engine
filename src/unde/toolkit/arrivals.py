"""B3 arrival overload (the E5 / E9 interface): point arrivals into finite service capacity.

Time is in explicit units (``time_unit``). Temporal arrivals (events per unit time on a line)
and spatial Poisson counts (points per unit area in a region) are different objects and are
produced by different functions, :func:`poisson_times` and :func:`spatial_poisson`.

:func:`finite_queue` is a first-come first-served queue with ``servers`` parallel servers,
exponential service and room for ``capacity`` customers in the system (waiting plus in
service). An arrival that finds the system full is *lost*. At the horizon the run is
censored: customers still waiting or in service are counted as such, never as served. The
ledger satisfies exactly

    arrivals = served + lost + waiting_at_end + in_service_at_end,

and the result records it; a violation raises.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


def poisson_times(rate: float, horizon: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """Event times of a homogeneous Poisson process on [0, horizon)."""
    if rate < 0 or horizon <= 0:
        raise ValueError("need rate >= 0 and horizon > 0")
    n = rng.poisson(rate * horizon)
    return np.sort(rng.uniform(0.0, horizon, size=n))


def superpose(streams: Sequence[NDArray[np.float64]]) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Merge event streams; returns times and the index of the stream each came from."""
    times = np.concatenate(list(streams)) if streams else np.empty(0)
    src = np.concatenate([np.full(len(s), i) for i, s in enumerate(streams)]).astype(np.int64)
    order = np.argsort(times, kind="stable")
    return times[order], src[order]


def spatial_poisson(density: float, width: float, height: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """Points of a homogeneous spatial Poisson process on a width x height rectangle."""
    if density < 0 or width <= 0 or height <= 0:
        raise ValueError("need density >= 0 and a positive rectangle")
    n = rng.poisson(density * width * height)
    return np.column_stack((rng.uniform(0, width, n), rng.uniform(0, height, n)))


@dataclass
class QueueLedger:
    arrivals: int = 0
    served: int = 0
    lost: int = 0
    waiting_at_end: int = 0
    in_service_at_end: int = 0
    waits: list[float] = field(default_factory=list)
    horizon: float = 0.0
    time_unit: str = "hour"

    @property
    def balance(self) -> int:
        return self.arrivals - self.served - self.lost - self.waiting_at_end - self.in_service_at_end

    def as_dict(self) -> dict[str, float | int | str]:
        return {"arrivals": self.arrivals, "served": self.served, "lost": self.lost,
                "waiting_at_end": self.waiting_at_end, "in_service_at_end": self.in_service_at_end,
                "balance": self.balance, "loss_fraction": self.lost / self.arrivals if self.arrivals else 0.0,
                "mean_wait_served": float(np.mean(self.waits)) if self.waits else 0.0,
                "horizon": self.horizon, "time_unit": self.time_unit}


def finite_queue(arrival_times: NDArray[np.float64], service_rate: float, servers: int, capacity: int,
                 horizon: float, rng: np.random.Generator, *, time_unit: str = "hour") -> QueueLedger:
    """FCFS M/M/c/K-style queue driven by given arrival times (see module docstring)."""
    if service_rate <= 0 or servers < 1 or capacity < servers or horizon <= 0:
        raise ValueError("need service_rate > 0, servers >= 1, capacity >= servers, horizon > 0")
    t = np.asarray(arrival_times, dtype=np.float64)
    if t.size and (np.any(np.diff(t) < 0) or t[0] < 0):
        raise ValueError("arrival times must be sorted and non-negative")
    led = QueueLedger(horizon=horizon, time_unit=time_unit)
    busy: list[float] = []           # completion times of customers in service
    queue: list[float] = []          # arrival times of waiting customers (FIFO)
    qhead = 0

    def complete_until(now: float) -> None:
        nonlocal qhead
        while busy and busy[0] <= now:
            done = heapq.heappop(busy)
            led.served += 1
            if qhead < len(queue):
                a = queue[qhead]
                qhead += 1
                led.waits.append(done - a)
                heapq.heappush(busy, done + rng.exponential(1.0 / service_rate))

    for a in t[t < horizon]:
        complete_until(float(a))
        led.arrivals += 1
        in_system = len(busy) + (len(queue) - qhead)
        if in_system >= capacity:
            led.lost += 1
        elif len(busy) < servers:
            led.waits.append(0.0)
            heapq.heappush(busy, float(a) + rng.exponential(1.0 / service_rate))
        else:
            queue.append(float(a))
    complete_until(horizon)
    led.in_service_at_end = len(busy)
    led.waiting_at_end = len(queue) - qhead
    if led.balance != 0:
        raise AssertionError(f"queue ledger does not balance: {led.as_dict()}")
    return led


def erlang_b(servers: int, offered_load: float) -> float:
    """Blocking probability of M/M/c/c with offered load a = lambda / mu (Erlang B recursion)."""
    b = 1.0
    for k in range(1, servers + 1):
        b = offered_load * b / (k + offered_load * b)
    return b
