"""Engine E9, metastable failure of a database under client retries (N.
Bronson, A. Aghayev, A. Charapko and T. Zhu, 'Metastable failures in
distributed systems', HotOS '21, 221-227, Section 2.1 and Fig. 2).

Executes :class:`~unde.spec.RetryStormRule`.  A stateless web application
sends one database query per user request; user requests arrive as a
Poisson stream of ``load`` per second.  If a query has not returned after
``timeout`` seconds the application sends one retry query (Section 2.1;
``max_retries`` retries in general, each after a further timeout), and
gives up on the request when the last one times out too.  The database is
a single first-come-first-served server that completes ``capacity``
queries per second (deterministic service), so it answers in well under
100 ms below capacity, and above capacity its delay grows until its queue
holds ``queue_limit`` seconds of work; queries that find the queue full are
dropped (Section 2.1 only says that latency becomes "an order of magnitude
worse" above capacity; the limit, two seconds by default, keeps it bounded
and above the timeout).  It keeps working on queries whose client has
already given up: that work is wasted.  A retry budget (``retry_budget`` retries per second, a token
bucket holding at most one second of tokens; zero means no budget) caps
the retry rate.

The trigger is a network outage of ``outage`` seconds starting at
``outage_start``: queries and retries sent during it are held and reach
the database together when the link comes back (Section 2.1: "all the
packets lost during the outage are retransmitted").  Optionally the load
changes to ``new_load`` at ``change_at`` (the corrective push of Section 1).

The engine generates the request stream up front, merges first queries and
retries in order of sending (a retry of a request is sent exactly one
timeout after its previous query, so each stream is already sorted) and
gives each query its completion time c = max(arrival, previous c) + 1/C.
Each step reports one second: the query rate reaching the database, the
goodput (requests answered in time, by the second they were sent) and the
mean delay of the queries that arrived.

Checked: the case of Section 2.1 (280 QPS, 10 s outage, 1 s timeout, one
retry: the database then sees 560 QPS and goodput stays at zero), the
thresholds of Fig. 2 (stable below 150 QPS = capacity / 2, recovery needs
the load below 150 QPS or retries below 20 QPS = 300 - 280), and the
trigger-intensity remark of Section 4.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RetryStormRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("load", "capacity", "queue_limit", "timeout", "max_retries", "retry_budget",
         "outage_start", "outage", "new_load", "change_at", "horizon")
MAX_QUERIES = 20_000_000


def request_times(rng: np.random.Generator, load: float, new_load: float, change_at: float,
                  horizon: float) -> NDArray[np.float64]:
    """Poisson request times on [0, horizon): rate ``load`` before ``change_at``, ``new_load``
    after it."""
    parts = []
    for rate, a, b in ((load, 0.0, min(change_at, horizon)), (new_load, change_at, horizon)):
        if b > a and rate > 0:
            n = rng.poisson(rate * (b - a))
            parts.append(np.sort(a + (b - a) * rng.random(n)))
    return np.concatenate(parts) if parts else np.empty(0)


@numba.njit(cache=True)
def serve(t: NDArray[np.float64], capacity: float, timeout: float, max_retries: int,
          budget: float, o0: float, o1: float, horizon: float, max_delay: float
          ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64],
                     NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Run the FIFO database on request times ``t``.

    Returns per-second bins of: queries reaching the database, of them retries, summed delay
    (completion - arrival) of the queries it served, requests answered in time (binned by the
    second the request was sent) and queries dropped at a full queue, and per request the
    number of queries sent.
    """
    nb = int(np.ceil(horizon))
    arrivals = np.zeros(nb)
    retries = np.zeros(nb)
    delay = np.zeros(nb)
    good = np.zeros(nb)
    dropped = np.zeros(nb)
    n = len(t)
    sent = np.ones(n, np.int64)
    s = 1.0 / capacity
    last = 0.0
    # pending retries live in a FIFO ring: (request, send time); send times are increasing
    # because every query of a request is sent exactly one timeout after the previous one
    size = n * max(max_retries, 1) + 1
    q_req = np.empty(size, np.int64)
    q_time = np.empty(size)
    head = 0
    tail = 0
    tokens = budget if budget < 1e300 else 0.0
    t_tok = 0.0
    i = 0
    while i < n or head < tail:
        # next query in order of sending: a first query or a retry check
        if head < tail and (i >= n or q_time[head] <= t[i]):
            r = q_req[head]
            ts = q_time[head]
            head += 1
            if budget < 1e300:
                tokens = min(budget, tokens + (ts - t_tok) * budget)
                t_tok = ts
                if tokens < 1.0:
                    continue  # no retry allowed: the request is lost
                tokens -= 1.0
            is_retry = True
        else:
            r = i
            ts = t[i]
            i += 1
            is_retry = False
        if ts >= horizon:
            continue
        a = ts
        if o0 <= ts < o1:
            a = o1  # held during the outage, delivered when the link returns
        if last - a >= max_delay:
            c = np.inf  # the queue is full: the query is dropped and simply times out
            if a < horizon:
                dropped[int(a)] += 1.0
        else:
            c = max(a, last) + s
            last = c
        if a < horizon:
            b = int(a)
            arrivals[b] += 1.0
            if c < np.inf:
                delay[b] += c - a
            if is_retry:
                retries[b] += 1.0
        if c <= ts + timeout:
            b = int(t[r])
            good[b] += 1.0
        elif sent[r] <= max_retries:
            sent[r] += 1
            q_req[tail] = r
            q_time[tail] = ts + timeout
            tail += 1
    return arrivals, retries, delay, good, dropped, sent


class RetryStormEngine(SteppedEngine):
    """Engine E9 for retry storms (see the module docstring)."""

    code = "E9"
    default_max_steps = 1_000_000
    time_label = "Seconds"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: RetryStormRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RetryStormRule)
        c = self._values(params, rule)
        if c["load"] < 0 or c["new_load"] < 0:
            raise ValueError(f"{spec.id}: loads must be non-negative")
        if c["capacity"] <= 0 or c["timeout"] <= 0 or c["queue_limit"] <= 0:
            raise ValueError(f"{spec.id}: capacity, queue limit and timeout must be positive")
        if c["max_retries"] != int(c["max_retries"]) or not 0 <= c["max_retries"] <= 10:
            raise ValueError(f"{spec.id}: retries per request must be a whole number in 0..10")
        if c["retry_budget"] < 0 or c["outage"] < 0 or c["outage_start"] < 0:
            raise ValueError(f"{spec.id}: retry budget and outage times must be non-negative")
        if not 1 <= c["horizon"] <= 100_000:
            raise ValueError(f"{spec.id}: the run lasts between 1 and 100,000 seconds")
        peak = max(c["load"], c["new_load"]) * c["horizon"] * (1 + c["max_retries"])
        if peak > MAX_QUERIES:
            raise ValueError(f"{spec.id}: at most {MAX_QUERIES:,} queries per run "
                             "(lower the load or the run length)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        c: dict[str, Any] = self._values(params, rule)
        if c["change_at"] <= 0:
            c["change_at"] = float("inf")
        if c["retry_budget"] <= 0:  # zero means no budget
            c["retry_budget"] = float("inf")
        return c

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("user load", "database queries", "retries", "goodput", "mean delay")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        t = request_times(rng, c["load"], c["new_load"], c["change_at"], c["horizon"])
        budget = c["retry_budget"] if np.isfinite(c["retry_budget"]) else 1e308
        arr, ret, dl, good, drop, sent = serve(
            t, c["capacity"], c["timeout"], int(c["max_retries"]), budget, c["outage_start"],
            c["outage_start"] + c["outage"], c["horizon"], c["queue_limit"])
        users = np.bincount(t.astype(np.int64), minlength=arr.size)[:arr.size].astype(float)
        state.data.update(users=users, arrivals=arr, retries=ret, delay=dl, good=good,
                          dropped=drop, sent=sent, requests=t.size)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        k = state.step - 1
        if k < 0:
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        a = d["arrivals"][k]
        served = a - d["dropped"][k]
        return [d["users"][k], a, d["retries"][k], d["good"][k],
                d["delay"][k] / served if served else 0.0]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        state.time = float(state.step + 1)
        return "absorbed" if state.step + 1 >= state.data["arrivals"].size else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        k = state.step
        users, arr, good = d["users"][:k], d["arrivals"][:k], d["good"][:k]
        tail = slice(max(0, k - max(1, k // 10)), k)  # the last tenth of what has run
        late_users = float(users[tail].mean()) if k else float("nan")
        late_good = float(good[tail].mean()) if k else float("nan")
        cap = c["capacity"]
        return {
            "requests": int(users.sum()),
            "answered": int(good.sum()),
            "database_queries": int(arr.sum()),
            "retries": int(d["retries"][:k].sum()),
            "final_query_rate": float(arr[tail].mean()) if k else float("nan"),
            "final_goodput": late_good,
            "final_success_ratio": late_good / late_users if late_users else float("nan"),
            "final_mean_delay": (float(d["delay"][:k][tail].sum() / served)
                                 if k and (served := (arr[tail] - d["dropped"][:k][tail]).sum())
                                 else 0.0),
            "dropped": int(d["dropped"][:k].sum()),
            "metastable": bool(k and late_users and late_good < 0.5 * late_users),
            "hidden_capacity": cap / (1.0 + c["max_retries"]),
            "advertised_capacity": cap,
            "work_amplification": float(arr.sum() / max(users.sum(), 1.0)),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
