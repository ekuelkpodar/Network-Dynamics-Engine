"""Engine E9, an open queueing network with blocking between bed-limited
stations (N. Koizumi, E. Kuno and T. E. Smith, 'Modeling patient flows using
a queuing network with blocking', Health Care Manag. Sci. 8 (2005) 49-60).

Executes :class:`~unde.spec.BlockingNetworkRule`.  Three stations in a feed-
forward line, extended acute hospitals E, residential facilities R and
supported housing S (Section 3, Fig. 1), have c_E, c_R and c_S beds and no
other waiting space.  Patients arrive from outside as Poisson streams (A to
E, A to R, X to R, X to S), each waits in one first-come-first-served queue
per station (Section 3: "a single FCFS queue for all patients arriving at
any given station") and stays an exponential treatment time with mean
1/mu_i.  After treatment a patient at E moves to R with probability r_ER
and otherwise leaves; one at R moves to S with probability r_RS.  If the
station she is referred to is full she stays in her bed, blocking it, and
joins that station's queue (Section 3, Table 2); her bed frees only when
she is admitted downstream.  Arrivals from outside wait outside (A and X
have unlimited room).

The engine runs this continuous-time Markov chain exactly (one event at a
time: an arrival in one of the four streams or a treatment completion at
one station), the counterpart of the authors' ARENA simulation (Section 8).
With ``blocking = False`` a patient referred to a full station leaves her
bed at once and waits elsewhere, the "no blocking" comparison of Table 6.
Each step advances ``report`` days; after ``warmup`` days the engine
averages the queue of every flow over time, the waiting time of every flow
over admissions and the share of time each station is full.

The steady-state analysis of Section 4 (equations (1)-(6), the single-node
decomposition with effective service times) is in
:mod:`unde.analytic_blocking`.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import BlockingNetworkRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("lam_ae", "lam_ar", "lam_xr", "lam_xs", "r_er", "r_rs", "beds_e", "beds_r",
         "beds_s", "stay_e", "stay_r", "stay_s", "horizon", "warmup", "report")
#: flows in a queue: 0 A->E | 1 A->R, 2 X->R, 3 E->R | 4 X->S, 5 R->S
FLOWS = ("A->E", "A->R", "X->R", "E->R", "X->S", "R->S")
QCAP = 200_000
# state counters
TE, TR, TS, BE, BR = 0, 1, 2, 3, 4  # in treatment at E, R, S; blocked (treated) at E, R


@numba.njit(cache=True)
def advance(t: float, t_end: float, cnt: NDArray[np.int64], qo: NDArray[np.int8],
            qt: NDArray[np.float64], head: NDArray[np.int64], tail: NDArray[np.int64],
            rates: NDArray[np.float64], beds: NDArray[np.int64], route: NDArray[np.float64],
            blocking: bool, warm: float, acc_q: NDArray[np.float64],
            acc_full: NDArray[np.float64], acc_w: NDArray[np.float64],
            acc_n: NDArray[np.float64], seed: int) -> tuple[float, int]:
    """Run events from time ``t`` to ``t_end``.  Queues 0 (E), 1 (R), 2 (S) are rings of
    capacity QCAP in ``qo`` (flow code) and ``qt`` (time joined).  Returns the new time and
    1 if a queue overflowed (the network is unstable), else 0."""
    np.random.seed(seed)  # noqa: NPY002  (seeds numba's own generator)
    qn = np.zeros(6, np.int64)
    for k in range(3):
        for j in range(head[k], tail[k]):
            qn[qo[k, j % QCAP]] += 1
    lam_ae, lam_ar, lam_xr, lam_xs, mu_e, mu_r, mu_s = (rates[0], rates[1], rates[2], rates[3],
                                                        rates[4], rates[5], rates[6])
    while True:
        tot = (lam_ae + lam_ar + lam_xr + lam_xs + cnt[TE] * mu_e + cnt[TR] * mu_r
               + cnt[TS] * mu_s)
        dt = np.random.exponential(1.0 / tot)  # noqa: NPY002  (numba's generator)
        t_next = min(t + dt, t_end)
        # time averages over [max(t, warm), t_next]
        lo = max(t, warm)
        if t_next > lo:
            w = t_next - lo
            for f in range(6):
                acc_q[f] += w * qn[f]
            if cnt[TE] + cnt[BE] >= beds[0]:
                acc_full[0] += w
            if cnt[TR] + cnt[BR] >= beds[1]:
                acc_full[1] += w
            if cnt[TS] >= beds[2]:
                acc_full[2] += w
        if t + dt >= t_end:
            return t_end, 0
        t = t + dt
        u = np.random.random() * tot  # noqa: NPY002  (numba's generator)
        ev = -1
        for k, r in enumerate((lam_ae, lam_ar, lam_xr, lam_xs, cnt[TE] * mu_e,
                               cnt[TR] * mu_r, cnt[TS] * mu_s)):
            if u < r:
                ev = k
                break
            u -= r
        if ev == -1:
            ev = 6
        # ---- events: push to a queue or finish treatment
        dest = -1
        flow = -1
        if ev == 0:
            dest, flow = 0, 0
        elif ev == 1:
            dest, flow = 1, 1
        elif ev == 2:
            dest, flow = 1, 2
        elif ev == 3:
            dest, flow = 2, 4
        elif ev == 4:  # treatment ends at E
            cnt[TE] -= 1
            if np.random.random() < route[0]:  # noqa: NPY002
                if blocking:
                    cnt[BE] += 1
                dest, flow = 1, 3
        elif ev == 5:
            cnt[TR] -= 1
            if np.random.random() < route[1]:  # noqa: NPY002
                if blocking:
                    cnt[BR] += 1
                dest, flow = 2, 5
        else:
            cnt[TS] -= 1
        if dest >= 0:
            if tail[dest] - head[dest] >= QCAP:
                return t, 1
            qo[dest, tail[dest] % QCAP] = flow
            qt[dest, tail[dest] % QCAP] = t
            tail[dest] += 1
            qn[flow] += 1
        # ---- admissions: fill free beds from the queues, downstream first so that a
        # blocked patient's bed is freed before upstream admissions are tried
        moved = True
        while moved:
            moved = False
            for k in (2, 1, 0):
                busy = cnt[TS] if k == 2 else (cnt[TR] + cnt[BR] if k == 1 else cnt[TE] + cnt[BE])
                if head[k] < tail[k] and busy < beds[k]:
                    f = qo[k, head[k] % QCAP]
                    joined = qt[k, head[k] % QCAP]
                    head[k] += 1
                    qn[f] -= 1
                    if joined >= warm:
                        acc_w[f] += t - joined
                        acc_n[f] += 1.0
                    cnt[k] += 1  # TE, TR, TS are 0, 1, 2
                    if blocking and f == 3:
                        cnt[BE] -= 1
                    elif blocking and f == 5:
                        cnt[BR] -= 1
                    moved = True


class BlockingNetworkEngine(SteppedEngine):
    """Engine E9 for the bed-limited network with blocking (see the module docstring)."""

    code = "E9"
    default_max_steps = 10_000_000
    time_label = "Days"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: BlockingNetworkRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BlockingNetworkRule)
        c = self._values(params, rule)
        if min(c[k] for k in ("lam_ae", "lam_ar", "lam_xr", "lam_xs")) < 0:
            raise ValueError(f"{spec.id}: arrival rates must be non-negative")
        if not (0 <= c["r_er"] <= 1 and 0 <= c["r_rs"] <= 1):
            raise ValueError(f"{spec.id}: routing probabilities must lie in [0, 1]")
        for k in ("beds_e", "beds_r", "beds_s"):
            if c[k] != int(c[k]) or not 1 <= c[k] <= 100_000:
                raise ValueError(f"{spec.id}: beds must be whole numbers in 1..100,000")
        if min(c["stay_e"], c["stay_r"], c["stay_s"]) <= 0:
            raise ValueError(f"{spec.id}: mean treatment times must be positive")
        if c["report"] <= 0 or c["horizon"] <= 0 or not 0 <= c["warmup"] < c["horizon"]:
            raise ValueError(f"{spec.id}: need 0 <= warm-up < run length and a positive "
                             "report interval")
        if c["horizon"] / c["report"] > 100_000:
            raise ValueError(f"{spec.id}: at most 100,000 report steps")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        c: dict[str, Any] = self._values(params, rule)
        c["rates"] = np.array([c["lam_ae"], c["lam_ar"], c["lam_xr"], c["lam_xs"],
                               1 / c["stay_e"], 1 / c["stay_r"], 1 / c["stay_s"]])
        c["beds"] = np.array([c["beds_e"], c["beds_r"], c["beds_s"]], np.int64)
        c["route"] = np.array([c["r_er"], c["r_rs"]])
        return c

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("queue to enter E", "queue to enter R", "queue to enter S",
                "occupied beds E", "occupied beds R", "occupied beds S",
                "blocked beds E", "blocked beds R")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        rng = generator(state.seed)
        state.data.update(
            t=0.0, cnt=np.zeros(5, np.int64), qo=np.zeros((3, QCAP), np.int8),
            qt=np.zeros((3, QCAP)), head=np.zeros(3, np.int64), tail=np.zeros(3, np.int64),
            acc_q=np.zeros(6), acc_full=np.zeros(3), acc_w=np.zeros(6), acc_n=np.zeros(6),
            seeds=rng.integers(0, 2**31 - 1, size=1_000_000), overflow=False)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        q = (d["tail"] - d["head"]).astype(float)
        n = d["cnt"]
        return [*q.tolist(), float(n[TE] + n[BE]), float(n[TR] + n[BR]), float(n[TS]),
                float(n[BE]), float(n[BR])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        t_end = min(d["t"] + c["report"], c["horizon"])
        seed = int(d["seeds"][state.step % d["seeds"].size])
        d["t"], over = advance(d["t"], t_end, d["cnt"], d["qo"], d["qt"], d["head"], d["tail"],
                               c["rates"], c["beds"], c["route"], state.compiled.rule.blocking,
                               c["warmup"], d["acc_q"], d["acc_full"], d["acc_w"], d["acc_n"],
                               seed)
        state.time = float(d["t"])
        if over:
            d["overflow"] = True
            return "size-limit"
        return "absorbed" if d["t"] >= c["horizon"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        span = max(d["t"] - c["warmup"], 0.0)
        q = d["acc_q"] / span if span else np.full(6, np.nan)
        w = np.divide(d["acc_w"], d["acc_n"], out=np.full(6, np.nan), where=d["acc_n"] > 0)

        def wait(flows: list[int]) -> float:
            n = d["acc_n"][flows].sum()
            return float(d["acc_w"][flows].sum() / n) if n else float("nan")

        out: dict[str, Any] = {
            "days": float(d["t"]), "averaged_days": span, "unstable": bool(d["overflow"]),
            "flows": list(FLOWS),
            "queue_by_flow": q.tolist(), "wait_by_flow": w.tolist(),
            "queue_E": float(q[0]), "queue_R": float(q[1:4].sum()), "queue_S": float(q[4:].sum()),
            "wait_E": wait([0]), "wait_R": wait([1, 2, 3]), "wait_S": wait([4, 5]),
            "full_share": (d["acc_full"] / span).tolist() if span else [np.nan] * 3,
            "admissions_by_flow": d["acc_n"].tolist(),
        }
        return out
