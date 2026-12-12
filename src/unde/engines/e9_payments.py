"""Engine E9, banks that queue payment instructions until funds arrive.

Executes :class:`~unde.spec.PaymentQueueRule` on an undirected network whose
nodes are banks and whose links are payment relationships.

Bank i, with k_i neighbours, starts with deposits D_i = d0 k_i, a balance
B_i = l sqrt(k_i) (a fractional part is one more unit with that probability)
and an empty queue.  Time is continuous and the process is simulated exactly,
event by event:

* every unit of deposit turns into a payment instruction at the rate 1 / d0,
  so bank i receives instructions at the rate D_i / d0;
* an instruction takes one unit from D_i.  If B_i >= 1 the bank pays at once:
  a neighbour j is drawn uniformly, B_i falls by one, B_j and D_j rise by
  one.  Otherwise the instruction joins the queue Q_i;
* a bank that receives a payment while its queue is not empty pays one queued
  instruction at once, to a neighbour drawn uniformly at that moment.  The
  receiver does the same, and so on.  The number of queued instructions
  released in this way by one instruction that was paid on arrival is the
  length of the settlement cascade (0 if the first receiver had no queue).

One step of the engine is one unit of time.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PaymentQueueRule
from .base import Compiled
from .rng import exponential, randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState

#: cascade lengths are counted one by one up to this length; longer ones share the last count
MAX_LENGTH = 4096
# whole-number counters
_ARRIVED, _PAID_AT_ONCE, _QUEUED, _RELEASED, _SETTLED, _CASCADES, _LONGEST, _WAITING, _FUNDED_ENDS = range(9)
# running integrals over time
_INT_WAITING, _INT_FUNDED = 0, 1


@njit(cache=True, nogil=True)
def _add(tree, i, delta):  # type: ignore[no-untyped-def]
    """Add ``delta`` to entry ``i`` of a binary indexed tree (entries from 0)."""
    i += 1
    while i < tree.shape[0]:
        tree[i] += delta
        i += i & (-i)


@njit(cache=True, nogil=True)
def _locate(tree, target, top):  # type: ignore[no-untyped-def]
    """The entry in which the cumulative sum first exceeds ``target`` (0 <= target < total)."""
    pos = 0
    step = top
    while step > 0:
        nxt = pos + step
        if nxt < tree.shape[0] and tree[nxt] <= target:
            pos = nxt
            target -= tree[nxt]
        step >>= 1
    return pos


@njit(cache=True, nogil=True)
def _pay(i, indptr, indices, deposits, balance, tree, counters, rng):  # type: ignore[no-untyped-def]
    """Bank ``i`` pays one unit to a uniformly drawn neighbour, which is returned."""
    j = indices[indptr[i] + randint(rng, indptr[i + 1] - indptr[i])]
    balance[i] -= 1
    if balance[i] == 0:
        counters[_FUNDED_ENDS] -= indptr[i + 1] - indptr[i]
    balance[j] += 1
    if balance[j] == 1:
        counters[_FUNDED_ENDS] += indptr[j + 1] - indptr[j]
    deposits[j] += 1
    _add(tree, j, 1)
    counters[_SETTLED] += 1
    return j


@njit(cache=True, nogil=True)
def run_payments(until, indptr, indices, per_link, deposits, balance, queue, tree, top, lengths,  # type: ignore[no-untyped-def]
                 counters, integrals, clock, rng):
    """Advance the process from ``clock[0]`` to the time ``until`` (see the module docstring).

    ``tree`` is a binary indexed tree over ``deposits``; ``lengths[h]`` counts
    the settlement cascades of length ``h``; ``counters`` and ``integrals``
    are described by the constants of this module.
    """
    ends = float(indices.shape[0])
    while True:
        total = clock[1]
        wait = exponential(rng, total / per_link) if total > 0.0 else math.inf
        if clock[0] + wait >= until:
            integrals[_INT_WAITING] += (until - clock[0]) * counters[_WAITING]
            integrals[_INT_FUNDED] += (until - clock[0]) * counters[_FUNDED_ENDS] / ends
            clock[0] = until
            return
        integrals[_INT_WAITING] += wait * counters[_WAITING]
        integrals[_INT_FUNDED] += wait * counters[_FUNDED_ENDS] / ends
        clock[0] += wait
        i = _locate(tree, int(uniform(rng) * total), top)
        deposits[i] -= 1
        _add(tree, i, -1)
        clock[1] -= 1.0
        counters[_ARRIVED] += 1
        if balance[i] >= 1:
            counters[_PAID_AT_ONCE] += 1
            j = _pay(i, indptr, indices, deposits, balance, tree, counters, rng)
            clock[1] += 1.0
            length = 0
            while queue[j] > 0:
                queue[j] -= 1
                counters[_WAITING] -= 1
                j = _pay(j, indptr, indices, deposits, balance, tree, counters, rng)
                clock[1] += 1.0
                length += 1
            counters[_RELEASED] += length
            if length > 0:
                counters[_CASCADES] += 1
            if length > counters[_LONGEST]:
                counters[_LONGEST] = length
            lengths[min(length, MAX_LENGTH)] += 1
        else:
            queue[i] += 1
            counters[_QUEUED] += 1
            counters[_WAITING] += 1


class PaymentQueueEngine(SteppedEngine):
    """Engine E9 for :class:`~unde.spec.PaymentQueueRule` (see the module docstring)."""

    code = "E9"
    default_max_steps = 10_000_000
    time_label = "Time"
    substrate_kinds = ("static",)
    needs_max_time = True
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PaymentQueueRule)
        per_link = float(params[rule.deposits_per_link])
        if per_link != int(per_link) or per_link < 1:
            raise ValueError(f"{spec.id}: {rule.deposits_per_link} must be a whole number of "
                             "payment units, 1 or more")
        if float(params[rule.liquidity]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.liquidity} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PaymentQueueRule)
        indptr = np.asarray(graph.indptr, np.int64)
        indices = np.asarray(graph.indices, np.int64)
        degree = np.diff(indptr)
        if graph.n_nodes < 2 or int(degree.min()) < 1:
            raise ValueError(f"{spec.id}: every bank needs at least one neighbour (the network has "
                             "a node without links)")
        if bool(np.any(indices == np.repeat(np.arange(graph.n_nodes), degree))):
            raise ValueError(f"{spec.id}: a bank cannot pay itself (the network has a self-loop)")
        return {"indptr": indptr, "indices": indices, "degree": degree,
                "per_link": float(params[rule.deposits_per_link]),
                "liquidity": float(params[rule.liquidity])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("queued instructions", "share of banks with funds", "instructions in the last time unit",
                "payments in the last time unit")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = seed_state(np.uint64(state.seed))
        degree = c["degree"]
        n = degree.size
        deposits = (int(c["per_link"]) * degree).astype(np.int64)
        balance = np.empty(n, np.int64)
        for i in range(n):  # l sqrt(k); a fractional part is one more unit with that probability
            want = c["liquidity"] * math.sqrt(float(degree[i]))
            whole = math.floor(want)
            balance[i] = int(whole) + (1 if uniform(rng) < want - whole else 0)
        tree = np.zeros(n + 1, np.int64)
        for i in range(n):
            tree[i + 1] += deposits[i]
            parent = (i + 1) + ((i + 1) & -(i + 1))
            if parent <= n:
                tree[parent] += tree[i + 1]
        top = 1
        while top * 2 <= n:
            top *= 2
        counters = np.zeros(9, np.int64)
        counters[_FUNDED_ENDS] = int(degree[balance >= 1].sum())
        state.data.update(rng=rng, deposits=deposits, balance=balance, queue=np.zeros(n, np.int64),
                          tree=tree, top=top, lengths=np.zeros(MAX_LENGTH + 1, np.int64),
                          counters=counters, integrals=np.zeros(2, np.float64),
                          clock=np.array([0.0, float(deposits.sum())]),
                          marks=[(counters.copy(), np.zeros(2, np.float64))],
                          total=int(deposits.sum()), initial_balance=balance.copy())

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        marks = d["marks"]
        last = marks[-1][0]
        before = marks[-2][0] if len(marks) > 1 else last
        return [float(last[_WAITING]), float(np.count_nonzero(d["balance"] >= 1) / d["balance"].size),
                float(last[_ARRIVED] - before[_ARRIVED]), float(last[_SETTLED] - before[_SETTLED])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        until = float(state.step + 1)
        run_payments(until, c["indptr"], c["indices"], c["per_link"], d["deposits"], d["balance"],
                     d["queue"], d["tree"], d["top"], d["lengths"], d["counters"], d["integrals"],
                     d["clock"], d["rng"])
        d["marks"].append((d["counters"].copy(), d["integrals"].copy()))
        state.time = until
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        marks = d["marks"]
        steps = len(marks) - 1
        half = steps // 2
        span = float(steps - half)
        k = marks[steps][0] - marks[half][0]
        w = marks[steps][1] - marks[half][1]
        nan = float("nan")
        rows = np.asarray(state.rows, np.float64)[1 + half:]
        varied = rows.shape[0] > 1 and rows[:, 2].std() > 0.0 and rows[:, 3].std() > 0.0
        ends = float(c["indices"].size)
        return {
            "n_banks": int(c["degree"].size), "total_deposits": int(d["total"]),
            "total_balance": int(d["balance"].sum()),
            "queued_instructions": int(d["counters"][_WAITING]),
            "banks_with_funds": int(np.count_nonzero(d["balance"] >= 1)),
            "longest_cascade": int(d["counters"][_LONGEST]),
            # the following are taken over the second half of the run
            "late_mean_queued_instructions": float(w[_INT_WAITING] / span) if span else nan,
            "late_share_of_deposits_queued": float(w[_INT_WAITING] / span / d["total"]) if span else nan,
            "late_mean_cascade_length": float(k[_RELEASED] / k[_PAID_AT_ONCE]) if k[_PAID_AT_ONCE] else nan,
            "late_share_paid_on_arrival": float(k[_PAID_AT_ONCE] / k[_ARRIVED]) if k[_ARRIVED] else nan,
            "late_share_of_link_ends_at_banks_with_funds": float(w[_INT_FUNDED] / span) if span else nan,
            "late_instruction_rate_relative": float(k[_ARRIVED] / span / ends) if span else nan,
            "late_correlation_instructions_payments":
                float(np.corrcoef(rows[:, 2], rows[:, 3])[0, 1]) if varied else nan,
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"queue": d["queue"].copy(), "balance": d["balance"].copy(),
                "deposits": d["deposits"].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        lengths = state.data["lengths"]
        seen = np.flatnonzero(lengths)
        return {"cascade_length": seen.astype(np.int64), "cascade_count": lengths[seen].copy()}
