"""Engine E1: discrete-state update.

Phase 1 implements :class:`~unde.spec.CompartmentalRule`: an exact
continuous-time Markov process on node states, simulated event by event.

Algorithm.  Each node carries an *epoch* that increases whenever its state
changes.  When a node enters a state we draw (i) its spontaneous exit time, if
the state has spontaneous transitions, and (ii) for every contact transition it
can induce or undergo with a neighbour, an exponential transmission time.  Each
pending event stores the epochs of the nodes it depends on and is discarded if
either has changed.  Because all waiting times are exponential, redrawing a
transmission time whenever either endpoint changes state leaves the process law
unchanged.  Events are kept in a binary heap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import CompartmentalRule, Contact, ModelSpec, Spontaneous
from ..substrates.static import StaticGraph
from .base import STOP_REASONS, BatchOutput, Compiled, check_nodes
from .rng import exponential, randint, seed_state, uniform

_SHIFT = 32
_MASK = (1 << 32) - 1


# ----------------------------------------------------------------- heap
@njit(cache=True)
def _push(ht, ha, hb, hc, size, t, a, b, c):  # type: ignore[no-untyped-def]
    i = size
    while i > 0:
        p = (i - 1) >> 1
        if ht[p] <= t:
            break
        ht[i] = ht[p]
        ha[i] = ha[p]
        hb[i] = hb[p]
        hc[i] = hc[p]
        i = p
    ht[i] = t
    ha[i] = a
    hb[i] = b
    hc[i] = c
    return size + 1


@njit(cache=True)
def _pop(ht, ha, hb, hc, size):  # type: ignore[no-untyped-def]
    size -= 1
    if size > 0:
        t = ht[size]
        a = ha[size]
        b = hb[size]
        c = hc[size]
        i = 0
        while True:
            ch = 2 * i + 1
            if ch >= size:
                break
            if ch + 1 < size and ht[ch + 1] < ht[ch]:
                ch += 1
            if ht[ch] >= t:
                break
            ht[i] = ht[ch]
            ha[i] = ha[ch]
            hb[i] = hb[ch]
            hc[i] = hc[ch]
            i = ch
        ht[i] = t
        ha[i] = a
        hb[i] = b
        hc[i] = c
    return size


@njit(cache=True)
def _grow(ht, ha, hb, hc, size, need):  # type: ignore[no-untyped-def]
    cap = ht.shape[0]
    if need <= cap:
        return ht, ha, hb, hc
    new = max(need, 2 * cap)
    ht2 = np.empty(new, np.float64)
    ha2 = np.empty(new, np.int64)
    hb2 = np.empty(new, np.int64)
    hc2 = np.empty(new, np.int32)
    ht2[:size] = ht[:size]
    ha2[:size] = ha[:size]
    hb2[:size] = hb[:size]
    hc2[:size] = hc[:size]
    return ht2, ha2, hb2, hc2


# ----------------------------------------------------------------- kernel
@njit(cache=True)
def _schedule(  # type: ignore[no-untyped-def]
    u, t, as_target,
    indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
    sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_rate, is_target,
    state, epoch, exit_time, ht, ha, hb, hc, size, rng,
):
    """Draw the events that follow from node ``u`` having just entered its state."""
    s = state[u]
    n_ci = ci_src.shape[0]
    need = size + 1 + (indptr[u + 1] - indptr[u] + in_indptr[u + 1] - in_indptr[u]) * max(n_ci, 1)
    ht, ha, hb, hc = _grow(ht, ha, hb, hc, size, need)
    # spontaneous exit
    tot = 0.0
    for k in range(sp_ptr[s], sp_ptr[s + 1]):
        tot += sp_rate[k]
    te = math.inf
    if tot > 0.0:
        te = t + exponential(rng, tot)
        x = uniform(rng) * tot
        dst = sp_dst[sp_ptr[s + 1] - 1]
        acc = 0.0
        for k in range(sp_ptr[s], sp_ptr[s + 1]):
            acc += sp_rate[k]
            if x < acc:
                dst = sp_dst[k]
                break
        size = _push(ht, ha, hb, hc, size, te, (np.int64(u) << _SHIFT) | np.int64(dst),
                     np.int64(epoch[u]) << _SHIFT, -1)
    exit_time[u] = te
    # u as the inducer: transitions of its out-neighbours
    for c in range(ci_ptr[s], ci_ptr[s + 1]):
        src = ci_src[c]
        rate = ci_rate[c]
        if rate <= 0.0:
            continue
        for j in range(indptr[u], indptr[u + 1]):
            v = indices[j]
            if state[v] == src:
                r = rate * weights[j] if weighted else rate
                if r <= 0.0:
                    continue
                tt = t + exponential(rng, r)
                if tt < te:
                    size = _push(ht, ha, hb, hc, size, tt, (np.int64(v) << _SHIFT) | np.int64(u),
                                 (np.int64(epoch[v]) << _SHIFT) | np.int64(epoch[u]), c)
    # u as the target: transitions induced on it by its in-neighbours
    if as_target and is_target[s]:
        for j in range(in_indptr[u], in_indptr[u + 1]):
            w = in_indices[j]
            sw = state[w]
            for c in range(ci_ptr[sw], ci_ptr[sw + 1]):
                if ci_src[c] != s or ci_rate[c] <= 0.0:
                    continue
                r = ci_rate[c] * in_weights[j] if weighted else ci_rate[c]
                if r <= 0.0:
                    continue
                tt = t + exponential(rng, r)
                if tt < exit_time[w]:
                    size = _push(ht, ha, hb, hc, size, tt, (np.int64(u) << _SHIFT) | np.int64(w),
                                 (np.int64(epoch[u]) << _SHIFT) | np.int64(epoch[w]), c)
    return ht, ha, hb, hc, size


@njit(cache=True)
def _init(  # type: ignore[no-untyped-def]
    n, n_states, seed_nodes, n_random, seed_codes, act_code,
    indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
    sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_rate, is_target, rng,
):
    # seed_codes: the states given to the initial nodes, in turn (none of them is state 0)
    n_codes = seed_codes.shape[0]
    state = np.zeros(n, np.int8)
    epoch = np.zeros(n, np.int32)
    exit_time = np.full(n, math.inf)
    first_time = np.full(n, math.nan)
    counts = np.zeros(n_states, np.int64)
    if n_random > 0:
        placed = 0
        while placed < n_random:
            u = randint(rng, n)
            if state[u] == 0:
                state[u] = seed_codes[placed % n_codes]
                placed += 1
    else:
        for i in range(seed_nodes.shape[0]):
            state[seed_nodes[i]] = seed_codes[i % n_codes]
    for u in range(n):
        counts[state[u]] += 1
        if state[u] == act_code:
            first_time[u] = 0.0
    cap = 1024
    ht = np.empty(cap, np.float64)
    ha = np.empty(cap, np.int64)
    hb = np.empty(cap, np.int64)
    hc = np.empty(cap, np.int32)
    size = 0
    for u in range(n):
        su = state[u]
        if sp_ptr[su + 1] == sp_ptr[su] and ci_ptr[su + 1] == ci_ptr[su]:
            continue  # a state with no spontaneous exit that induces nothing schedules no events
        ht, ha, hb, hc, size = _schedule(
            u, 0.0, False,
            indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
            sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_rate, is_target,
            state, epoch, exit_time, ht, ha, hb, hc, size, rng,
        )
    return state, epoch, exit_time, first_time, counts, ht, ha, hb, hc, size


@njit(cache=True)
def _reschedule(  # type: ignore[no-untyped-def]
    t, indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
    sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_rate, is_target, state, epoch, exit_time, rng,
):
    """Draw afresh, at time ``t``, every event that the current node states allow."""
    cap = 1024
    ht = np.empty(cap, np.float64)
    ha = np.empty(cap, np.int64)
    hb = np.empty(cap, np.int64)
    hc = np.empty(cap, np.int32)
    size = 0
    for u in range(state.shape[0]):
        su = state[u]
        if sp_ptr[su + 1] == sp_ptr[su] and ci_ptr[su + 1] == ci_ptr[su]:
            continue
        ht, ha, hb, hc, size = _schedule(
            u, t, False,
            indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
            sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_rate, is_target,
            state, epoch, exit_time, ht, ha, hb, hc, size, rng,
        )
    return ht, ha, hb, hc, size


@njit(cache=True)
def _advance(  # type: ignore[no-untyped-def]
    t_stop, max_events, act_code,
    indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
    sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_dst, ci_rate, is_target,
    state, epoch, exit_time, first_time, counts, ht, ha, hb, hc, rng,
    ic, fc, grid, series, log_t, log_node, log_from, log_to, peak,
    lvl_code, lvl_count,
):
    """Process events until absorbed (0), ``t_stop`` (1), ``max_events`` (2) or,
    when ``lvl_code >= 0``, until state ``lvl_code`` holds at least
    ``lvl_count`` nodes (3).

    ``ic`` = [heap size, events done, grid pointer, log entries];
    ``fc`` = [current time, time of last state change];
    ``peak`` = [largest count of the activation state, time it was reached].
    """
    size = ic[0]
    n_events = ic[1]
    g = ic[2]
    n_log = ic[3]
    n_grid = grid.shape[0]
    log_cap = log_t.shape[0]
    reason = 0
    while size > 0:
        if lvl_code >= 0 and counts[lvl_code] >= lvl_count:
            reason = 3
            break
        t = ht[0]
        if t > t_stop:
            reason = 1
            break
        if n_events >= max_events:
            reason = 2
            break
        a = ha[0]
        b = hb[0]
        c = hc[0]
        size = _pop(ht, ha, hb, hc, size)
        u = a >> _SHIFT
        aux = a & _MASK
        if epoch[u] != (b >> _SHIFT):
            continue
        if c >= 0:
            if epoch[aux] != (b & _MASK):
                continue
            dst = ci_dst[c]
        else:
            dst = aux
        while g < n_grid and grid[g] < t:
            for s in range(counts.shape[0]):
                series[g, s] = counts[s]
            g += 1
        old = state[u]
        if n_log < log_cap:
            log_t[n_log] = t
            log_node[n_log] = u
            log_from[n_log] = old
            log_to[n_log] = dst
            n_log += 1
        counts[old] -= 1
        counts[dst] += 1
        state[u] = dst
        epoch[u] += 1
        if dst == act_code:
            if math.isnan(first_time[u]):
                first_time[u] = t
            if counts[dst] > peak[0]:
                peak[0] = counts[dst]
                peak[1] = t
        n_events += 1
        fc[1] = t
        ht, ha, hb, hc, size = _schedule(
            u, t, True,
            indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
            sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_rate, is_target,
            state, epoch, exit_time, ht, ha, hb, hc, size, rng,
        )
    if reason == 1:
        fc[0] = t_stop
    else:
        fc[0] = fc[1]
    # fill grid points that are now in the past (all of them once absorbed)
    while g < n_grid and (reason == 0 or grid[g] <= fc[0]):
        for s in range(counts.shape[0]):
            series[g, s] = counts[s]
        g += 1
    if reason == 0 and lvl_code >= 0 and counts[lvl_code] >= lvl_count:
        reason = 3
    ic[0] = size
    ic[1] = n_events
    ic[2] = g
    ic[3] = n_log
    return ht, ha, hb, hc, reason


@njit(cache=True, parallel=True)
def _batch(  # type: ignore[no-untyped-def]
    seeds, n, n_states, seed_nodes, n_random, seed_codes, act_code, t_stop, max_events,
    indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
    sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_dst, ci_rate, is_target,
    grid, keep_series, keep_node,
):
    n_real = seeds.shape[0]
    n_grid = grid.shape[0]
    final = np.zeros((n_real, n_states), np.int64)
    ever = np.zeros(n_real, np.int64)
    duration = np.zeros(n_real, np.float64)
    events = np.zeros(n_real, np.int64)
    reason = np.zeros(n_real, np.int64)
    peak_count = np.zeros(n_real, np.int64)
    peak_time = np.zeros(n_real, np.float64)
    series = np.zeros((n_real if keep_series else 1, n_grid if keep_series else 1, n_states), np.int32)
    node = np.full((n_real if keep_node else 1, n if keep_node else 1), np.nan, np.float32)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        state, epoch, exit_time, first_time, counts, ht, ha, hb, hc, size = _init(
            n, n_states, seed_nodes, n_random, seed_codes, act_code,
            indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
            sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_rate, is_target, rng,
        )
        ic = np.zeros(4, np.int64)
        ic[0] = size
        fc = np.zeros(2, np.float64)
        peak = np.zeros(2, np.float64)
        peak[0] = counts[act_code]
        my_grid = grid if keep_series else grid[:0]
        my_series = np.zeros((my_grid.shape[0], n_states), np.int64)
        log_t = np.empty(0, np.float64)
        log_i = np.empty(0, np.int32)
        log_s = np.empty(0, np.int8)
        ht, ha, hb, hc, why = _advance(
            t_stop, max_events, act_code,
            indptr, indices, weights, in_indptr, in_indices, in_weights, weighted,
            sp_ptr, sp_dst, sp_rate, ci_ptr, ci_src, ci_dst, ci_rate, is_target,
            state, epoch, exit_time, first_time, counts, ht, ha, hb, hc, rng,
            ic, fc, my_grid, my_series, log_t, log_i, log_s, log_s, peak,
            -1, 0,
        )
        for s in range(n_states):
            final[r, s] = counts[s]
        k = 0
        for u in range(n):
            if not math.isnan(first_time[u]):
                k += 1
        ever[r] = k
        duration[r] = fc[1]
        events[r] = ic[1]
        reason[r] = why
        peak_count[r] = np.int64(peak[0])
        peak_time[r] = peak[1]
        if keep_series:
            for g in range(n_grid):
                for s in range(n_states):
                    series[r, g, s] = my_series[g, s]
        if keep_node:
            for u in range(n):
                node[r, u] = first_time[u]
    return final, ever, duration, events, reason, peak_count, peak_time, series, node


# ----------------------------------------------------------------- engine
@dataclass
class E1State:
    """Interactive state of one E1 realisation."""

    compiled: Compiled
    arrays: dict[str, Any]
    ic: NDArray[np.int64]
    fc: NDArray[np.float64]
    peak: NDArray[np.float64]
    rng: NDArray[np.uint64]
    stop_reason: str | None = None


def _coef(table: list[tuple[int, ...]], n_states: int, key: int) -> tuple[NDArray[np.int64], list[tuple[int, ...]]]:
    rows = sorted(table, key=lambda r: r[key])
    ptr = np.zeros(n_states + 1, np.int64)
    for r in rows:
        ptr[r[key] + 1] += 1
    return np.cumsum(ptr), rows


def _rate_value(params: dict[str, Any], expr: str) -> float:
    """The value of a rate: one parameter, or a product of parameters ``"a*b"``."""
    value = 1.0
    for name in expr.split("*"):
        value *= float(params[name.strip()])
    return value


class DiscreteStateEngine:
    """E1.  Executes :class:`CompartmentalRule` specs on static graphs."""

    code = "E1"
    default_max_steps = 50_000_000  # state changes

    def compile(
        self, spec: ModelSpec, graph: StaticGraph, params: dict[str, Any], variant: str | None = None
    ) -> Compiled:
        rule = spec.rule_for(variant)
        if not isinstance(rule, CompartmentalRule):
            raise TypeError(f"E1 cannot execute rule kind {rule.kind!r}")
        if len(rule.states) > 127:
            raise ValueError("at most 127 states")
        idx = {s: i for i, s in enumerate(rule.states)}
        sp_rows: list[tuple[int, ...]] = []
        ci_rows: list[tuple[int, ...]] = []
        sp_rates: dict[tuple[int, ...], float] = {}
        ci_rates: dict[tuple[int, ...], float] = {}
        for k, tr in enumerate(rule.transitions):
            rate = _rate_value(params, tr.rate)
            if rate < 0:
                raise ValueError(f"rate {tr.rate} must be non-negative")
            if isinstance(tr, Spontaneous):
                row: tuple[int, ...] = (idx[tr.src], idx[tr.dst], k)
                sp_rows.append(row)
                sp_rates[row] = rate
            else:
                assert isinstance(tr, Contact)
                row = (idx[tr.by], idx[tr.src], idx[tr.dst], k)
                ci_rows.append(row)
                ci_rates[row] = rate
        n_states = len(rule.states)
        sp_ptr, sp_sorted = _coef(sp_rows, n_states, 0)
        ci_ptr, ci_sorted = _coef(ci_rows, n_states, 0)
        weighted = graph.weights is not None
        if weighted and np.any(graph.weights < 0):  # type: ignore[operator]
            raise ValueError("edge weights multiply rates and must be non-negative")
        empty = np.empty(0, np.float64)
        data = {
            "n_states": n_states,
            "seed_codes": np.array([idx[s] for s in rule.seed_states or (rule.seed_state,)], np.int64),
            "act_code": idx[rule.activation_state],
            "graph": (
                graph.indptr, graph.indices, graph.weights if weighted else empty,
                graph.in_indptr, graph.in_indices, graph.in_weights if weighted else empty,
                weighted,
            ),
            "sp": (
                sp_ptr,
                np.array([r[1] for r in sp_sorted], np.int64),
                np.array([sp_rates[r] for r in sp_sorted], np.float64),
            ),
            "ci_ptr": ci_ptr,
            "ci_src": np.array([r[1] for r in ci_sorted], np.int64),
            "ci_dst": np.array([r[2] for r in ci_sorted], np.int64),
            "ci_rate": np.array([ci_rates[r] for r in ci_sorted], np.float64),
        }
        is_target = np.zeros(n_states, np.bool_)
        for r in ci_sorted:
            is_target[r[1]] = True
        data["is_target"] = is_target
        return Compiled(spec, graph, params, data, rule)

    def _limit(self, stop: StopSpec) -> int:
        return self.default_max_steps if stop.max_steps is None else stop.max_steps

    @staticmethod
    def _seeding(compiled: Compiled, init: InitSpec) -> tuple[NDArray[np.int64], int]:
        n = compiled.graph.n_nodes
        if init.mode == "random":
            if init.count > n:
                raise ValueError("more seed nodes than nodes")
            return np.empty(0, np.int64), init.count
        if init.mode == "nodes":
            return check_nodes(init.nodes, n), 0
        raise ValueError(f"E1 does not support init mode {init.mode!r}")

    def initialise(self, compiled: Compiled, init: InitSpec, seed: int) -> E1State:
        d = compiled.data
        nodes, n_random = self._seeding(compiled, init)
        rng = seed_state(np.uint64(seed))
        out = _init(  # type: ignore[call-arg]
            compiled.graph.n_nodes, d["n_states"], nodes, n_random, d["seed_codes"], d["act_code"],
            *d["graph"], *d["sp"], d["ci_ptr"], d["ci_src"], d["ci_rate"], d["is_target"], rng,
        )
        names = ("state", "epoch", "exit_time", "first_time", "counts", "ht", "ha", "hb", "hc")
        arrays: dict[str, Any] = dict(zip(names, out[:9], strict=True))
        cap = 4 * compiled.graph.n_nodes + 1024
        arrays.update(
            log_t=np.empty(cap, np.float64), log_node=np.empty(cap, np.int32),
            log_from=np.empty(cap, np.int8), log_to=np.empty(cap, np.int8),
            initial_state=arrays["state"].copy(), initial_counts=arrays["counts"].copy(),
        )
        ic = np.zeros(4, np.int64)
        ic[0] = out[9]
        peak = np.array([float(arrays["counts"][d["act_code"]]), 0.0])
        return E1State(compiled, arrays, ic, np.zeros(2), peak, rng)

    def advance(self, state: E1State, stop: StopSpec, level: tuple[str, int] | None = None) -> str:
        """Advance until a stop condition.  With ``level=(state name, count)``
        also stop, returning ``"level"``, as soon as that many nodes are in
        that state (checked after every event, so the level is never
        overshot by more than the event that reached it)."""
        d = state.compiled.data
        lvl_code, lvl_count = -1, 0
        if level is not None:
            lvl_code, lvl_count = state.compiled.rule.states.index(level[0]), int(level[1])
        a = state.arrays
        t_stop = math.inf if stop.max_time is None else float(stop.max_time)
        no_grid = np.empty(0, np.float64)
        no_series = np.empty((0, d["n_states"]), np.int64)
        while True:
            free = a["log_t"].shape[0] - int(state.ic[3])
            if free == 0:
                for key in ("log_t", "log_node", "log_from", "log_to"):
                    a[key] = np.concatenate([a[key], np.empty_like(a[key])])
                free = a["log_t"].shape[0] - int(state.ic[3])
            limit = min(self._limit(stop), int(state.ic[1]) + free)
            a["ht"], a["ha"], a["hb"], a["hc"], why = _advance(  # type: ignore[call-arg]
                t_stop, limit, d["act_code"], *d["graph"], *d["sp"],
                d["ci_ptr"], d["ci_src"], d["ci_dst"], d["ci_rate"], d["is_target"],
                a["state"], a["epoch"], a["exit_time"], a["first_time"], a["counts"],
                a["ht"], a["ha"], a["hb"], a["hc"], state.rng,
                state.ic, state.fc, no_grid, no_series,
                a["log_t"], a["log_node"], a["log_from"], a["log_to"], state.peak,
                lvl_code, lvl_count,
            )
            if why != 2 or int(state.ic[1]) >= self._limit(stop):
                break
        state.stop_reason = "level" if why == 3 else STOP_REASONS[why]
        return state.stop_reason

    def clone(self, state: E1State, seed: int) -> E1State:
        """An independent continuation of ``state``: same node states and
        clock, a new random stream.

        All waiting times are exponential, so the future of the process
        depends only on the current node states.  The clone therefore discards
        every pending event and draws them afresh; its future has the same law
        as the original's and is independent of it given the present.  The
        clone's event log starts empty; counts, first-activation times and the
        peak are carried over.
        """
        d = state.compiled.data
        a = state.arrays
        rng = seed_state(np.uint64(seed))
        node_state = a["state"].copy()
        epoch = np.zeros_like(a["epoch"])
        exit_time = np.full(node_state.shape[0], math.inf)
        ht, ha, hb, hc, size = _reschedule(  # type: ignore[call-arg]
            float(state.fc[0]), *d["graph"], *d["sp"], d["ci_ptr"], d["ci_src"], d["ci_rate"],
            d["is_target"], node_state, epoch, exit_time, rng,
        )
        arrays: dict[str, Any] = dict(
            state=node_state, epoch=epoch, exit_time=exit_time, first_time=a["first_time"].copy(),
            counts=a["counts"].copy(), ht=ht, ha=ha, hb=hb, hc=hc,
            log_t=np.empty(1024, np.float64), log_node=np.empty(1024, np.int32),
            log_from=np.empty(1024, np.int8), log_to=np.empty(1024, np.int8),
            initial_state=a["initial_state"], initial_counts=a["initial_counts"],
        )
        ic = np.array([size, state.ic[1], 0, 0], np.int64)
        return E1State(state.compiled, arrays, ic, state.fc.copy(), state.peak.copy(), rng)

    def finished(self, state: E1State) -> bool:
        return int(state.ic[0]) == 0

    def observe(self, state: E1State) -> dict[str, Any]:
        a = state.arrays
        k = int(state.ic[3])
        return {
            "time": float(state.fc[0]),
            "states": a["state"].copy(),
            "counts": a["counts"].copy(),
            "first_time": a["first_time"].copy(),
            "n_events": int(state.ic[1]),
            "events": {
                "t": a["log_t"][:k].copy(), "node": a["log_node"][:k].copy(),
                "from": a["log_from"][:k].copy(), "to": a["log_to"][:k].copy(),
            },
            "initial_state": a["initial_state"],
            "initial_counts": a["initial_counts"],
            "peak": (int(state.peak[0]), float(state.peak[1])),
        }

    def run_batch(
        self,
        compiled: Compiled,
        init: InitSpec,
        seeds: NDArray[np.uint64],
        stop: StopSpec,
        *,
        n_grid: int = 0,
        keep_series: bool = False,
        keep_node_times: bool = False,
    ) -> BatchOutput:
        d = compiled.data
        rule = compiled.rule
        assert isinstance(rule, CompartmentalRule)
        nodes, n_random = self._seeding(compiled, init)
        if keep_series and stop.max_time is None:
            raise ValueError("keeping ensemble time series needs stop.max_time to define the grid")
        t_stop = math.inf if stop.max_time is None else float(stop.max_time)
        grid = np.linspace(0.0, t_stop, n_grid) if keep_series else np.empty(0, np.float64)
        final, ever, duration, events, reason, pk, pt, series, node = _batch(  # type: ignore[call-arg]
            np.asarray(seeds, np.uint64), compiled.graph.n_nodes, d["n_states"], nodes, n_random,
            d["seed_codes"], d["act_code"], t_stop, self._limit(stop), *d["graph"], *d["sp"],
            d["ci_ptr"], d["ci_src"], d["ci_dst"], d["ci_rate"], d["is_target"], grid, keep_series, keep_node_times,
        )
        scalars: dict[str, NDArray[Any]] = {
            "cascade_size": ever, "duration": duration, "n_events": events,
            f"peak_{rule.activation_state}": pk, f"peak_time_{rule.activation_state}": pt,
        }
        for i, s in enumerate(rule.states):
            scalars[f"final_{s}"] = final[:, i]
        return BatchOutput(
            scalars=scalars, stop_reason=reason,
            t=grid if keep_series else None,
            series={s: series[:, :, i] for i, s in enumerate(rule.states)} if keep_series else None,
            node={"first_activation_time": node} if keep_node_times else None,
        )
