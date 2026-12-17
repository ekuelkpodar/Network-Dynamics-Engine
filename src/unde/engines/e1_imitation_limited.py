"""Engine E1, limited imitation contagion (Dodds, Harris, Danforth 2013).

Executes :class:`~unde.spec.LimitedImitationRule` on an undirected, unweighted
:class:`~unde.substrates.static.StaticGraph`.  All nodes update at once at
every step from the share phi of their neighbours in state S1:

* ``deterministic`` (the source's D-F class): node i is in S1 after the
  update exactly when on_i <= phi_i < off_i, with on_i uniform on [0, 1/2]
  and off_i uniform on [1/2, 1], drawn once per run;
* ``probabilistic`` (the source's P-F class): node i is in S1 after the
  update with probability T2(phi_i), the tent map.

A node without neighbours keeps its state.  A run ends (``absorbed``) when an
update changes nothing (in the deterministic class the state then never
changes again; in the probabilistic class only the all-S0 state is final).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LimitedImitationRule, ModelSpec
from .base import BatchOutput, Compiled, check_nodes
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def draw_thresholds(n, rng):  # type: ignore[no-untyped-def]
    on = np.empty(n)
    off = np.empty(n)
    for i in range(n):
        on[i] = 0.5 * uniform(rng)
    for i in range(n):
        off[i] = 0.5 + 0.5 * uniform(rng)
    return on, off


@njit(cache=True)
def update(state, new, deterministic, on, off, indptr, indices, rng):  # type: ignore[no-untyped-def]
    """One synchronous update of ``state`` into ``new``; returns the number of
    nodes that changed."""
    n = state.shape[0]
    changed = 0
    for i in range(n):
        lo = indptr[i]
        hi = indptr[i + 1]
        k = hi - lo
        if k == 0:
            new[i] = state[i]
            continue
        a = 0
        for j in range(lo, hi):
            a += state[indices[j]]
        phi = a / k
        if deterministic:
            new[i] = 1 if (on[i] <= phi and phi < off[i]) else 0
        else:
            prob = 2.0 * phi if phi <= 0.5 else 2.0 * (1.0 - phi)
            new[i] = 1 if uniform(rng) < prob else 0
        if new[i] != state[i]:
            changed += 1
    return changed


def _seeds(init: InitSpec, n: int) -> tuple[NDArray[np.int64], int]:
    if init.mode == "nodes":
        return check_nodes(init.nodes, n), 0
    if init.mode == "random":
        if init.count > n:
            raise ValueError("more initial nodes than nodes")
        return np.empty(0, np.int64), int(init.count)
    raise ValueError(f"init mode {init.mode!r} is not available for this model")


@njit(cache=True)
def _place(state, nodes, n_random, rng):  # type: ignore[no-untyped-def]
    n = state.shape[0]
    for v in nodes:
        state[v] = 1
    placed = 0
    while placed < n_random:
        v = randint(rng, n)
        if state[v] == 0:
            state[v] = 1
            placed += 1


@njit(cache=True, parallel=True)
def _batch(seeds, n, nodes, n_random, limit, deterministic, indptr, indices):  # type: ignore[no-untyped-def]
    n_real = seeds.shape[0]
    final = np.zeros(n_real, np.float64)
    mean_late = np.zeros(n_real, np.float64)
    steps = np.zeros(n_real, np.int64)
    ended = np.zeros(n_real, np.bool_)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        state = np.zeros(n, np.int8)
        _place(state, nodes, n_random, rng)
        if deterministic:
            on, off = draw_thresholds(n, rng)
        else:
            on = np.zeros(1)
            off = np.zeros(1)
        new = np.zeros(n, np.int8)
        total = 0.0
        counted = 0
        done = 0
        for t in range(limit):
            changed = update(state, new, deterministic, on, off, indptr, indices, rng)
            state, new = new, state
            done += 1
            if 2 * (t + 1) > limit:
                total += state.sum() / n
                counted += 1
            if changed == 0:
                ended[r] = True
                break
        final[r] = state.sum() / n
        steps[r] = done
        mean_late[r] = total / counted if counted else final[r]
    return final, mean_late, steps, ended


class LimitedImitationEngine(SteppedEngine):
    """Engine E1 for limited imitation contagion (see the module docstring)."""

    code = "E1"
    default_max_steps = 1_000
    time_label = "Step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LimitedImitationRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        return {"deterministic": rule.response == "deterministic",
                "indptr": np.asarray(graph.indptr, np.int64),
                "indices": np.asarray(graph.indices, np.int64)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, LimitedImitationRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "active fraction", "nodes that changed")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        rng = seed_state(np.uint64(state.seed))
        nodes, n_random = _seeds(init, n)
        codes = np.zeros(n, np.int8)
        _place(codes, nodes, n_random, rng)
        if c["deterministic"]:
            on, off = draw_thresholds(n, rng)
        else:
            on, off = np.full(n, np.nan), np.full(n, np.nan)
        state.codes = codes
        state.data.update(rng=rng, on=on, off=off, changed=0, new=np.zeros(n, np.int8),
                          initial=codes.copy())

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        n = state.codes.size
        a = int(state.codes.sum())
        return [float(n - a), float(a), a / n, float(state.data["changed"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        on = d["on"] if c["deterministic"] else np.zeros(1)
        off = d["off"] if c["deterministic"] else np.zeros(1)
        changed = int(update(state.codes, d["new"], c["deterministic"], on, off, c["indptr"],
                             c["indices"], d["rng"]))
        state.codes, d["new"] = d["new"], state.codes
        d["changed"] = changed
        state.time = float(state.step + 1)
        return "absorbed" if changed == 0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        assert state.codes is not None
        n = state.codes.size
        return {"n_nodes": int(n), "steps": int(state.step),
                "final_active_fraction": float(state.codes.sum() / n)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": d["initial"].copy(),
                "on_threshold": d["on"].copy(), "off_threshold": d["off"].copy()}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1

    def run_batch(self, compiled: Compiled, init: InitSpec, seeds: NDArray[np.uint64], stop: StopSpec,
                  *, n_grid: int = 0, keep_series: bool = False,
                  keep_node_times: bool = False) -> BatchOutput:
        if keep_series or keep_node_times:
            raise ValueError(f"engine {self.code} ensembles return scalars only; "
                             "run single realisations for series and node data")
        c = compiled.data
        n = int(compiled.graph.n_nodes)
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if stop.max_time is not None:
            limit = min(limit, int(np.ceil(stop.max_time)))
        nodes, n_random = _seeds(init, n)
        final, mean_late, steps, ended = _batch(np.asarray(seeds, np.uint64), n, nodes, n_random, limit,
                                                c["deterministic"], c["indptr"], c["indices"])
        cut = 1 if stop.max_time is not None and limit < (
            self.default_max_steps if stop.max_steps is None else int(stop.max_steps)) else 2
        reason = np.where(ended, 0, cut).astype(np.int64)
        return BatchOutput(
            scalars={"n_nodes": np.full(steps.size, n, np.int64), "steps": steps,
                     "final_active_fraction": final, "late_mean_active_fraction": mean_late},
            stop_reason=reason)
