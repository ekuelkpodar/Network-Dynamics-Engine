"""Engine E1, self-organized dragon kings (Lin, Burghardt, Rohden, Noël,
D'Souza 2018).

Executes :class:`~unde.spec.DragonKingRule` on a static undirected network.
Every node is weak or strong; all start weak.  One time step:

1. Degradation: pick a node uniformly at random.  A strong node becomes
   weak and the time step ends.  A weak node fails.
2. Cascade: a weak node fails as soon as one neighbour has failed.  In the
   complex-contagion (CC) model a strong node fails as soon as two
   neighbours have failed; in the inoculation (IN) model strong nodes never
   fail.
3. Repair: every failed node is un-failed.
4. Reinforcement: each weak node that failed becomes strong with
   probability epsilon.

One engine step ("sweep") is N time steps.  Each failure is recorded with
its size, the size of the first weak-node cluster that failed (C_w,1) and
whether a strong node bridging that cluster failed (a one-step cascade).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import DragonKingRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState

#: A failure of more than this share of the nodes counts as a dragon king (the source's 99.9%).
DK_SHARE = 0.999


@njit(cache=True)
def dragon_steps(ptr, idx, strong, steps, eps, cc, rng, failed, count, queue, touched,  # type: ignore[no-untyped-def]
                 sizes, firsts, onestep, when, t0):
    """Run ``steps`` time steps; returns the number of failures recorded."""
    n = strong.shape[0]
    nev = 0
    for t in range(steps):
        u = randint(rng, n)
        if strong[u]:
            strong[u] = 0
            continue
        # the first weak-node cluster
        failed[u] = 1
        queue[0] = u
        head = 0
        tail = 1
        nt = 0
        while head < tail:
            v = queue[head]
            head += 1
            for k in range(ptr[v], ptr[v + 1]):
                w = idx[k]
                if failed[w]:
                    continue
                if strong[w]:
                    if cc:
                        if count[w] == 0:
                            touched[nt] = w
                            nt += 1
                        count[w] += 1
                else:
                    failed[w] = 1
                    queue[tail] = w
                    tail += 1
        cw1 = tail
        one = 0
        if cc:
            for j in range(nt):
                w = touched[j]
                if count[w] >= 2:
                    failed[w] = 1
                    queue[tail] = w
                    tail += 1
                    one = 1
            while head < tail:
                v = queue[head]
                head += 1
                for k in range(ptr[v], ptr[v + 1]):
                    w = idx[k]
                    if failed[w]:
                        continue
                    if strong[w]:
                        if count[w] == 0:
                            touched[nt] = w
                            nt += 1
                        count[w] += 1
                        if count[w] >= 2:
                            failed[w] = 1
                            queue[tail] = w
                            tail += 1
                    else:
                        failed[w] = 1
                        queue[tail] = w
                        tail += 1
            for j in range(nt):
                count[touched[j]] = 0
        # repair and reinforcement
        for j in range(tail):
            v = queue[j]
            failed[v] = 0
            if not strong[v] and uniform(rng) < eps:
                strong[v] = 1  # each failed node is in the queue once
        sizes[nev] = tail
        firsts[nev] = cw1
        onestep[nev] = one
        when[nev] = t0 + t
        nev += 1
    return nev


@njit(cache=True)
def bridge_statistics(ptr, idx, strong):  # type: ignore[no-untyped-def]
    """Weak share <p>, the mean number of weak neighbours of a strong node
    <k>, the share q of strong nodes with three weak neighbours (Eq. S2) and
    the share q2 of strong nodes with two."""
    n = strong.shape[0]
    n_strong = 0
    weak_links = 0
    three = 0
    two = 0
    for v in range(n):
        if strong[v]:
            n_strong += 1
            c = 0
            for k in range(ptr[v], ptr[v + 1]):
                if not strong[idx[k]]:
                    c += 1
            weak_links += c
            if c == 3:
                three += 1
            elif c == 2:
                two += 1
    if n_strong == 0:
        return 1.0, 0.0, 0.0, 0.0
    return (n - n_strong) / n, weak_links / n_strong, three / n_strong, two / n_strong


class DragonKingEngine(SteppedEngine):
    """Engine E1 for self-organized dragon kings (see the module docstring)."""

    code = "E1"
    default_max_steps = 20
    substrate_kinds = ("static",)
    time_label = "Sweep"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DragonKingRule)
        if not 0.0 <= float(params[rule.reinforce_param]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.reinforce_param} must be between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DragonKingRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: {spec.name} needs at least one node")
        return {"ptr": np.asarray(graph.indptr, np.int64), "idx": np.asarray(graph.indices, np.int64),
                "eps": float(params[rule.reinforce_param]), "cc": rule.contagion == "complex"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("weak share", "failures", "largest failure")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        state.data.update(rng=seed_state(np.uint64(state.seed)), strong=np.zeros(n, np.int8),
                          failed=np.zeros(n, np.int8), count=np.zeros(n, np.int32),
                          queue=np.zeros(n, np.int64), touched=np.zeros(n, np.int64),
                          buf=[np.zeros(n, np.int64) for _ in range(4)], ev=[[], [], [], []],
                          weak=[], nfail=0, big=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(1.0 - d["strong"].mean()), float(d["nfail"]), float(d["big"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        sizes, firsts, one, when = d["buf"]
        k = int(dragon_steps(c["ptr"], c["idx"], d["strong"], n, c["eps"], c["cc"], d["rng"], d["failed"],
                             d["count"], d["queue"], d["touched"], sizes, firsts, one, when,
                             state.step * n))
        for store, arr in zip(d["ev"], d["buf"], strict=True):
            store.append(arr[:k].copy())
        d["nfail"] = k
        d["big"] = int(sizes[:k].max()) if k else 0
        d["weak"].append(float(1.0 - d["strong"].mean()))
        state.time = float(state.step + 1)
        return None

    def _events(self, state: SteppedState) -> tuple[NDArray[np.int64], ...]:
        return tuple(np.concatenate(e) if e else np.zeros(0, np.int64) for e in state.data["ev"])

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        n = state.compiled.graph.n_nodes
        sizes, _, _, when = self._events(state)
        sweeps = len(state.data["weak"])
        start = (sweeps // 4) * n  # the source waits 5N of 20N time steps before measuring
        keep = when >= start
        measured = sweeps * n - start
        dk = int(np.count_nonzero(sizes[keep] > DK_SHARE * n))
        weak = np.asarray(state.data["weak"][sweeps // 4:])
        p, k, q, q2 = bridge_statistics(state.compiled.data["ptr"], state.compiled.data["idx"], state.data["strong"])
        return {"sweeps": sweeps, "failures": int(keep.sum()), "dragon_kings": dk,
                "dragon_king_rate": dk / measured if measured else 0.0,
                "weak_share": float(weak.mean()) if weak.size else float(p),
                "strong_weak_neighbours": float(k), "strong_three_weak": float(q),
                "strong_two_weak": float(q2)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        sizes, firsts, one, when = self._events(state)
        return {"failure_size": sizes, "first_cluster": firsts, "one_step": one, "time_step": when}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"strong": (state.data["strong"] > 0).astype(np.int64)}
