"""Engine E10, a network built link by link under a choice rule.

Executes :class:`~unde.spec.EdgeChoiceRule`.  There is no input network: the
process starts from isolated nodes and adds one link at a time.  For every
link, a fixed number of candidate links is drawn uniformly at random and one
of them is kept according to the sizes of the clusters its ends lie in
(Achlioptas processes).  Clusters are tracked with a union-find structure, so
a link costs almost constant time.

One step of the engine adds a block of links; the time axis is the number of
links added divided by the number of nodes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import EdgeChoiceRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState

#: the selection rules, in the order of their codes in the kernel
SELECTIONS = ("random", "product", "sum", "max-product", "max-sum", "bohman-frieze")


@njit(cache=True, nogil=True)
def _find(parent, a):  # type: ignore[no-untyped-def]
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


@njit(cache=True, nogil=True)
def choose(selection, sizes_a, sizes_b):  # type: ignore[no-untyped-def]
    """Index of the candidate link that ``selection`` keeps.  ``sizes_a[k]``
    and ``sizes_b[k]`` are the sizes of the clusters at the two ends of
    candidate ``k``; among equal candidates the first is kept."""
    if selection == 0:
        return 0
    if selection == 5:
        return 0 if sizes_a[0] == 1 and sizes_b[0] == 1 else 1
    best = 0
    for k in range(1, sizes_a.shape[0]):
        if selection == 1:
            better = sizes_a[k] * sizes_b[k] < sizes_a[best] * sizes_b[best]
        elif selection == 2:
            better = sizes_a[k] + sizes_b[k] < sizes_a[best] + sizes_b[best]
        elif selection == 3:
            better = sizes_a[k] * sizes_b[k] > sizes_a[best] * sizes_b[best]
        else:
            better = sizes_a[k] + sizes_b[k] > sizes_a[best] + sizes_b[best]
        if better:
            best = k
    return best


@njit(cache=True, nogil=True)
def add_links(parent, size, track, rng, count, selection, candidates, lower, upper):  # type: ignore[no-untyped-def]
    """Add ``count`` links, or fewer if all nodes become one cluster first.

    ``parent`` and ``size`` are the union-find arrays (``size`` is valid at
    roots).  ``track`` holds, in this order: links added, size of the largest
    cluster, number of clusters, the last link count with the largest cluster
    below ``lower``, the first link count with it above ``upper`` (-1 until
    then).
    """
    n = parent.shape[0]
    ra = np.empty(candidates, np.int64)
    rb = np.empty(candidates, np.int64)
    sa = np.empty(candidates, np.int64)
    sb = np.empty(candidates, np.int64)
    for _ in range(count):
        if track[2] == 1:
            break
        for k in range(candidates):
            a = randint(rng, n)
            b = randint(rng, n - 1)
            if b >= a:
                b += 1
            ra[k] = _find(parent, a)
            rb[k] = _find(parent, b)
            sa[k] = size[ra[k]]
            sb[k] = size[rb[k]]
        k = choose(selection, sa, sb)
        x, y = ra[k], rb[k]
        track[0] += 1
        if x != y:
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            size[x] += size[y]
            track[2] -= 1
            if size[x] > track[1]:
                track[1] = size[x]
        if track[1] < lower:
            track[3] = track[0]
        if track[4] < 0 and track[1] > upper:
            track[4] = track[0]


class EdgeChoiceEngine(SteppedEngine):
    """Engine E10 for :class:`~unde.spec.EdgeChoiceRule`."""

    code = "E10"
    default_max_steps = 10_000_000
    time_label = "Links added per node"
    substrate_kinds = ("none",)
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, EdgeChoiceRule)
        n = float(params[rule.nodes])
        if n != int(n) or n < 2:
            raise ValueError(f"{spec.id}: {rule.nodes} must be a whole number, 2 or more")
        if n > 3e9:
            raise ValueError(f"{spec.id}: at most 3 000 000 000 nodes (cluster sizes are multiplied)")
        res = float(params[rule.resolution])
        if res != int(res) or res < 1:
            raise ValueError(f"{spec.id}: {rule.resolution} must be a whole number, 1 or more")
        if params[rule.selection] == "bohman-frieze" and rule.candidates != 2:
            raise ValueError(f"{spec.id}: the Bohman-Frieze rule is defined for two candidates")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        n = int(float(params[rule.nodes]))
        return {"n": n, "selection": SELECTIONS.index(str(params[rule.selection])),
                "candidates": int(rule.candidates),
                "block": max(1, round(n / float(params[rule.resolution]))),
                "lower": float(n) ** float(params[rule.lower_exponent]),
                "upper": float(params[rule.upper_share]) * n}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("share of nodes in the largest cluster", "number of clusters / number of nodes")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        track = np.array([0, 1, n, 0, -1], np.int64)
        state.data.update(parent=np.arange(n, dtype=np.int64), size=np.ones(n, np.int64), track=track,
                          rng=seed_state(np.uint64(state.seed)))

    def _row(self, state: SteppedState) -> list[float]:
        n, track = state.compiled.data["n"], state.data["track"]
        return [float(track[1]) / n, float(track[2]) / n]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        count = c["block"]
        if stop.max_time is not None:  # do not pass the requested number of links
            count = min(count, max(1, int(np.ceil(stop.max_time * c["n"] - 1e-9)) - int(d["track"][0])))
        add_links(d["parent"], d["size"], d["track"], d["rng"], count, c["selection"], c["candidates"],
                  c["lower"], c["upper"])
        state.time = float(d["track"][0]) / c["n"]
        return "absorbed" if d["track"][2] == 1 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        n, track = state.compiled.data["n"], state.data["track"]
        t0, t1 = int(track[3]), int(track[4])
        reached = t1 >= 0
        return {"n_nodes": n, "links_added": int(track[0]), "largest_cluster": int(track[1]),
                "largest_share": float(track[1]) / n, "n_clusters": int(track[2]),
                "t0": float(t0), "t1": float(t1) if reached else float("nan"),
                "window": float(t1 - t0) if reached else float("nan"),
                "t0_per_node": t0 / n, "t1_per_node": t1 / n if reached else float("nan"),
                "window_per_node": (t1 - t0) / n if reached else float("nan")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        parent, size = state.data["parent"], state.data["size"]
        root = np.array([_find(parent, a) for a in range(parent.size)], np.int64)
        return {"cluster": root, "cluster_size": size[root]}
