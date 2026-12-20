"""Engine E10, jigsaw percolation (Brummitt, Chatterjee, Dey and
Sivakoff, Ann. Appl. Probab. 25 (2015) 2013-2038).

Executes :class:`~unde.spec.JigsawRule`.  Both graphs are built by the
engine: the people graph (Erdos-Renyi, or a power-law configuration
model) and the puzzle graph (ring, square grid or star).  One step is
one application of the source's Eq. 2.1: every pair of jigsaw clusters
that is joined both by a people link and by a puzzle link is merged,
three or more at once where such pairs chain.  The run stops when no
more merges can be made; the people graph has solved the puzzle if a
single cluster is left.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import JigsawRule, ModelSpec
from .base import Compiled
from .e10_clusters import random_pairs
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("people", "link", "exponent", "min_degree")


def puzzle_edges(kind: str, n: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The puzzle graph: the n-cycle, the grid or the star centred on the last piece.
    The grid is side x side when n is a perfect square, as in the source, and otherwise
    the most nearly square rows x cols with rows x cols = n (a path when n is prime)."""
    idx = np.arange(n, dtype=np.int64)
    if kind == "ring":
        return idx, (idx + 1) % n
    if kind == "star":
        return idx[:-1], np.full(n - 1, n - 1, np.int64)
    rows = next(r for r in range(math.isqrt(n), 0, -1) if n % r == 0)
    grid = idx.reshape(rows, n // rows)
    a = np.concatenate((grid[:, :-1].ravel(), grid[:-1, :].ravel()))
    b = np.concatenate((grid[:, 1:].ravel(), grid[1:, :].ravel()))
    return a, b


def power_law_people(n: int, exponent: float, dmin: int,
                     rng: np.random.Generator) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Configuration model with i.i.d. degrees, P(k) proportional to k^-exponent for
    k >= dmin (up to n - 1), half-edges matched at random (Section 3.2); the sum of
    the degrees is made even by adding one to the last.  Self-loops and repeated
    links are kept, as in the source's multigraph, but make no difference to the
    dynamic."""
    ks = np.arange(dmin, n, dtype=np.float64)
    prob = ks ** -exponent
    deg = rng.choice(ks.astype(np.int64), size=n, p=prob / prob.sum())
    if deg.sum() % 2:
        deg[-1] += 1
    stubs = rng.permutation(np.repeat(np.arange(n, dtype=np.int64), deg))
    return stubs[0::2], stubs[1::2]


def _find(parent: NDArray[np.int64]) -> NDArray[np.int64]:
    """Fully compressed labels of a union-find array."""
    while True:
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            return parent
        parent = nxt


class JigsawEngine(SteppedEngine):
    """Engine E10 for jigsaw percolation (see the module docstring)."""

    code = "E10"
    default_max_steps = 1_000_000
    time_label = "Step"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: JigsawRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, JigsawRule)
        v = self._values(params, rule)
        if v["people"] != int(v["people"]) or v["people"] < 3:
            raise ValueError(f"{spec.id}: the number of people must be a whole number of at "
                             "least three")
        if v["min_degree"] != int(v["min_degree"]):
            raise ValueError(f"{spec.id}: the smallest degree must be a whole number")
        if rule.power_law_people and v["min_degree"] >= v["people"]:
            raise ValueError(f"{spec.id}: the smallest degree must be below the number of people")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        return {**v, "n": int(v["people"]), "puzzle": rule.puzzle,
                "power_law": rule.power_law_people}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("clusters", "largest cluster")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n = c["n"]
        if c["power_law"]:
            pa, pb = power_law_people(n, c["exponent"], int(c["min_degree"]), rng)
        else:
            pa, pb = random_pairs(n, c["link"], rng)
        za, zb = puzzle_edges(c["puzzle"], n)
        state.data.update(rng=rng, people=(pa, pb), puzzle=(za, zb),
                          label=np.arange(n, dtype=np.int64), merges=0,
                          people_links=int(pa.size), connected=self._connected(n, pa, pb))

    @staticmethod
    def _connected(n: int, a: NDArray[np.int64], b: NDArray[np.int64]) -> bool:
        parent = np.arange(n, dtype=np.int64)
        while True:
            root = _find(parent)
            ra, rb = root[a], root[b]
            diff = ra != rb
            if not diff.any():
                break
            np.minimum.at(root, np.maximum(ra[diff], rb[diff]), np.minimum(ra[diff], rb[diff]))
            parent = root
        return bool(np.unique(_find(parent)).size == 1)

    def _row(self, state: SteppedState) -> list[float]:
        label = state.data["label"]
        counts = np.bincount(label)
        counts = counts[counts > 0]
        return [float(counts.size), float(counts.max())]

    def _pairs(self, label: NDArray[np.int64], a: NDArray[np.int64],
               b: NDArray[np.int64]) -> NDArray[np.int64]:
        n = label.size
        la, lb = label[a], label[b]
        keep = la != lb
        lo, hi = np.minimum(la[keep], lb[keep]), np.maximum(la[keep], lb[keep])
        return np.unique(lo * n + hi)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        label = d["label"]
        n = label.size
        both = np.intersect1d(self._pairs(label, *d["people"]), self._pairs(label, *d["puzzle"]),
                              assume_unique=True)
        if both.size == 0:
            return "absorbed"
        # the clusters after the step are the connected components of the graph of
        # clusters joined by a pair in ``both`` (Eq. 2.1)
        parent = np.arange(n, dtype=np.int64)
        lo, hi = both // n, both % n
        while lo.size:
            root = _find(parent)
            rl, rh = root[lo], root[hi]
            diff = rl != rh
            lo, hi = np.minimum(rl[diff], rh[diff]), np.maximum(rl[diff], rh[diff])
            if lo.size:
                np.minimum.at(parent, hi, lo)
        d["label"] = _find(parent)[label]
        d["merges"] += 1
        state.time = float(state.step + 1)
        return "absorbed" if np.unique(d["label"]).size == 1 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        counts = np.bincount(d["label"])
        counts = counts[counts > 0]
        return {"n_people": c["n"], "people_links": d["people_links"],
                "solved": bool(counts.size == 1), "steps": int(d["merges"]),
                "n_clusters": int(counts.size), "largest_cluster": int(counts.max()),
                "people_connected": d["connected"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"cluster": state.data["label"].astype(np.float64)}
