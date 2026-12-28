"""Engine E9, the container model of human mobility (L. Alessandretti,
U. Aslak and S. Lehmann, 'The scales of human mobility', Nature 587 (2020)
402-407).

Executes :class:`~unde.spec.ContainerMobilityRule`.  Space is a hierarchy H
of L levels: level 1 holds the locations, and every container at level l
(1 <= l < L) lies in exactly one container at level l + 1.  Here H is the
nested grid of the source's Supplementary Note 3: a container at level
l + 1 splits into b x b containers at level l, the top level (L) is the whole
grid, and a location is a level-1 cell, so a location is the sequence
k = (k_1, ..., k_L) of the containers holding it.

The level-distance d(j, k) is the highest level at which the sequences of j
and k differ (0 when j = k).  An individual at j moves to k != j with
probability (Methods, Model description)

    P(j -> k) = p[d(j,h), d(j,k)] a(k_d) / (1 - a(j_d)) prod_{l < d} a(k_l),

where d = d(j, k), h is the home location (the most attractive child at every
level) and a(k_l) is the attractiveness of container k_l among the children
of its parent (they sum to one).  Following Supplementary Note 3,
attractiveness among siblings is a power law of their (randomly shuffled)
rank with exponent ``exponent``, and each row of p is drawn uniformly and
normalised.  The rows are indexed by d(j, h) = 0..L-1 and the columns by
d = 1..L-1, since the top level is the whole grid and cannot be left; the
source calls p an L x L matrix with its levels counted differently.

A run is a trace of ``displacements`` moves from a random start (Methods,
Generating traces, steps 1-4).  :func:`estimate_p` and :func:`estimate_a`
give the maximum likelihood estimates of Methods, Likelihood optimization,
for a known H: fractions of transitions and of choices.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ContainerMobilityRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("levels", "branching", "exponent", "displacements")


class Hierarchy:
    """A nested grid with its attractiveness a and level-distance matrix p."""

    def __init__(self, levels: int, branching: int, exponent: float,
                 rng: np.random.Generator) -> None:
        self.L, self.b = levels, branching
        self.side = branching ** (levels - 1)          # locations per grid side
        kids = branching * branching
        # a[l][parent index, child slot]: attractiveness of each child, levels 1..L-1
        self.a: list[NDArray[np.float64]] = [np.zeros((0, 0))]
        for lev in range(1, levels):
            parents = (branching ** (levels - 1 - lev)) ** 2
            ranks = np.arange(1, kids + 1, dtype=np.float64)
            w = np.empty((parents, kids))
            for q in range(parents):
                w[q] = ranks[rng.permutation(kids)] ** -exponent
            self.a.append(w / w.sum(axis=1, keepdims=True))
        p = rng.random((levels, levels - 1))
        self.p = p / p.sum(axis=1, keepdims=True)        # rows d_h = 0..L-1, cols d = 1..L-1
        self.home = self.locate()

    # a location is a pair (x, y) of grid cells; its container at level l is (x, y) // b^(l-1)
    def container(self, loc: tuple[int, int], lev: int) -> tuple[int, int]:
        s = self.b ** (lev - 1)
        return loc[0] // s, loc[1] // s

    def index(self, cont: tuple[int, int], lev: int) -> int:
        """Flat index of a level-``lev`` container among all containers of that level."""
        width = int(self.b ** (self.L - lev))
        return cont[0] * width + cont[1]

    def slot(self, cont: tuple[int, int]) -> int:
        """Position of a container among its b x b siblings."""
        return (cont[0] % self.b) * self.b + cont[1] % self.b

    def attract(self, cont: tuple[int, int], lev: int) -> float:
        parent = (cont[0] // self.b, cont[1] // self.b)
        return float(self.a[lev][self.index(parent, lev + 1), self.slot(cont)])

    def locate(self) -> tuple[int, int]:
        """The home: the most attractive child at every level, from the top down."""
        cont = (0, 0)
        for lev in range(self.L - 1, 0, -1):
            row = self.a[lev][self.index(cont, lev + 1)]
            s = int(np.argmax(row))
            cont = (cont[0] * self.b + s // self.b, cont[1] * self.b + s % self.b)
        return cont

    def level_distance(self, j: tuple[int, int], k: tuple[int, int]) -> int:
        for lev in range(self.L - 1, 0, -1):
            if self.container(j, lev) != self.container(k, lev):
                return lev
        return 0

    def descend(self, cont: tuple[int, int], lev: int, rng: np.random.Generator,
                choices: list[tuple[int, int, int]] | None = None) -> tuple[int, int]:
        """From a container at level ``lev``, pick children by attractiveness down to a location."""
        while lev > 1:
            row = self.a[lev - 1][self.index(cont, lev)]
            s = int(rng.choice(row.size, p=row))
            if choices is not None:
                choices.append((lev - 1, self.index(cont, lev), s))
            cont = (cont[0] * self.b + s // self.b, cont[1] * self.b + s % self.b)
            lev -= 1
        return cont

    def move(self, j: tuple[int, int], rng: np.random.Generator,
             choices: list[tuple[int, int, int]] | None = None) -> tuple[tuple[int, int], int]:
        dh = self.level_distance(j, self.home)
        d = 1 + int(rng.choice(self.L - 1, p=self.p[dh]))
        cur = self.container(j, d)
        parent = (cur[0] // self.b, cur[1] // self.b)
        row = self.a[d][self.index(parent, d + 1)].copy()
        row[self.slot(cur)] = 0.0
        s = int(rng.choice(row.size, p=row / row.sum()))
        cont = (parent[0] * self.b + s // self.b, parent[1] * self.b + s % self.b)
        return self.descend(cont, d, rng, choices), d

    def probability(self, j: tuple[int, int], k: tuple[int, int],
                    p: NDArray[np.float64] | None = None) -> float:
        """P_{H,a,p}(j -> k) of Methods, Model description (0 for k = j)."""
        p = self.p if p is None else p
        d = self.level_distance(j, k)
        if d == 0:
            return 0.0
        dh = self.level_distance(j, self.home)
        out = p[dh, d - 1] * self.attract(self.container(k, d), d) / (
            1.0 - self.attract(self.container(j, d), d))
        for lev in range(1, d):
            out *= self.attract(self.container(k, lev), lev)
        return float(out)


def estimate_p(h: Hierarchy, trace: list[tuple[int, int]]) -> NDArray[np.float64]:
    """Maximum likelihood p for known H and a: the fraction of transitions at each
    level-distance among those starting at each level-distance from home (rows with no
    transitions are NaN)."""
    counts = np.zeros_like(h.p)
    for j, k in itertools.pairwise(trace):
        counts[h.level_distance(j, h.home), h.level_distance(j, k) - 1] += 1
    with np.errstate(invalid="ignore"):
        return counts / counts.sum(axis=1, keepdims=True)


def estimate_a(h: Hierarchy, choices: list[tuple[int, int, int]]) -> list[NDArray[np.float64]]:
    """Attractiveness as the fraction of times each child was chosen among its siblings
    (from the descent choices, which are not restricted)."""
    out: list[NDArray[np.float64]] = [np.zeros((0, 0))]
    for lev in range(1, h.L):
        out.append(np.zeros_like(h.a[lev]))
    for lev, parent, s in choices:
        out[lev][parent, s] += 1
    for lev in range(1, h.L):
        tot = out[lev].sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore"):
            out[lev] = out[lev] / tot
    return out


def log_likelihood(h: Hierarchy, trace: list[tuple[int, int]],
                   p: NDArray[np.float64] | None = None) -> float:
    return float(sum(np.log(h.probability(j, k, p))
                     for j, k in itertools.pairwise(trace)))


class ContainerMobilityEngine(SteppedEngine):
    """Engine E9 for the container model (see the module docstring)."""

    code = "E9"
    default_max_steps = 1_000_000
    time_label = "Displacements"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: ContainerMobilityRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ContainerMobilityRule)
        v = self._values(params, rule)
        for name in ("levels", "branching", "displacements"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["levels"] < 2:
            raise ValueError(f"{spec.id}: the hierarchy needs at least two levels")
        if v["branching"] < 2:
            raise ValueError(f"{spec.id}: each container splits into at least 2 x 2 children")
        if v["branching"] ** (2 * (v["levels"] - 1)) > 4_000_000:
            raise ValueError(f"{spec.id}: the grid would have more than 4 million locations")
        if v["exponent"] < 0:
            raise ValueError(f"{spec.id}: the attractiveness exponent must be non-negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("level-distance of the move", "displacement (cells)",
                "level-distance from home")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        h = Hierarchy(int(c["levels"]), int(c["branching"]), float(c["exponent"]), rng)
        start = (int(rng.integers(h.side)), int(rng.integers(h.side)))
        state.data.update(h=h, rng=rng, trace=[start], levels=[0], dist=[0.0], choices=[])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        h: Hierarchy = d["h"]
        return [float(d["levels"][-1]), d["dist"][-1],
                float(h.level_distance(d["trace"][-1], h.home))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        h: Hierarchy = d["h"]
        j = d["trace"][-1]
        k, lev = h.move(j, d["rng"], d["choices"])
        d["trace"].append(k)
        d["levels"].append(lev)
        d["dist"].append(float(np.hypot(k[0] - j[0], k[1] - j[1])))
        state.time = float(len(d["trace"]) - 1)
        return "absorbed" if len(d["trace"]) - 1 >= int(state.compiled.data["displacements"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        h: Hierarchy = d["h"]
        trace = d["trace"]
        xs = np.array(trace, dtype=np.float64)
        centre = xs.mean(axis=0)
        gyration = float(np.sqrt(((xs - centre) ** 2).sum(axis=1).mean()))
        out: dict[str, Any] = {"displacements": len(trace) - 1, "locations": h.side ** 2,
                               "distinct_locations": len(set(trace)),
                               "radius_of_gyration": gyration}
        if len(trace) > 1:
            dist = np.array(d["dist"][1:])
            lev = np.array(d["levels"][1:])
            for level in range(1, h.L):
                sel = dist[lev == level]
                out[f"median_displacement_level_{level}"] = (float(np.median(sel)) if sel.size
                                                             else float("nan"))
                out[f"share_of_moves_level_{level}"] = float(np.mean(lev == level))
            out["log_likelihood"] = log_likelihood(h, trace)
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        xs = np.array(d["trace"], dtype=np.int64)
        return {"x": xs[:, 0], "y": xs[:, 1], "level_distance": np.array(d["levels"], np.int64)}
