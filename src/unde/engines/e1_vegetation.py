"""Engine E1, arid vegetation with local facilitation (Kéfi, Rietkerk,
Alados et al. 2007).

Executes :class:`~unde.spec.VegetationFacilitationRule` on a static
undirected network (the source uses a 100 x 100 square lattice with four
neighbours).  Each cell is vegetated (+), empty (0) or degraded (-).  With
rho+ the share of vegetated cells and q+|s the share of vegetated
neighbours of a cell, the rates are

* colonisation 0 -> +: (delta rho+ + (1 - delta) q+|0) (b - c rho+),
* death + -> 0: m,
* degradation 0 -> -: d,
* regeneration - -> 0: r + f q+|-.

Updates are asynchronous: one time unit is k rounds of N random cell picks;
a picked cell makes each of its changes with probability rate / k, where k
is the smallest whole number at least the largest total rate a cell can
have.  rho+ is kept current after every change.

Patches are groups of vegetated cells joined through links; their sizes are
counted after every time unit and summed over the second half of the run.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, VegetationFacilitationRule
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState

PLUS, EMPTY, DEGRADED = 1, 0, 2


@njit(cache=True)
def vegetation_rounds(ptr, idx, s, counts, rounds, m, b, delta, c, d, r, f, rng):  # type: ignore[no-untyped-def]
    """``rounds`` rounds of N picks, each change with probability rate / rounds;
    ``counts`` holds the number of cells in each state and is kept current."""
    n = s.shape[0]
    for _ in range(rounds * n):
        i = randint(rng, n)
        si = s[i]
        if si == PLUS:
            if uniform(rng) < m / rounds:
                s[i] = EMPTY
                counts[PLUS] -= 1
                counts[EMPTY] += 1
            continue
        deg = ptr[i + 1] - ptr[i]
        q = 0.0
        if deg > 0:
            k = 0
            for j in range(ptr[i], ptr[i + 1]):
                if s[idx[j]] == PLUS:
                    k += 1
            q = k / deg
        u = uniform(rng) * rounds
        if si == EMPTY:
            rho = counts[PLUS] / n
            grow = (delta * rho + (1.0 - delta) * q) * max(b - c * rho, 0.0)
            if u < grow:
                s[i] = PLUS
                counts[EMPTY] -= 1
                counts[PLUS] += 1
            elif u < grow + d:
                s[i] = DEGRADED
                counts[EMPTY] -= 1
                counts[DEGRADED] += 1
        elif u < r + f * q:
            s[i] = EMPTY
            counts[DEGRADED] -= 1
            counts[EMPTY] += 1


@njit(cache=True)
def _find(parent, i):  # type: ignore[no-untyped-def]
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def patch_sizes(ptr, idx, s, parent, out):  # type: ignore[no-untyped-def]
    """Add one to ``out[size]`` for every patch of vegetated cells; returns the largest size."""
    n = s.shape[0]
    for i in range(n):
        parent[i] = i
    for i in range(n):
        if s[i] != PLUS:
            continue
        for j in range(ptr[i], ptr[i + 1]):
            k = idx[j]
            if k > i and s[k] == PLUS:
                a = _find(parent, i)
                bb = _find(parent, k)
                if a != bb:
                    parent[bb] = a
    size = np.zeros(n, np.int64)
    for i in range(n):
        if s[i] == PLUS:
            size[_find(parent, i)] += 1
    big = 0
    for i in range(n):
        if size[i] > 0:
            out[size[i]] += 1
            if size[i] > big:
                big = size[i]
    return big


class VegetationEngine(SteppedEngine):
    """Engine E1 for arid vegetation with local facilitation (see the module docstring)."""

    code = "E1"
    default_max_steps = 4_000
    substrate_kinds = ("static",)
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, VegetationFacilitationRule)
        for name in (rule.mortality_param, rule.establishment_param, rule.competition_param,
                     rule.degradation_param, rule.regeneration_param, rule.facilitation_param):
            if not float(params[name]) >= 0.0:
                raise ValueError(f"{spec.id}: {name} must not be negative")
        for name in (rule.global_param, rule.initial_param, rule.degraded_param):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} must be between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, VegetationFacilitationRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: {spec.name} needs at least one cell")
        v = {k: float(params[getattr(rule, f"{k}_param")]) for k in
             ("mortality", "establishment", "global", "competition", "degradation", "regeneration",
              "facilitation", "initial", "degraded")}
        top = max(v["mortality"], v["establishment"] + v["degradation"],
                  v["regeneration"] + v["facilitation"], 1.0)
        return {"ptr": np.asarray(graph.indptr, np.int64), "idx": np.asarray(graph.indices, np.int64),
                **v, "rounds": math.ceil(top - 1e-12)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("vegetation cover", "empty", "degraded", "largest patch")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        setup = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 377])))
        s = np.full(n, EMPTY, np.int8)
        order = setup.permutation(n)
        plants = round(c["initial"] * n)
        s[order[:plants]] = PLUS
        s[order[plants:plants + round(c["degraded"] * (n - plants))]] = DEGRADED
        counts = np.bincount(s, minlength=3).astype(np.int64)
        state.data.update(rng=seed_state(np.uint64(state.seed)), s=s, counts=counts,
                          parent=np.zeros(n, np.int64), hist=np.zeros(n + 1, np.int64),
                          scratch=np.zeros(n + 1, np.int64), big=0, cover=[])
        d = state.data
        d["big"] = int(patch_sizes(c["ptr"], c["idx"], s, d["parent"], d["scratch"]))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        n = state.compiled.graph.n_nodes
        return [d["counts"][PLUS] / n, d["counts"][EMPTY] / n, d["counts"][DEGRADED] / n, float(d["big"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        vegetation_rounds(c["ptr"], c["idx"], d["s"], d["counts"], c["rounds"], c["mortality"],
                          c["establishment"], c["global"], c["competition"], c["degradation"],
                          c["regeneration"], c["facilitation"], d["rng"])
        d["scratch"][:] = 0
        d["big"] = int(patch_sizes(c["ptr"], c["idx"], d["s"], d["parent"], d["scratch"]))
        d["cover"].append(d["counts"][PLUS] / n)
        state.time = float(state.step + 1)
        if 2 * (state.step + 1) > (stop.max_steps or self.default_max_steps):
            d["hist"] += d["scratch"]
        if d["counts"][PLUS] == 0:  # with no vegetation nothing can colonise: the desert is absorbing
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        cover = np.asarray(state.data["cover"])
        tail = cover[len(cover) // 2:]
        hist = state.data["hist"]
        return {"steps": int(cover.size), "cover": float(cover[-1]) if cover.size else 0.0,
                "mean_cover": float(tail.mean()) if tail.size else 0.0,
                "desert": bool(state.data["counts"][PLUS] == 0),
                "patches_counted": int(hist.sum())}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        hist = state.data["hist"]
        sizes = np.flatnonzero(hist)
        return {"patch_size": sizes.astype(np.int64), "patch_count": hist[sizes]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"state": state.data["s"].astype(np.int64)}
