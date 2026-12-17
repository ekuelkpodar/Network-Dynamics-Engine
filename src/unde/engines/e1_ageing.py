"""Engine E1, ageing of a dependency network (Vural, Morrison, Mahadevan 2014).

Executes :class:`~unde.spec.DependencyAgeingRule`; there is no given
network: every run grows its own dependency network ("organism") first.

Growth (source step 1): start with one node; each new node depends on one
existing node and one existing node depends on it, the existing node drawn
uniformly ('neutral') or in proportion to its degree ('preferential').
Ageing (step 2): a share d of the nodes starts broken; at every step each
working node breaks with probability gamma0 and each broken one is repaired
with probability gamma1; then every working node whose providers are
broken in strict majority breaks, repeated until no more break.  The
organism dies when the share of working nodes (its vitality) is at most eta.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import DependencyAgeingRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def _pick(i, preferential, ends, n_ends, exclude, rng):  # type: ignore[no-untyped-def]
    """An existing node among 0..i-1, uniformly or in proportion to degree."""
    while True:
        if preferential and n_ends > 0:
            v = ends[randint(rng, n_ends)]
        else:
            v = randint(rng, i)
        if v != exclude:
            return v


@njit(cache=True)
def grow(n, preferential, rng):  # type: ignore[no-untyped-def]
    """Edge lists (provider, dependent) of a grown dependency network."""
    src = np.empty(2 * (n - 1), np.int64)
    dst = np.empty(2 * (n - 1), np.int64)
    ends = np.empty(4 * (n - 1), np.int64)
    n_ends = 0
    e = 0
    for v in range(1, n):
        j = _pick(v, preferential, ends, n_ends, -1, rng)
        src[e] = j
        dst[e] = v
        e += 1
        ends[n_ends] = j
        ends[n_ends + 1] = v
        n_ends += 2
        j = _pick(v, preferential, ends, n_ends, v, rng)
        src[e] = v
        dst[e] = j
        e += 1
        ends[n_ends] = v
        ends[n_ends + 1] = j
        n_ends += 2
    return src, dst


@njit(cache=True)
def age_step(x, prov_ptr, prov, dep_ptr, dep, g0, g1, bad, queue, rng):  # type: ignore[no-untyped-def]
    """One ageing step (source steps 2b and 2c); returns the number working."""
    n = x.shape[0]
    for i in range(n):
        if x[i] == 1:
            if uniform(rng) < g0:
                x[i] = 0
        elif g1 > 0.0 and uniform(rng) < g1:
            x[i] = 1
    head = 0
    tail = 0
    for i in range(n):
        b = 0
        for p in range(prov_ptr[i], prov_ptr[i + 1]):
            if x[prov[p]] == 0:
                b += 1
        bad[i] = b
        if x[i] == 1 and 2 * b > prov_ptr[i + 1] - prov_ptr[i]:
            x[i] = 0
            queue[tail] = i
            tail += 1
    while head < tail:
        u = queue[head]
        head += 1
        for p in range(dep_ptr[u], dep_ptr[u + 1]):
            w = dep[p]
            bad[w] += 1
            if x[w] == 1 and 2 * bad[w] > prov_ptr[w + 1] - prov_ptr[w]:
                x[w] = 0
                queue[tail] = w
                tail += 1
    alive = 0
    for i in range(n):
        alive += x[i]
    return alive


def _csr(n: int, key: NDArray[np.int64], val: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    order = np.argsort(key, kind="stable")
    ptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(key, minlength=n), out=ptr[1:])
    return ptr, val[order].astype(np.int64)


def provider_statistics(prov_ptr: NDArray[np.int64], prov: NDArray[np.int64]) -> tuple[float, float]:
    """P(1), the share of nodes with one provider, and P(1, 1), the share of
    those whose provider also has one provider."""
    k = np.diff(prov_ptr)
    one = np.flatnonzero(k == 1)
    p1 = one.size / k.size
    p11 = float(np.mean(k[prov[prov_ptr[one]]] == 1)) if one.size else 0.0
    return float(p1), p11


class DependencyAgeingEngine(SteppedEngine):
    """Engine E1 for ageing by interdependency (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    substrate_kinds = ("none",)
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DependencyAgeingRule)
        n = float(params[rule.nodes_param])
        if n != int(n) or n < 2:
            raise ValueError(f"{spec.id}: {rule.nodes_param} must be a whole number, at least 2")
        g0, g1 = float(params[rule.failure_param]), float(params[rule.repair_param])
        for name, v in ((rule.failure_param, g0), (rule.repair_param, g1),
                        (rule.damage_param, float(params[rule.damage_param])),
                        (rule.death_param, float(params[rule.death_param]))):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{spec.id}: {name} must be between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DependencyAgeingRule)
        return {"n": int(float(params[rule.nodes_param])), "g0": float(params[rule.failure_param]),
                "g1": float(params[rule.repair_param]), "d": float(params[rule.damage_param]),
                "eta": float(params[rule.death_param]), "pref": rule.growth == "preferential"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("vitality", "broken in this step")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["n"]
        rng = seed_state(np.uint64(state.seed))
        src, dst = grow(n, c["pref"], rng)
        prov_ptr, prov = _csr(n, dst, src)
        dep_ptr, dep = _csr(n, src, dst)
        x = np.ones(n, np.int64)
        n_bad = round(c["d"] * n)
        if n_bad:
            perm = np.arange(n)
            for i in range(n_bad):
                j = i + randint(rng, n - i)
                perm[i], perm[j] = perm[j], perm[i]
            x[perm[:n_bad]] = 0
        p1, p11 = provider_statistics(prov_ptr, prov)
        state.data.update(rng=rng, x=x, prov_ptr=prov_ptr, prov=prov, dep_ptr=dep_ptr, dep=dep,
                          bad=np.zeros(n, np.int64), queue=np.zeros(n, np.int64), alive=int(x.sum()),
                          drop=0, vit=[], p1=p1, p11=p11, lifetime=None)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["alive"] / d["x"].size, float(d["drop"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        before = d["alive"]
        d["alive"] = int(age_step(d["x"], d["prov_ptr"], d["prov"], d["dep_ptr"], d["dep"], c["g0"], c["g1"],
                                  d["bad"], d["queue"], d["rng"]))
        d["drop"] = max(before - d["alive"], 0)
        d["vit"].append(d["alive"] / c["n"])
        state.time = float(state.step + 1)
        if d["alive"] <= c["eta"] * c["n"]:
            d["lifetime"] = state.step + 1
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        p1, p11 = d["p1"], d["p11"]
        return {"steps": len(d["vit"]), "lifetime": d["lifetime"], "vitality": d["alive"] / d["x"].size,
                "provider_one_share": p1, "provider_one_one_share": p11,
                "initial_slope_factor": 1.0 + p1 / (1.0 - p11) if p11 < 1 else float("inf")}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"vitality": np.asarray(state.data["vit"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"working": d["x"].copy(), "providers": np.diff(d["prov_ptr"])}
