"""Engine E1, Schumpeterian creative destruction (Thurner, Klimek, Hanel 2010).

Executes :class:`~unde.spec.SchumpeterRule`; there is no given network.  N
goods exist (sigma = 1) or not (0).  The fixed random rule tables give each
good a Poisson(r+) number of productive pairs and a Poisson(r-) number of
destructive pairs of goods, the pairs drawn uniformly from all pairs of
distinct goods (each table entry is 1 with probability r / C(N, 2)).  At
every time step each good is updated once, in random order: Delta = (number
of its productive pairs with both goods present) minus (number of its
destructive pairs with both present); the good then exists if Delta > 0,
not if Delta < 0, and is unchanged if Delta = 0; finally its state flips
with probability p (spontaneous innovation or disaster).  The run starts
with a share D0 of the goods, drawn at random.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SchumpeterRule
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


def rule_table(n: int, r: float, rng: np.random.Generator) -> tuple[NDArray[np.int64], ...]:
    """CSR (ptr, a, b): for each good the pairs {a, b} of distinct goods that
    act on it; each of the C(n, 2) pairs is present with probability r / C(n, 2)."""
    pairs = n * (n - 1) // 2
    prob = min(r / pairs, 1.0) if pairs else 0.0
    counts = rng.binomial(pairs, prob, n)
    ptr = np.zeros(n + 1, np.int64)
    np.cumsum(counts, out=ptr[1:])
    a = np.empty(ptr[-1], np.int64)
    b = np.empty(ptr[-1], np.int64)
    for k in range(n):
        idx = rng.choice(pairs, counts[k], replace=False)
        # unordered pair number -> (i, j), i < j
        i = (n - 2 - np.floor(np.sqrt(-8 * idx + 4 * n * (n - 1) - 7) / 2.0 - 0.5)).astype(np.int64)
        j = idx + i + 1 - n * (n - 1) // 2 + (n - i) * ((n - i) - 1) // 2
        a[ptr[k]:ptr[k + 1]] = i
        b[ptr[k]:ptr[k + 1]] = j
    return ptr, a, b


@njit(cache=True)
def _delta(k, s, pp, pa, pb, dp, da, db):  # type: ignore[no-untyped-def]
    d = 0
    for e in range(pp[k], pp[k + 1]):
        d += s[pa[e]] * s[pb[e]]
    for e in range(dp[k], dp[k + 1]):
        d -= s[da[e]] * s[db[e]]
    return d


@njit(cache=True)
def schumpeter_step(s, order, pp, pa, pb, dp, da, db, p, rng):  # type: ignore[no-untyped-def]
    """One time step: every good once, in random order; returns the number changed."""
    n = s.shape[0]
    for i in range(n - 1, 0, -1):
        j = randint(rng, i + 1)
        order[i], order[j] = order[j], order[i]
    changed = 0
    for t in range(n):
        k = order[t]
        old = s[k]
        d = _delta(k, s, pp, pa, pb, dp, da, db)
        if d > 0:
            s[k] = 1
        elif d < 0:
            s[k] = 0
        if p > 0.0 and uniform(rng) < p:
            s[k] = 1 - s[k]
        if s[k] != old:
            changed += 1
    return changed


@njit(cache=True)
def active_count(s, ptr, a, b):  # type: ignore[no-untyped-def]
    """Active productions (or destructions): rules whose pair and target all exist."""
    c = 0
    for k in range(s.shape[0]):
        if s[k]:
            for e in range(ptr[k], ptr[k + 1]):
                c += s[a[e]] * s[b[e]]
    return c


class SchumpeterEngine(SteppedEngine):
    """Engine E1 for Schumpeterian creative destruction (see the module docstring)."""

    code = "E1"
    default_max_steps = 5_000
    substrate_kinds = ("none",)
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SchumpeterRule)
        n = float(params[rule.goods_param])
        if n != int(n) or n < 3:
            raise ValueError(f"{spec.id}: {rule.goods_param} must be a whole number, at least 3")
        for name in (rule.production_param, rule.destruction_param):
            if not float(params[name]) >= 0.0:
                raise ValueError(f"{spec.id}: {name} must not be negative")
        for name in (rule.innovation_param, rule.initial_param):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} must be between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SchumpeterRule)
        return {"n": int(float(params[rule.goods_param])), "r_pos": float(params[rule.production_param]),
                "r_neg": float(params[rule.destruction_param]), "p": float(params[rule.innovation_param]),
                "d0": float(params[rule.initial_param])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("diversity", "active productions", "active destructions", "goods changed")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["n"]
        setup = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 571])))
        pp, pa, pb = rule_table(n, c["r_pos"], setup)
        dp, da, db = rule_table(n, c["r_neg"], setup)
        s = np.zeros(n, np.int64)
        s[setup.choice(n, round(c["d0"] * n), replace=False)] = 1
        state.data.update(rng=seed_state(np.uint64(state.seed)), s=s, order=np.arange(n, dtype=np.int64),
                          pp=pp, pa=pa, pb=pb, dp=dp, da=da, db=db, changed=0, div=[])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["s"].mean()), float(active_count(d["s"], d["pp"], d["pa"], d["pb"])),
                float(active_count(d["s"], d["dp"], d["da"], d["db"])), float(d["changed"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["changed"] = int(schumpeter_step(d["s"], d["order"], d["pp"], d["pa"], d["pb"], d["dp"], d["da"],
                                           d["db"], c["p"], d["rng"]))
        d["div"].append(float(d["s"].mean()))
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        div = np.asarray(state.data["div"])
        steps_changed = float(np.mean(np.diff(div) != 0)) if div.size > 1 else 0.0
        return {"steps": int(div.size), "diversity": float(state.data["s"].mean()),
                "mean_diversity": float(div.mean()) if div.size else 0.0,
                "share_of_steps_with_change": steps_changed}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"diversity": np.asarray(state.data["div"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"exists": state.data["s"].copy()}
