"""Engine E1, multilevel selection by group splitting (Traulsen, Nowak 2006).

Executes :class:`~unde.spec.GroupSplittingRule`; there is no network.  The
population is m groups of cooperators and defectors.  In a group of k
individuals with i cooperators a cooperator's payoff is b (i - 1) / (k - 1) - c
and a defector's b i / (k - 1) (0 and -c alone in a group); fitness is
1 - w + w * payoff.

One step is one reproductive event: an individual of the whole population is
chosen in proportion to fitness and its offspring (same strategy) joins its
group, or with probability lambda (migration) a random other group.  A group
that then holds more than n individuals splits with probability q (members
assigned at random to two non-empty daughter groups, one of which replaces
another group chosen at random) or otherwise loses a random member.  Between
events every group holds 1 to n individuals.  The run ends (``absorbed``)
when one strategy has taken over.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import GroupSplittingRule, ModelSpec
from .base import BatchOutput, Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState

_NAMES = ("group_size", "groups", "split", "benefit", "cost", "selection", "migration",
          "initial_cooperators")


@njit(cache=True)
def fitness(i, k, cooperator, b, c, w):  # type: ignore[no-untyped-def]
    """Fitness of a cooperator (or defector) in a group of k with i cooperators."""
    if cooperator:
        pay = -c if k == 1 else b * (i - 1) / (k - 1) - c
    else:
        pay = 0.0 if k == 1 else b * i / (k - 1)
    return 1.0 - w + w * pay


@njit(cache=True)
def _binomial(n, rng):  # type: ignore[no-untyped-def]
    x = 0
    for _ in range(n):
        if uniform(rng) < 0.5:
            x += 1
    return x


@njit(cache=True)
def event(coop, defe, n, q, b, c, w, lam, rng):  # type: ignore[no-untyped-def]
    """One reproductive event; returns 1 if a group split, else 0."""
    m = coop.shape[0]
    total = 0.0
    for g in range(m):
        k = coop[g] + defe[g]
        if coop[g]:
            total += coop[g] * fitness(coop[g], k, True, b, c, w)
        if defe[g]:
            total += defe[g] * fitness(coop[g], k, False, b, c, w)
    x = uniform(rng) * total
    acc = 0.0
    g_born = m - 1
    born_c = False
    for g in range(m):
        k = coop[g] + defe[g]
        if coop[g]:
            acc += coop[g] * fitness(coop[g], k, True, b, c, w)
            if acc > x:
                g_born = g
                born_c = True
                break
        if defe[g]:
            acc += defe[g] * fitness(coop[g], k, False, b, c, w)
            if acc > x:
                g_born = g
                born_c = False
                break
    if lam > 0.0 and m > 1 and uniform(rng) < lam:
        h = randint(rng, m - 1)
        g_born = h if h < g_born else h + 1
    if born_c:
        coop[g_born] += 1
    else:
        defe[g_born] += 1
    k = coop[g_born] + defe[g_born]
    if k <= n:
        return 0
    if m > 1 and uniform(rng) < q:
        while True:
            c1 = _binomial(coop[g_born], rng)
            d1 = _binomial(defe[g_born], rng)
            if 0 < c1 + d1 < k:
                break
        h = randint(rng, m - 1)
        gone = h if h < g_born else h + 1
        coop[gone] = coop[g_born] - c1
        defe[gone] = defe[g_born] - d1
        coop[g_born] = c1
        defe[g_born] = d1
        return 1
    if uniform(rng) * k < coop[g_born]:
        coop[g_born] -= 1
    else:
        defe[g_born] -= 1
    return 0


def start(m: int, n: int, cooperators: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """m groups of n; the cooperators fill the groups in order."""
    coop = np.zeros(m, np.int64)
    left = cooperators
    for g in range(m):
        coop[g] = min(n, left)
        left -= coop[g]
    return coop, n - coop


@njit(cache=True, parallel=True)
def _batch(seeds, coop0, defe0, n, q, b, c, w, lam, limit):  # type: ignore[no-untyped-def]
    n_real = seeds.shape[0]
    frac = np.zeros(n_real)
    steps = np.zeros(n_real, np.int64)
    splits = np.zeros(n_real, np.int64)
    ended = np.zeros(n_real, np.bool_)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        coop = coop0.copy()
        defe = defe0.copy()
        done = 0
        s = 0
        while done < limit:
            s += event(coop, defe, n, q, b, c, w, lam, rng)
            done += 1
            if coop.sum() == 0 or defe.sum() == 0:
                ended[r] = True
                break
        frac[r] = coop.sum() / (coop.sum() + defe.sum())
        steps[r] = done
        splits[r] = s
    return frac, steps, splits, ended


class GroupSplittingEngine(SteppedEngine):
    """Engine E1 for multilevel selection (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000_000
    time_label = "Step"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GroupSplittingRule)
        p = {f: float(params[getattr(rule, f)]) for f in _NAMES}
        for f in ("group_size", "groups", "initial_cooperators"):
            if p[f] != int(p[f]):
                raise ValueError(f"{spec.id}: {getattr(rule, f)} must be a whole number")
        if p["group_size"] < 2 or p["groups"] < 1:
            raise ValueError(f"{spec.id}: groups need at least 2 members and there must be a group")
        if not 1 <= p["initial_cooperators"] < p["group_size"] * p["groups"]:
            raise ValueError(f"{spec.id}: start with at least one cooperator and one defector")
        for f in ("split", "selection", "migration"):
            if not 0.0 <= p[f] <= 1.0:
                raise ValueError(f"{spec.id}: {getattr(rule, f)} must be between 0 and 1")
        if p["cost"] < 0 or p["benefit"] < 0:
            raise ValueError(f"{spec.id}: benefit and cost must not be negative")
        if not 1.0 - p["selection"] * (1.0 + p["cost"]) > 0.0:
            raise ValueError(f"{spec.id}: fitness 1 - w + w * payoff must stay positive, so "
                             "w (1 + c) must be below 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, GroupSplittingRule)
        p = {f: float(params[getattr(rule, f)]) for f in _NAMES}
        for f in ("group_size", "groups", "initial_cooperators"):
            p[f] = int(p[f])
        return p

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("cooperator fraction", "population", "cooperator groups", "defector groups",
                "mixed groups")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        k = state.compiled.data
        coop, defe = start(k["groups"], k["group_size"], k["initial_cooperators"])
        state.data.update(rng=seed_state(np.uint64(state.seed)), coop=coop, defe=defe, splits=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        c, e = d["coop"], d["defe"]
        pop = int(c.sum() + e.sum())
        return [c.sum() / pop, float(pop), float(np.sum(e == 0)), float(np.sum(c == 0)),
                float(np.sum((c > 0) & (e > 0)))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        k, d = state.compiled.data, state.data
        d["splits"] += int(event(d["coop"], d["defe"], k["group_size"], k["split"], k["benefit"], k["cost"],
                                 k["selection"], k["migration"], d["rng"]))
        state.time = float(state.step + 1)
        return "absorbed" if d["coop"].sum() == 0 or d["defe"].sum() == 0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        c = int(d["coop"].sum())
        pop = c + int(d["defe"].sum())
        return {"steps": int(state.step), "splits": int(d["splits"]), "cooperator_fraction": c / pop,
                "cooperators_fixed": int(c == pop), "defectors_fixed": int(c == 0)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1

    def run_batch(self, compiled: Compiled, init: InitSpec, seeds: NDArray[np.uint64], stop: StopSpec,
                  *, n_grid: int = 0, keep_series: bool = False,
                  keep_node_times: bool = False) -> BatchOutput:
        if keep_series or keep_node_times:
            raise ValueError(f"engine {self.code} ensembles return scalars only; "
                             "run single realisations for series")
        k = compiled.data
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if stop.max_time is not None:
            limit = min(limit, int(np.ceil(stop.max_time)))
        coop, defe = start(k["groups"], k["group_size"], k["initial_cooperators"])
        frac, steps, splits, ended = _batch(np.asarray(seeds, np.uint64), coop, defe, k["group_size"],
                                            k["split"], k["benefit"], k["cost"], k["selection"],
                                            k["migration"], limit)
        reason = np.where(ended, 0, 2).astype(np.int64)
        return BatchOutput(
            scalars={"steps": steps, "splits": splits, "cooperator_fraction": frac,
                     "cooperators_fixed": (frac == 1.0).astype(np.int64),
                     "defectors_fixed": (frac == 0.0).astype(np.int64)},
            stop_reason=reason)
