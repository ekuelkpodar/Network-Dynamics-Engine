"""Engine E6, the recursive incentive mechanism (Pickard, Pan, Rahwan,
Cebrian, Crane, Madan and Pentland, Science 334 (2011) 509).

Executes :class:`~unde.spec.RecursiveIncentiveRule`.  The recruitment
forest grows a generation at a time from the advertised roots.  When it
stops, the tasks (balloons) are placed: each is found by a uniformly random
recruit (the source's second assumption, P = 1/|R|), and the chain from
that person's root to them is paid by Eq. 1.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RecursiveIncentiveRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("roots", "branching", "exponent", "max_recruits", "tasks", "reward")
KMAX = 10_000


@lru_cache(maxsize=16)
def _pmf(exponent: float) -> tuple[NDArray[np.float64], float]:
    k = np.arange(1, KMAX + 1, dtype=np.float64)
    ccdf = k ** -exponent
    pmf = ccdf - np.append(ccdf[1:], 0.0)
    pmf /= pmf.sum()
    return pmf, float((k * pmf).sum())


def recruits(rng: np.random.Generator, n: int, branching: float, exponent: float) -> NDArray[np.int64]:
    """Number of people each of ``n`` recruits brings in."""
    pmf, mean = _pmf(exponent)
    q = min(branching / mean, 1.0)
    out = np.zeros(n, np.int64)
    yes = rng.random(n) < q
    out[yes] = 1 + rng.choice(KMAX, int(yes.sum()), p=pmf)
    return out


def chain(parent: NDArray[np.int64], node: int) -> list[int]:
    """The recruitment sequence S = <a_1, ..., a_r> from the root to ``node``."""
    out = [node]
    while parent[out[-1]] >= 0:
        out.append(int(parent[out[-1]]))
    return out[::-1]


def payments(parent: NDArray[np.int64], finders: list[int], reward: float) -> NDArray[np.float64]:
    """Eq. 2: rho_j = sum over the tasks whose chain holds j of v / 2^(r - k + 1)."""
    rho = np.zeros(parent.size)
    for f in finders:
        s = chain(parent, f)
        r = len(s)
        for k, a in enumerate(s, start=1):
            rho[a] += reward / 2.0 ** (r - k + 1)
    return rho


class RecursiveIncentiveEngine(SteppedEngine):
    """Engine E6 for the recursive incentive mechanism (see the module docstring)."""

    code = "E6"
    default_max_steps = 100_000
    time_label = "Recruitment generations"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: RecursiveIncentiveRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RecursiveIncentiveRule)
        v = self._values(params, rule)
        for name in ("roots", "max_recruits", "tasks"):
            if v[name] != int(v[name]) or v[name] < 1:
                raise ValueError(f"{spec.id}: {name} must be a positive whole number")
        if v["exponent"] <= 1.0:
            raise ValueError(f"{spec.id}: the exponent must exceed 1 so the mean is finite")
        if v["branching"] > _pmf(v["exponent"])[1]:
            raise ValueError(f"{spec.id}: branching above the mean of the recruiters' law")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("people recruited", "newly recruited", "trees still growing")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = int(c["roots"])
        state.data.update(rng=generator(state.seed), parent=list([-1] * n), tree=list(range(n)),
                          depth=[0] * n, frontier=np.arange(n), new=n, done=False)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        fr = d["frontier"]
        tree = np.asarray(d["tree"])
        return [float(len(d["parent"])), float(d["new"]),
                float(np.unique(tree[fr]).size) if fr.size else 0.0]

    def _finish(self, state: SteppedState) -> None:
        c, d = state.compiled.data, state.data
        parent = np.asarray(d["parent"], np.int64)
        finders = [int(x) for x in d["rng"].integers(0, parent.size, int(c["tasks"]))]
        rho = payments(parent, finders, c["reward"])
        d.update(parent_arr=parent, finders=finders, rho=rho, done=True)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        fr = d["frontier"]
        room = int(c["max_recruits"]) - len(d["parent"])
        kids = recruits(d["rng"], fr.size, c["branching"], c["exponent"])
        if kids.sum() > room:
            kids = np.zeros_like(kids) if room <= 0 else kids
            cum = np.cumsum(kids)
            kids = np.where(cum <= room, kids, np.maximum(room - (cum - kids), 0))
        who = np.repeat(fr, kids)
        start = len(d["parent"])
        d["parent"].extend(who.tolist())
        d["tree"].extend([d["tree"][w] for w in who])
        d["depth"].extend([d["depth"][w] + 1 for w in who])
        d["frontier"] = np.arange(start, start + who.size)
        d["new"] = int(who.size)
        state.time = float(state.step + 1)
        if who.size == 0 or len(d["parent"]) >= int(c["max_recruits"]):
            self._finish(state)
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        parent = np.asarray(d["parent"], np.int64)
        n = parent.size
        tree = np.asarray(d["tree"])
        size = np.bincount(tree)
        children = np.bincount(parent[parent >= 0], minlength=n)
        multi = size[tree] > 1
        out = {"recruited": n, "trees": int(size.size), "largest_tree": int(size.max()),
               "deepest_tree": int(max(d["depth"])), "branching_all": float(children.mean()),
               "branching_multi": float(children[multi].mean()) if multi.any() else 0.0,
               "attrition_multi": float(np.mean(children[multi] == 0)) if multi.any() else 0.0}
        if d["done"]:
            budget = c["tasks"] * c["reward"]
            out.update(paid=float(d["rho"].sum()), budget=budget,
                       surplus=float(budget - d["rho"].sum()))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        out = {"parent": np.asarray(d["parent"], np.int64), "tree": np.asarray(d["tree"], np.int64)}
        if d["done"]:
            out["finders"] = np.asarray(d["finders"], np.int64)
            out["payment"] = d["rho"]
        return out
