"""Engine E6, the growing tree model of discussion threads (Gomez, Kappen,
Litvak and Kaltenbrunner, World Wide Web 16 (2013) 645).

Executes :class:`~unde.spec.DiscussionThreadRule`.  A thread is its vector
of parents pi: the comment added at time t (node t + 1) replies to node
pi_t.  Node degrees start at 1 (Eq. 2: every node counts its own link, the
root included), novelty tau^(t - k + 1) is kept as an array multiplied by
tau each step, and the root carries the bias beta (Eq. 4).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import DiscussionThreadRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("alpha", "beta", "tau", "size", "threads")


def effective(form: str, alpha: float, beta: float, tau: float) -> tuple[float, float, float]:
    """Parameters after the constraint of the reduced model (Table 1)."""
    if form == "no_alpha":
        alpha = 0.0
    elif form == "no_tau":
        tau = 1.0
    elif form == "no_bias":
        beta = 0.0
    return alpha, beta, tau


def grow_thread(rng: np.random.Generator, size: int, alpha: float, beta: float,
                tau: float) -> NDArray[np.int64]:
    """Parents of nodes 2..size (1-based node ids, as in the source)."""
    parents = np.zeros(max(size - 1, 0), np.int64)
    if size < 2:
        return parents
    degree = np.zeros(size + 1)
    novelty = np.zeros(size + 1)
    parents[0] = 1                       # t = 1: the first comment replies to the root
    degree[1] = 1.0
    degree[2] = 1.0
    for t in range(2, size):
        # nodes 1..t exist; novelty of node k at time t is tau^(t - k + 1)
        novelty[1:t + 1] = tau ** (t - np.arange(1, t + 1) + 1)
        phi = alpha * degree[1:t + 1] + novelty[1:t + 1]
        phi[0] += beta
        k = 1 + int(np.searchsorted(np.cumsum(phi), rng.random() * phi.sum(), side="right"))
        k = min(k, t)
        parents[t - 1] = k
        degree[k] += 1.0
        degree[t + 1] = 1.0
    return parents


def normaliser(t: int, alpha: float, beta: float, tau: float) -> float:
    """Eq. 5: Z_t = 2 alpha (t - 1) + beta + tau (tau^t - 1)/(tau - 1)."""
    geo = float(t) if tau == 1.0 else tau * (tau ** t - 1) / (tau - 1)
    return 2 * alpha * (t - 1) + beta + geo


def depths(parents: NDArray[np.int64]) -> NDArray[np.int64]:
    """Depth of every node (root at 0)."""
    d = np.zeros(parents.size + 2, np.int64)
    for i, p in enumerate(parents):
        d[i + 2] = d[p] + 1
    return d[1:]


class DiscussionThreadEngine(SteppedEngine):
    """Engine E6 for the growing tree model of discussion threads (see the module docstring)."""

    code = "E6"
    default_max_steps = 1_000_000
    time_label = "Threads"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: DiscussionThreadRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DiscussionThreadRule)
        v = self._values(params, rule)
        for name in ("size", "threads"):
            if v[name] != int(v[name]) or v[name] < 1:
                raise ValueError(f"{spec.id}: {name} must be a positive whole number")
        if not 0.0 <= v["tau"] <= 1.0:
            raise ValueError(f"{spec.id}: tau must lie in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        v["alpha"], v["beta"], v["tau"] = effective(rule.form, v["alpha"], v["beta"], v["tau"])
        return v

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("share of comments replying to the root", "mean depth of a comment",
                "largest number of replies to one comment")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(rng=generator(state.seed), threads=[], row=[0.0, 0.0, 0.0])

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        pi = grow_thread(d["rng"], int(c["size"]), c["alpha"], c["beta"], c["tau"])
        d["threads"].append(pi)
        allp = np.concatenate(d["threads"])
        if allp.size:
            dep = np.concatenate([depths(x)[1:] for x in d["threads"]])
            most = max(int(np.bincount(x).max()) for x in d["threads"] if x.size)
            d["row"] = [float(np.mean(allp == 1)), float(dep.mean()), float(most)]
        state.time = float(state.step + 1)
        return "absorbed" if state.step + 1 >= int(c["threads"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        r = state.data["row"]
        return {"threads": len(state.data["threads"]), "root_share": r[0], "mean_depth": r[1],
                "largest_replies": r[2]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        th = state.data["threads"]
        return {"parents": np.concatenate(th) if th else np.zeros(0, np.int64),
                "thread": np.concatenate([np.full(x.size, i) for i, x in enumerate(th)])
                if th else np.zeros(0, np.int64)}
