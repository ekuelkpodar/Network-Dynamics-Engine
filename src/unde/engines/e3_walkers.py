"""Engine E3, walker loads: many independent random walkers on a network.

Executes :class:`~unde.spec.WalkerLoadRule` specs on an undirected, unweighted,
connected :class:`~unde.substrates.static.StaticGraph`, in discrete time.

W walkers each sit on a node.  At every step each of them moves to a neighbour
of its node chosen with equal probability, independently of all others (the
standard random walk, transition probability A_ij / K_i).  The *load* of a node
is the number of walkers on it.  In the long run a walker is on a node of
degree K with probability p = K / 2E, so the load is binomial with mean
W p and variance W p (1 - p).  A node has an *extreme event* at a step when its
load is above q = W p + m sqrt(W p (1 - p)).

The step is one function, :func:`move`, and the thresholds another,
:func:`thresholds`, so that tests can use them directly.  Time 0 is the start
configuration; events are counted from the first step on.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse.csgraph as csgraph
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, WalkerLoadRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]


def move(position: Ints, indptr: Ints, indices: NDArray[np.int32], degree: Ints,
         rng: np.random.Generator) -> Ints:
    """One step of every walker: each goes to a uniformly chosen neighbour."""
    pick = (rng.random(position.size) * degree[position]).astype(np.int64)
    np.minimum(pick, degree[position] - 1, out=pick)
    return np.asarray(indices[indptr[position] + pick], np.int64)


def thresholds(degree: Ints, walkers: int, m: float) -> tuple[Floats, Floats, Floats]:
    """Mean load, its standard deviation and the threshold q = mean + m sd of
    every node, for ``walkers`` walkers in the stationary state."""
    p = degree / float(degree.sum())
    mean = walkers * p
    sd = np.sqrt(walkers * p * (1.0 - p))
    return mean, sd, mean + m * sd


def n_walkers(per_link: float, n_links: int) -> int:
    """The number of walkers: ``per_link`` times the number of links, rounded."""
    return round(per_link * n_links)


class WalkerLoadEngine(SteppedEngine):
    """Engine E3 for many independent walkers (see the module docstring)."""

    code = "E3"
    #: a run has no end of its own; the source does not state the length of its runs
    default_max_steps = 1_000
    time_label = "Step"
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, WalkerLoadRule)
        if float(params[rule.walkers_per_link]) <= 0:
            raise ValueError(f"{spec.id}: the number of walkers per link must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, WalkerLoadRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        n = graph.n_nodes
        a = graph.to_scipy()
        if n < 2 or csgraph.connected_components(a, directed=False)[0] != 1:
            raise ValueError(f"{spec.id}: the network must be connected (and have at least two nodes)")
        if a.diagonal().any():
            raise ValueError(f"{spec.id}: the network must not have links from a node to itself")
        degree = np.asarray(graph.out_degree, np.int64)
        walkers = n_walkers(float(params[rule.walkers_per_link]), graph.n_edges)
        if walkers < 1:
            raise ValueError(f"{spec.id}: there must be at least one walker")
        mean, sd, q = thresholds(degree, walkers, float(params[rule.threshold]))
        return {"degree": degree, "walkers": walkers, "mean": mean, "sd": sd, "q": q,
                "start": str(params[rule.start]), "indptr": np.asarray(graph.indptr, np.int64),
                "indices": graph.indices}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, WalkerLoadRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "largest excess load (standard deviations)")

    def _load(self, state: SteppedState) -> None:
        c, d = state.compiled.data, state.data
        d["load"] = np.bincount(d["position"], minlength=c["degree"].size).astype(np.int64)
        state.codes = (d["load"] > c["q"]).astype(np.int8)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["degree"].size
        rng = generator(state.seed)
        if c["start"] == "stationary":
            position = rng.choice(n, size=c["walkers"], p=c["degree"] / c["degree"].sum())
        else:
            position = rng.integers(0, n, size=c["walkers"])
        state.data.update(rng=rng, position=np.asarray(position, np.int64),
                          events=np.zeros(n, np.int64), total=np.zeros(n, np.int64),
                          squares=np.zeros(n, np.float64), last=np.full(n, -1, np.int64),
                          gaps=np.zeros(n, np.int64), gap_sum=np.zeros(n, np.int64), peak=0)
        self._load(state)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        extreme = int(state.codes.sum())
        return [float(state.codes.size - extreme), float(extreme),
                float(np.max((d["load"] - c["mean"]) / c["sd"]))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["position"] = move(d["position"], c["indptr"], c["indices"], c["degree"], d["rng"])
        self._load(state)
        assert state.codes is not None
        load = d["load"]
        now = state.step + 1
        hit = np.flatnonzero(state.codes)
        d["events"][hit] += 1
        again = hit[d["last"][hit] >= 0]
        d["gaps"][again] += 1
        d["gap_sum"][again] += now - d["last"][again]
        d["last"][hit] = now
        d["total"] += load
        d["squares"] += load.astype(np.float64) ** 2
        d["peak"] = max(int(d["peak"]), int(load.max()))
        state.time = float(now)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = c["degree"].size
        steps = int(state.step)
        events = int(d["events"].sum())
        return {"n_nodes": n, "walkers": int(c["walkers"]), "steps": steps, "extreme_events": events,
                "extreme_event_rate": events / (n * steps) if steps else float("nan"),
                "nodes_with_an_event": int(np.count_nonzero(d["events"])),
                "largest_load": int(d["peak"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        steps = max(int(state.step), 1)
        mean = d["total"] / steps
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = np.where(d["gaps"] > 0, d["gap_sum"] / d["gaps"], np.nan)
        return {"final_state": state.codes.copy(), "final_load": d["load"].copy(),
                "extreme_event_count": d["events"].copy(),
                "extreme_event_share_of_steps": d["events"] / steps,
                "mean_load": mean, "load_variance": d["squares"] / steps - mean ** 2,
                "threshold": c["q"].copy(), "mean_recurrence_time": gap}
