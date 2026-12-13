"""Engine E6, outages that spread along a graph of influences.

Executes :class:`~unde.spec.InfluenceGraphRule`: the influence graph of
Hines, Dobson and Rezaei (Secs. II and III of the source).  The nodes of the
network are components that can go out of service (for the source,
transmission lines); a link from i to j carries the conditional probability
g[j|i] that j is the component that fails after i, given that one does.

One step is one generation.  Every component i that went out in the
generation before draws a number k of trials from a Poisson distribution
whose mean is that component's propagation rate (step 4 of the source's
procedure).  The source can be read in two ways as to what one trial does,
and the rule's ``trial`` field selects one.

``one-component``: a trial is one draw from g[.|i] and marks exactly one
component.  The numbers of marks of the different j are then multinomial
given k, and, k being Poisson with mean L, they are independent Poisson
numbers with means L g[j|i] (the splitting property of the Poisson
distribution).  So j is marked at least once with probability
1 - exp(-L g[j|i]), independently of the other components; the engine draws
these events directly, one uniform number per link, which is the same
process.

``every-component``: a trial tests each component j separately and marks it
with probability g[j|i].  Given k, the number of marks of j is binomial with
k trials, independently for different j, so j is marked at least once with
probability 1 - (1 - g[j|i])^k; the engine draws k and then that event, one
uniform number per link.  Different j are not independent once k is
averaged over, because they share k.

Both give every component the probability 1 - exp(-L g[j|i]) of being marked
(the source's Eq. 14); they differ in how many components one outage marks:
a Poisson number with mean L in the first (apart from repeats), a number
with the same mean and about twice the variance in the second.

A component goes out once: a mark on a component that is already out is
dropped.  The work of a generation is proportional to the number of links
out of the components that went out in the generation before, and every
component goes out at most once, so a run does at most one pass over the
links.

:func:`estimate_influence_graph` is the source's estimate of the propagation
rates and of the influences from recorded cascades (its Sec. II-A).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import InfluenceGraphRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

IN_SERVICE, OUT, NEWLY_OUT = 0, 1, 2


def influence_probabilities(graph: Any) -> NDArray[np.float64]:
    """g[j|i] for every stored link i -> j, in the order of ``graph.indices``:
    the link's weight divided by the total weight of the links out of i (all
    links out of i equal without weights)."""
    indptr = np.asarray(graph.indptr, np.int64)
    degree = np.diff(indptr)
    if graph.weights is None:
        return np.repeat(1.0 / np.maximum(degree, 1), degree)
    w = np.asarray(graph.weights, np.float64)
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("link weights (influence counts) must be finite and not negative")
    total = np.add.reduceat(w, indptr[:-1][degree > 0]) if w.size else np.empty(0)
    scale = np.zeros(degree.size)
    scale[degree > 0] = np.where(total > 0, 1.0 / np.where(total > 0, total, 1.0), 0.0)
    return w * np.repeat(scale, degree)


def per_node(values: Any, n: int, what: str) -> NDArray[np.float64]:
    """One value per node from one number or a list of ``n`` numbers."""
    arr = np.asarray(values, np.float64)
    if arr.ndim > 1 or (arr.ndim == 1 and arr.size not in (1, n)):
        raise ValueError(f"{what} needs one value or one value per node ({n}), got {arr.size}")
    return np.broadcast_to(arr.ravel() if arr.ndim else arr, (n,)).astype(np.float64)


def estimate_influence_graph(cascades: Sequence[Sequence[Sequence[int]]], n: int,
                             split: bool = True) -> dict[str, NDArray[np.float64]]:
    """Propagation rates and influence counts from recorded cascades (Sec. II-A
    of the source).

    ``cascades`` holds one entry per cascade; a cascade is its generations in
    order (generation 0 first), a generation the components (0 .. n-1) that
    went out in it.  With M the largest generation index in the data, the
    outages of generations 0 .. M-1 are parents.  For a parent i in generation
    m of cascade d, P_i grows by 1 and C_i by |Z_{m+1}| / |Z_m| (the source's
    Eqs. 4 and 5: the children of a generation are shared equally among its
    parents), and for every j in generation m+1 the counter of the link
    i -> j grows by 1 / |Z_m|.  The rate is C_i / P_i (not-a-number for a
    component that was never a parent).

    ``split`` keeps generation 0 apart from the later ones, as the source
    does for its large case; without it all generations are pooled, as in its
    6-bus case.  Returns ``lambda0`` and ``lambda1`` (equal when pooled), the
    counts ``parents0``, ``children0``, ``parents1``, ``children1`` and the
    n x n array ``counters`` (row i, column j: the link i -> j); the engine
    normalises link weights by row, so the counters can be used as weights.
    """
    parents = np.zeros((2, n))
    children = np.zeros((2, n))
    counters = np.zeros((n, n))
    data = [[np.asarray(g, np.int64).ravel() for g in cascade] for cascade in cascades]
    for cascade in data:
        for g in cascade:
            if g.size == 0 or g.min() < 0 or g.max() >= n or np.unique(g).size != g.size:
                raise ValueError("a generation is a non-empty list of distinct components 0 .. n-1")
    last = max((len(c) for c in data), default=1) - 1
    for cascade in data:
        for m, z in enumerate(cascade):
            if m >= last:
                break  # generation M has no observed next generation anywhere in the data
            nxt = cascade[m + 1] if m + 1 < len(cascade) else np.empty(0, np.int64)
            group = 1 if (split and m >= 1) else 0
            parents[group, z] += 1.0
            children[group, z] += nxt.size / z.size
            if nxt.size:
                counters[np.ix_(z, nxt)] += 1.0 / z.size
    if not split:
        parents[1], children[1] = parents[0], children[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = children / parents
    return {"lambda0": rates[0], "lambda1": rates[1], "parents0": parents[0], "children0": children[0],
            "parents1": parents[1], "children1": children[1], "counters": counters}


class InfluenceGraphEngine(SteppedEngine):
    """Engine E6 for :class:`~unde.spec.InfluenceGraphRule` (see the module docstring)."""

    code = "E6"
    default_max_steps = 10_000_000  # generations; a cascade has at most n_nodes of them
    time_label = "Generation"
    allow_directed = True
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, InfluenceGraphRule)
        for name in (rule.first, rule.later):
            arr = np.asarray(params[name], np.float64)
            if arr.ndim > 1 or not np.all(np.isfinite(arr)) or np.any(arr < 0):
                raise ValueError(f"{spec.id}: {name} is a mean number of outages and must be finite "
                                 "and not negative (one value, or one per node)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, InfluenceGraphRule)
        n = int(graph.n_nodes)
        try:
            first = per_node(params[rule.first], n, rule.first)
            later = per_node(params[rule.later], n, rule.later)
            g = influence_probabilities(graph)
        except ValueError as exc:
            raise ValueError(f"{spec.id}: {exc}") from None
        with np.errstate(divide="ignore"):
            log_miss = np.log1p(-np.minimum(g, 1.0))  # log(1 - g); -inf where g = 1
        return {"first": first, "later": later, "g": g, "log_miss": log_miss,
                "one": rule.trial == "one-component",
                "targets": np.asarray(graph.indices, np.int64),
                "indptr": np.asarray(graph.indptr, np.int64)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("in service", "out", "out in this generation")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("outages in this generation", "outages so far")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = int(state.compiled.graph.n_nodes)
        rng = generator(state.seed)
        start = choose_nodes(init, n, rng)
        codes = np.zeros(n, np.int8)
        codes[start] = NEWLY_OUT
        generation = np.full(n, -1, np.int64)
        generation[start] = 0
        state.codes = codes
        state.data.update(rng=rng, frontier=start, generation=generation, total=int(start.size),
                          initial=int(start.size), last=0)

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["frontier"].size), float(state.data["total"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        rng: np.random.Generator = d["rng"]
        frontier: NDArray[np.int64] = d["frontier"]
        rate = (c["first"] if state.step == 0 else c["later"])[frontier]
        codes[frontier] = OUT
        state.time = float(state.step + 1)
        if c["one"]:
            trials = rate
        else:
            trials = rng.poisson(rate).astype(np.float64)
        frontier, trials = frontier[trials > 0], trials[trials > 0]
        lo = c["indptr"][frontier]
        length = c["indptr"][frontier + 1] - lo
        total = int(length.sum())
        # positions, in the link arrays, of all links out of the parents, and each link's trials
        edge = np.repeat(lo - np.concatenate(([0], np.cumsum(length)[:-1])), length) + np.arange(total)
        k = np.repeat(trials, length)
        if c["one"]:
            marked = rng.random(total) < -np.expm1(-k * c["g"][edge])
        else:
            with np.errstate(invalid="ignore"):
                marked = rng.random(total) < -np.expm1(k * c["log_miss"][edge])
        new = np.unique(c["targets"][edge[marked]])
        new = new[codes[new] == IN_SERVICE]
        codes[new] = NEWLY_OUT
        d["frontier"] = new
        d["total"] += int(new.size)
        if new.size == 0:
            return "absorbed"
        d["generation"][new] = state.step + 1
        d["last"] = state.step + 1
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = int(state.compiled.graph.n_nodes)
        return {"cascade_size": int(d["total"]), "initial_outages": int(d["initial"]),
                "dependent_outages": int(d["total"] - d["initial"]),
                "last_generation": int(d["last"]), "share_out": d["total"] / n}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "generation": state.data["generation"].copy()}
