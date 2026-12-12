"""Influence maximization: greedy seed selection under submodularity.

Source: Kempe, Kleinberg, Tardos, "Maximizing the spread of influence through
a social network", KDD 2003 (doi:10.1145/956750.956769; author copy
https://www.cs.cornell.edu/home/kleinber/kdd03-inf.pdf, read in full).

The problem (Sec. 1): choose k nodes to activate so that the expected number
of nodes active at the end of the process, sigma(A), is as large as possible.
For the Independent Cascade and Linear Threshold models sigma is monotone and
submodular (Theorems 2.2 and 2.5), so the hill-climbing algorithm of Theorem
2.1 (start with the empty set; repeatedly add the node with the largest
marginal gain) reaches at least (1 - 1/e) of the optimum when sigma is
evaluated exactly, and (1 - 1/e - eps) when it is estimated (Sec. 2).

How sigma is estimated here.  The paper estimates sigma(A) by simulating the
process 10000 times for each set, with fresh random numbers every time
(Sec. 3).  This module instead draws one fixed sample of "live-edge" graphs
and evaluates every candidate set on that same sample (common random
numbers), so that results are reproducible and differences between candidate
sets are not blurred by independent noise.  A live-edge graph is the paper's
own equivalent description of one realisation of the process:

* Independent Cascade (Claim 2.3): every edge is live independently with its
  probability; the final active set is the set of nodes reachable from the
  seeds along live edges;
* Linear Threshold (Claim 2.6): every node picks at most one incoming edge,
  edge (u, v) with probability equal to its weight b(u, v) and none with the
  remaining probability; reachability as above.

The average over a fixed sample is itself monotone and submodular (it is an
average of the reachability functions the paper shows to be submodular in the
proofs of Theorems 2.2 and 2.5), which has two consequences used below:
greedy selection on the sample is within (1 - 1/e) of the best set *for that
sample*, and lazy re-evaluation of marginal gains (a speed-up that is not in
this paper) selects exactly the same nodes as the plain algorithm.

The spread of the selected set measured on the sample that selected it is
biased upwards (the set was chosen because it did well on that sample), so
the result also reports the spread on a second, independent sample together
with its standard error.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from .. import models
from ..engines import ENGINES
from ..engines.rng import derive_seeds, seed_state, uniform
from ..substrates.static import StaticGraph

#: the two models of the source paper; other activation models (e.g. fixed
#: thresholds) are not submodular and are refused
_SUPPORTED = {"PM-015": "ic", "PM-019": "lt"}

#: how many stale candidates the lazy algorithm re-evaluates per parallel batch
_LAZY_BATCH = 32


# -- kernels ---------------------------------------------------------------
@njit(cache=True, parallel=True)
def _sample_ic(seeds, indptr, indices, weights, p_uniform, use_w):  # type: ignore[no-untyped-def]
    """Live-edge graphs for Independent Cascade: (R, n + 1) row pointers and edges."""
    n_real = seeds.shape[0]
    n = indptr.shape[0] - 1
    counts = np.zeros((n_real, n + 1), np.int64)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        for u in range(n):
            c = 0
            for j in range(indptr[u], indptr[u + 1]):
                p = weights[j] if use_w else p_uniform
                if uniform(rng) < p:
                    c += 1
            counts[r, u + 1] = c
    ptr = np.zeros((n_real, n + 1), np.int64)
    total = 0
    for r in range(n_real):
        for u in range(n + 1):
            total += counts[r, u]
            ptr[r, u] = total
    out = np.empty(total, np.int32)
    for r in prange(n_real):
        rng = seed_state(seeds[r])  # the same stream as in the counting pass
        k = ptr[r, 0]
        for u in range(n):
            for j in range(indptr[u], indptr[u + 1]):
                p = weights[j] if use_w else p_uniform
                if uniform(rng) < p:
                    out[k] = indices[j]
                    k += 1
    return ptr, out


@njit(cache=True, parallel=True)
def _sample_lt(seeds, in_indptr, in_indices, in_weights, inverse_degree):  # type: ignore[no-untyped-def]
    """Live-edge graphs for Linear Threshold: each node keeps at most one in-edge."""
    n_real = seeds.shape[0]
    n = in_indptr.shape[0] - 1
    parent = np.full((n_real, n), -1, np.int32)
    counts = np.zeros((n_real, n + 1), np.int64)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        for v in range(n):
            lo, hi = in_indptr[v], in_indptr[v + 1]
            if hi == lo:
                continue
            x = uniform(rng)
            if inverse_degree:
                j = int(x * (hi - lo))
                if j < hi - lo:
                    parent[r, v] = in_indices[lo + j]
            else:
                acc = 0.0
                for j in range(lo, hi):
                    acc += in_weights[j]
                    if x < acc:
                        parent[r, v] = in_indices[j]
                        break
        for v in range(n):
            if parent[r, v] >= 0:
                counts[r, parent[r, v] + 1] += 1
    ptr = np.zeros((n_real, n + 1), np.int64)
    total = 0
    for r in range(n_real):
        for u in range(n + 1):
            total += counts[r, u]
            ptr[r, u] = total
    out = np.empty(total, np.int32)
    for r in prange(n_real):
        fill = ptr[r, :n].copy()
        for v in range(n):
            u = parent[r, v]
            if u >= 0:
                out[fill[u]] = v
                fill[u] += 1
    return ptr, out


@njit(cache=True, parallel=True)
def _gains(ptr, out, reached, candidates):  # type: ignore[no-untyped-def]
    """For each candidate, the number of (realisation, node) pairs it would newly reach."""
    n_real, n1 = ptr.shape
    n = n1 - 1
    gains = np.zeros(candidates.shape[0], np.int64)
    for c in prange(candidates.shape[0]):
        v = candidates[c]
        mark = np.full(n, -1, np.int64)
        stack = np.empty(n, np.int64)
        g = 0
        for r in range(n_real):
            if reached[r, v]:
                continue
            mark[v] = r
            stack[0] = v
            top = 1
            while top > 0:
                top -= 1
                u = stack[top]
                g += 1
                for j in range(ptr[r, u], ptr[r, u + 1]):
                    w = out[j]
                    if mark[w] != r and not reached[r, w]:
                        mark[w] = r
                        stack[top] = w
                        top += 1
        gains[c] = g
    return gains


@njit(cache=True, parallel=True)
def _add(ptr, out, reached, v, sizes):  # type: ignore[no-untyped-def]
    """Add seed ``v``: mark what it reaches in every realisation and update ``sizes``."""
    n_real, n1 = ptr.shape
    n = n1 - 1
    for r in prange(n_real):
        if reached[r, v]:
            continue
        stack = np.empty(n, np.int64)
        reached[r, v] = True
        stack[0] = v
        top = 1
        g = 0
        while top > 0:
            top -= 1
            u = stack[top]
            g += 1
            for j in range(ptr[r, u], ptr[r, u + 1]):
                w = out[j]
                if not reached[r, w]:
                    reached[r, w] = True
                    stack[top] = w
                    top += 1
        sizes[r] += g


@njit(cache=True, parallel=True)
def _sizes(ptr, out, seeds):  # type: ignore[no-untyped-def]
    """Number of nodes reachable from ``seeds`` in every realisation."""
    n_real, n1 = ptr.shape
    n = n1 - 1
    sizes = np.zeros(n_real, np.int64)
    for r in prange(n_real):
        seen = np.zeros(n, np.bool_)
        stack = np.empty(n, np.int64)
        top = 0
        for i in range(seeds.shape[0]):
            if not seen[seeds[i]]:
                seen[seeds[i]] = True
                stack[top] = seeds[i]
                top += 1
        g = 0
        while top > 0:
            top -= 1
            u = stack[top]
            g += 1
            for j in range(ptr[r, u], ptr[r, u + 1]):
                w = out[j]
                if not seen[w]:
                    seen[w] = True
                    stack[top] = w
                    top += 1
        sizes[r] = g
    return sizes


# -- public objects ----------------------------------------------------------
@dataclass(frozen=True)
class SpreadEstimate:
    """Estimated expected number of active nodes for one seed set."""

    mean: float
    standard_error: float  #: sample standard deviation / sqrt(n_realisations)
    n_realisations: int


class SpreadSample:
    """A fixed sample of live-edge graphs of an Independent Cascade or Linear
    Threshold model, on which any number of seed sets can be compared.

    ``model`` is "Independent Cascade" or "Linear Threshold" (or the registry
    IDs PM-015, PM-019); the model parameters are those of the library models
    and are resolved in the same way as by :func:`unde.simulate`.
    Realisation ``r`` uses the same derived seed as member ``first + r`` of
    ``unde.ensemble(model, graph, seed=seed)``, though not the same random
    numbers in the same roles: the two agree in distribution, not run by run.

    Memory: 8 * n_realisations * (n_nodes + 1) bytes of row pointers, one byte
    per (realisation, node) while seed sets are evaluated, plus 4 bytes per
    live edge.
    """

    def __init__(
        self, model: str, graph: StaticGraph, params: dict[str, Any] | None = None, *,
        n_realisations: int, seed: int = 0, first: int = 0, **param_kwargs: Any,
    ) -> None:
        spec = models.get(model)
        if spec.id not in _SUPPORTED:
            raise ValueError(
                f"{spec.id} {spec.name}: influence maximization is implemented for Independent "
                "Cascade and Linear Threshold only (the models for which the source proves "
                "submodularity)")
        if graph.kind != "static":
            raise ValueError("influence maximization needs a static graph")
        if n_realisations < 2:
            raise ValueError("n_realisations must be at least 2 (a standard error is reported)")
        given = dict(params or {})
        overlap = set(given) & set(param_kwargs)
        if overlap:
            raise ValueError(f"parameter(s) given twice: {sorted(overlap)}")
        given.update(param_kwargs)
        resolved = spec.resolve_params(given)
        # the engine's own compile step validates the graph against the parameters
        data = ENGINES[spec.engine].compile(spec, graph, resolved).data
        seeds = derive_seeds(seed, first + n_realisations)[first:]
        none = np.empty(0, np.float64)
        if _SUPPORTED[spec.id] == "ic":
            ptr, out = _sample_ic(seeds, graph.indptr, graph.indices, data["weights"],
                                  float(data["p_uniform"]), bool(data["use_w"]))
        else:
            inverse = data["mech"] == 1
            in_w = none if inverse or graph.in_weights is None else graph.in_weights
            ptr, out = _sample_lt(seeds, graph.in_indptr, graph.in_indices, in_w, inverse)
        self.model = spec.id
        self.params = resolved
        self.graph = graph
        self.seed = seed
        self.n_realisations = n_realisations
        self._ptr: NDArray[np.int64] = ptr
        self._out: NDArray[np.int32] = out

    def _check(self, nodes: Any) -> NDArray[np.int64]:
        arr = np.asarray(nodes, np.int64).ravel()
        if arr.size and (arr.min() < 0 or arr.max() >= self.graph.n_nodes):
            raise ValueError("seed node outside [0, n_nodes)")
        return arr

    def sizes(self, seeds: Any) -> NDArray[np.int64]:
        """Number of active nodes in each realisation when ``seeds`` are activated."""
        return np.asarray(_sizes(self._ptr, self._out, self._check(seeds)), np.int64)

    def spread(self, seeds: Any) -> SpreadEstimate:
        """Mean number of active nodes over the sample, with its standard error."""
        return _estimate(self.sizes(seeds))


def _estimate(sizes: NDArray[np.int64]) -> SpreadEstimate:
    return SpreadEstimate(float(sizes.mean()), float(sizes.std(ddof=1) / np.sqrt(sizes.size)),
                          int(sizes.size))


@dataclass(frozen=True)
class InfluenceResult:
    """Outcome of :func:`influence_maximization`.

    ``seeds`` are in the order chosen, so the first j of them are the greedy
    answer for a budget of j.  ``marginal_gains`` and ``selection_spread`` are
    measured on the sample used to choose the seeds and are therefore biased
    upwards; ``spread`` (one entry per budget 1..k) is measured on an
    independent sample and is the figure to quote.
    """

    model: str
    seeds: tuple[int, ...]
    marginal_gains: tuple[float, ...]
    selection_spread: float
    spread: tuple[SpreadEstimate, ...]
    n_realisations: int
    n_gain_evaluations: int  #: marginal gains computed (plain greedy: about k * n_nodes)
    lazy: bool
    seed: int

    @property
    def expected_spread(self) -> float:
        """Estimated expected spread of the full seed set (independent sample)."""
        return self.spread[-1].mean

    @property
    def standard_error(self) -> float:
        """Standard error of :attr:`expected_spread`."""
        return self.spread[-1].standard_error


def _greedy(sample: SpreadSample, k: int, lazy: bool) -> tuple[list[int], list[int], int]:
    """Greedy selection on a sample.  Returns seeds, integer total gains, evaluations.

    Ties in the marginal gain go to the node with the lowest index.  Gains are
    integer counts summed over realisations, so comparisons are exact.
    """
    n = sample.graph.n_nodes
    ptr, out = sample._ptr, sample._out
    reached = np.zeros((sample.n_realisations, n), np.bool_)
    sizes = np.zeros(sample.n_realisations, np.int64)
    chosen: list[int] = []
    gains_out: list[int] = []
    everyone = np.arange(n, dtype=np.int64)
    gains = _gains(ptr, out, reached, everyone)
    evaluations = n
    if not lazy:
        selected = np.zeros(n, np.bool_)
        for i in range(k):
            if i > 0:
                cand = everyone[~selected]
                gains = np.full(n, -1, np.int64)
                gains[cand] = _gains(ptr, out, reached, cand)
                evaluations += cand.size
            v = int(np.argmax(gains))  # first maximum: lowest index among ties
            selected[v] = True
            chosen.append(v)
            gains_out.append(int(gains[v]))
            _add(ptr, out, reached, v, sizes)
        return chosen, gains_out, evaluations
    # Lazy evaluation.  By submodularity a gain computed for a smaller seed set
    # is an upper bound on the gain for the current one.  Heap entries are
    # (-gain, node, round in which the gain was computed); the heap order
    # (largest gain, then lowest node) is the plain algorithm's selection rule,
    # so an up-to-date entry at the top is exactly the plain algorithm's choice.
    heap = [(-int(gains[v]), v, 0) for v in range(n)]
    heapq.heapify(heap)
    for i in range(k):
        while heap[0][2] != i:
            stale: list[int] = []
            fresh: list[tuple[int, int, int]] = []
            while heap and len(stale) < _LAZY_BATCH:
                entry = heapq.heappop(heap)
                if entry[2] == i:
                    fresh.append(entry)
                else:
                    stale.append(entry[1])
            new = _gains(ptr, out, reached, np.asarray(stale, np.int64))
            evaluations += len(stale)
            for entry in fresh:
                heapq.heappush(heap, entry)
            for v, g in zip(stale, new, strict=True):
                heapq.heappush(heap, (-int(g), v, i))
        neg, v, _ = heapq.heappop(heap)
        chosen.append(v)
        gains_out.append(-neg)
        _add(ptr, out, reached, v, sizes)
    return chosen, gains_out, evaluations


def influence_maximization(
    model: str,
    graph: StaticGraph,
    k: int,
    params: dict[str, Any] | None = None,
    *,
    n_realisations: int,
    n_evaluation: int | None = None,
    seed: int = 0,
    lazy: bool = True,
    **param_kwargs: Any,
) -> InfluenceResult:
    """Choose ``k`` seed nodes by the greedy algorithm of Kempe et al. (2003).

    ``model`` is "Independent Cascade" or "Linear Threshold"; ``params`` (or
    keyword arguments) are that model's parameters, exactly as for
    :func:`unde.simulate`.

    ``n_realisations`` is the number of sampled realisations on which marginal
    gains are compared.  It has no default: the source used 10000 simulations
    per set on a 10748-node graph (Sec. 3), and the right number depends on
    the graph and on the memory available (see :class:`SpreadSample`).
    ``n_evaluation`` realisations, independent of the first sample, are then
    used to estimate the spread of the chosen sets; by default the same
    number (chosen here so that the reported standard error reflects the
    precision of the selection).

    ``lazy=True`` skips marginal-gain evaluations that cannot change the
    choice; it returns the same seeds as ``lazy=False`` (checked in the
    tests) and is only a speed-up.  Ties go to the lowest node index (the
    source does not say how ties are broken).
    """
    if not 1 <= k <= graph.n_nodes:
        raise ValueError("k must be between 1 and the number of nodes")
    sample = SpreadSample(model, graph, params, n_realisations=n_realisations, seed=seed,
                          **param_kwargs)
    chosen, gains, evaluations = _greedy(sample, k, lazy)
    n_eval = n_realisations if n_evaluation is None else n_evaluation
    del sample._ptr, sample._out  # free the selection sample before drawing the second one
    check = SpreadSample(model, graph, params, n_realisations=n_eval, seed=seed,
                         first=n_realisations, **param_kwargs)
    reached = np.zeros((n_eval, graph.n_nodes), np.bool_)
    sizes = np.zeros(n_eval, np.int64)
    curve = []
    for v in chosen:
        _add(check._ptr, check._out, reached, v, sizes)
        curve.append(_estimate(sizes))
    return InfluenceResult(
        model=sample.model, seeds=tuple(chosen),
        marginal_gains=tuple(g / n_realisations for g in gains),
        selection_spread=sum(gains) / n_realisations, spread=tuple(curve),
        n_realisations=n_realisations, n_gain_evaluations=evaluations, lazy=lazy, seed=seed,
    )


def heuristic_seeds(
    graph: StaticGraph, k: int, method: Literal["degree", "random"], *, seed: int = 0,
) -> tuple[int, ...]:
    """The baselines the source compares the greedy algorithm with (Sec. 3).

    "degree": nodes in order of decreasing (out-)degree, ties to the lowest
    index; "random": ``k`` distinct nodes uniformly at random.  The source's
    third baseline, distance centrality, is not implemented.
    """
    if not 1 <= k <= graph.n_nodes:
        raise ValueError("k must be between 1 and the number of nodes")
    if method == "degree":
        order = np.argsort(-graph.out_degree, kind="stable")
        return tuple(int(v) for v in order[:k])
    if method == "random":
        rng = np.random.default_rng(seed)
        return tuple(int(v) for v in rng.choice(graph.n_nodes, size=k, replace=False))
    raise ValueError("method must be 'degree' or 'random'")
