"""Engine E11, networks of LRU caches and the a-NET approximation (E. J.
Rosensweig, J. Kurose and D. Towsley, 'Approximate models for general cache
networks', IEEE INFOCOM 2010, read as the submitted text of August 2009).

Executes :class:`~unde.spec.CacheNetworkRule`.  Every node of the graph is
a cache holding up to ``cache_size`` of ``files`` equally sized files,
managed by LRU.  Each file lives permanently at one of ``sources`` content
sources, each attached to one node (``placement`` "random" or the first
nodes), files assigned to sources at random.  Requests arrive at every node
as equal Poisson streams with Zipf popularity of exponent ``zipf``.  A
request that misses at a cache is forwarded one hop along a shortest path
to its file's source (ties broken at random once, at the start), and to the
source itself from the node it is attached to; the file then travels back
and is cached at every node on the way (Section II.A).

a-NET (Section II.B) approximates the steady state by solving, at every
node v and file i,

    r_iv = lambda_iv + sum over neighbours v' forwarding i to v of m_iv'   (3)
    p_iv = r_iv / sum_j r_jv                                             (4)
    q_v  = contents(p_v, |v|)                                            (5)
    m_iv = r_iv (1 - q_iv)                                               (6)

iteratively from m = 0 until the mean square change of the rates is below
``tolerance``; one engine step is one iteration.  ``contents`` is a
single-cache approximation of an LRU cache under independent references.
The paper uses a-LRU of Dan and Towsley (SIGMETRICS 1990), a different
text not read here; it notes that a-NET works with any such approximation,
and the one used here is the characteristic-time approximation
q_i = 1 - exp(-p_i T), with T set so that sum_i q_i = |v| (``sca``
"characteristic_time"), or the exact LRU stationary hit probabilities of a
single cache (``sca`` "exact", small caches only).

When the approximation has converged, the network itself is simulated
(``requests`` requests after ``warmup`` discarded ones), and the miss
probability ratio MPR = simulated / predicted miss probability is reported
per cache, with the hops per request.
"""

from __future__ import annotations

from collections import deque
from itertools import permutations
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.optimize import brentq

from ..run.config import InitSpec, StopSpec
from ..spec import CacheNetworkRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("files", "cache_size", "zipf", "sources", "requests", "warmup", "tolerance")


def zipf_popularity(n_files: int, s: float) -> NDArray[np.float64]:
    """p_i proportional to 1 / i^s, i = 1..N (most popular first)."""
    w = 1.0 / np.arange(1, n_files + 1) ** s
    return w / w.sum()


def characteristic_time(p: NDArray[np.float64], size: int) -> NDArray[np.float64]:
    """Probability of each file being in an LRU cache of ``size`` under IRM with request
    probabilities p: 1 - exp(-p_i T) with sum = size."""
    pos = p > 0
    if size <= 0:
        return np.zeros_like(p)
    if pos.sum() <= size:
        return pos.astype(np.float64)
    pp = p[pos]

    def excess(t: float) -> float:
        return float(np.sum(-np.expm1(-pp * t)) - size)

    hi = 1.0
    while excess(hi) < 0:
        hi *= 2
    t = brentq(excess, 0.0, hi, xtol=1e-12 * hi, rtol=1e-14)
    out = np.zeros_like(p)
    out[pos] = -np.expm1(-pp * t)
    return out


def exact_lru(p: NDArray[np.float64], size: int) -> NDArray[np.float64]:
    """Exact stationary probability of each file being in an LRU cache under IRM (King's
    formula, summing over ordered cache contents; tiny cases only)."""
    n = p.size
    if size >= n:
        return (p > 0).astype(np.float64)
    q = np.zeros(n)
    for seq in permutations(range(n), size):
        pr, rest = 1.0, 1.0
        for i in seq:
            if rest <= 0:
                pr = 0.0
                break
            pr *= p[i] / rest
            rest -= p[i]
        for i in seq:
            q[i] += pr
    return q


def routes(adj: list[list[int]], source_nodes: NDArray[np.int64], seed: int) -> NDArray[np.int64]:
    """next_hop[v, s]: the next node from v on the shortest path to source s's node, chosen at
    random among ties once (-1 at the source's own node, where the source is next)."""
    n = len(adj)
    rng = generator(seed)
    nxt = np.full((n, source_nodes.size), -2, dtype=np.int64)
    for k, root in enumerate(source_nodes.tolist()):
        dist = [-1] * n
        dist[root] = 0
        q = deque([root])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if dist[w] < 0:
                    dist[w] = dist[u] + 1
                    q.append(w)
        for v in range(n):
            if v == root:
                nxt[v, k] = -1
            elif dist[v] > 0:
                cands = [w for w in adj[v] if dist[w] == dist[v] - 1]
                nxt[v, k] = cands[int(rng.integers(len(cands)))]
    if np.any(nxt == -2):
        raise ValueError("every node must be connected to every content source")
    return nxt


def anet_iteration(m: NDArray[np.float64], lam: NDArray[np.float64], nxt_file: NDArray[np.int64],
                   size: int, sca: str) -> tuple[NDArray[np.float64], NDArray[np.float64],
                                                 NDArray[np.float64]]:
    """One pass of Eqs. (3)-(6) for all caches.  m, lam: (nodes, files); nxt_file[v, i]: next
    hop of file i's requests from v (-1: the source).  Returns r, q and the new m."""
    n, _nf = m.shape
    r = lam.copy()
    for v in range(n):
        fwd = nxt_file[v] >= 0
        np.add.at(r, (nxt_file[v][fwd], np.nonzero(fwd)[0]), m[v][fwd])
    q = np.zeros_like(r)
    contents = exact_lru if sca == "exact" else characteristic_time
    for v in range(n):
        tot = r[v].sum()
        q[v] = contents(r[v] / tot, size) if tot > 0 else 0.0
    return r, q, r * (1 - q)


@njit(cache=True)
def simulate_network(nxt_file, size, popularity_cdf, n_requests, warmup, seed):  # type: ignore[no-untyped-def]
    """Request-by-request simulation of the LRU cache network.

    Returns per node: requests arriving (exogenous and forwarded), misses, and per file:
    hops, and the per-node per-file arrival counts (for the incoming distributions)."""
    np.random.seed(seed)  # noqa: NPY002  (numba's generator)
    n, nf = nxt_file.shape
    stamp = np.full((n, nf), -1, dtype=np.int64)     # last use time, -1: not cached
    members = np.full((n, size), -1, dtype=np.int64)
    count = np.zeros(n, dtype=np.int64)
    arrivals = np.zeros(n, dtype=np.int64)
    misses = np.zeros(n, dtype=np.int64)
    file_hops = np.zeros(nf, dtype=np.int64)
    file_reqs = np.zeros(nf, dtype=np.int64)
    incoming = np.zeros((n, nf), dtype=np.int64)
    path = np.empty(n + 1, dtype=np.int64)
    clock = 0
    for k in range(warmup + n_requests):
        rec = k >= warmup
        v = np.random.randint(n)  # noqa: NPY002  (numba's generator)
        f = np.searchsorted(popularity_cdf, np.random.random(), side="right")  # noqa: NPY002  (numba's generator)
        if f >= nf:
            f = nf - 1
        length = 0
        hops = 0
        while True:
            clock += 1
            if rec:
                arrivals[v] += 1
                incoming[v, f] += 1
            if stamp[v, f] >= 0:
                stamp[v, f] = clock
                break
            if rec:
                misses[v] += 1
            path[length] = v
            length += 1
            hops += 1
            w = nxt_file[v, f]
            if w < 0:
                break
            v = w
        # the file comes back along the path and is cached at every node on it
        for t in range(length - 1, -1, -1):
            u = path[t]
            clock += 1
            if count[u] < size:
                members[u, count[u]] = f
                count[u] += 1
            else:
                old_j = 0
                old_t = stamp[u, members[u, 0]]
                for j in range(1, size):
                    tj = stamp[u, members[u, j]]
                    if tj < old_t:
                        old_t = tj
                        old_j = j
                stamp[u, members[u, old_j]] = -1
                members[u, old_j] = f
            stamp[u, f] = clock
        if rec:
            file_hops[f] += hops
            file_reqs[f] += 1
    return arrivals, misses, file_hops, file_reqs, incoming


@njit(cache=True)
def simulate_single_irm(p_cdf, size, n_requests, warmup, seed):  # type: ignore[no-untyped-def]
    """An isolated LRU cache fed an IRM stream with the given cdf: hits per file and requests
    per file (the pseudo-simulation SIM-IRM of Section III)."""
    np.random.seed(seed)  # noqa: NPY002  (numba's generator)
    nf = p_cdf.size
    stamp = np.full(nf, -1, dtype=np.int64)
    members = np.full(size, -1, dtype=np.int64)
    count = 0
    hits = np.zeros(nf, dtype=np.int64)
    reqs = np.zeros(nf, dtype=np.int64)
    for k in range(warmup + n_requests):
        f = np.searchsorted(p_cdf, np.random.random(), side="right")  # noqa: NPY002  (numba's generator)
        if f >= nf:
            f = nf - 1
        if k >= warmup:
            reqs[f] += 1
        if stamp[f] >= 0:
            if k >= warmup:
                hits[f] += 1
        elif count < size:
            members[count] = f
            count += 1
        else:
            old_j = 0
            for j in range(1, size):
                if stamp[members[j]] < stamp[members[old_j]]:
                    old_j = j
            stamp[members[old_j]] = -1
            members[old_j] = f
        stamp[f] = k
    return hits, reqs


class CacheNetworkEngine(SteppedEngine):
    """Engine E11 for LRU cache networks and a-NET (see the module docstring)."""

    code = "E11"
    default_max_steps = 100_000
    time_label = "Iterations"
    substrate_kinds = ("static",)

    def _values(self, params: dict[str, Any], rule: CacheNetworkRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CacheNetworkRule)
        v = self._values(params, rule)
        for name in ("files", "cache_size", "sources", "requests", "warmup"):
            if v[name] != int(v[name]) or v[name] < 0:
                raise ValueError(f"{spec.id}: {name} must be a non-negative whole number")
        if v["files"] < 1 or v["sources"] < 1 or v["cache_size"] < 1:
            raise ValueError(f"{spec.id}: there must be files, sources and room in the caches")
        if v["tolerance"] <= 0:
            raise ValueError(f"{spec.id}: the tolerance must be positive")
        if rule.sca == "exact" and (v["files"] > 9 or v["cache_size"] > 4):
            raise ValueError(f"{spec.id}: the exact single-cache model is for at most 9 files "
                             "and caches of at most 4")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        n = graph.n_nodes
        if int(v["sources"]) > n:
            raise ValueError(f"{spec.id}: more sources than nodes")
        adj = [graph.indices[graph.indptr[u]:graph.indptr[u + 1]].tolist() for u in range(n)]
        return {"v": v, "n": n, "adj": adj, "nf": int(v["files"]), "size": int(v["cache_size"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("mean square change", "mean predicted miss probability", "predicted hops per request")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, rule = state.compiled.data, state.compiled.rule
        rng = generator(state.seed)
        n, nf = c["n"], c["nf"]
        ns = int(c["v"]["sources"])
        nodes = (np.arange(ns) if rule.placement == "first"
                 else rng.choice(n, size=ns, replace=False)).astype(np.int64)
        owner = rng.integers(0, ns, size=nf)
        nxt = routes(c["adj"], nodes, int(rng.integers(1 << 31)))
        nxt_file = nxt[:, owner]                      # (nodes, files)
        pop = zipf_popularity(nf, c["v"]["zipf"])
        lam = np.repeat(pop[None, :], n, axis=0)      # every node: rate 1, Zipf popularity
        state.data.update(nodes=nodes, owner=owner, nxt_file=nxt_file, pop=pop, lam=lam,
                          m=np.zeros((n, nf)), r=lam.copy(), q=np.zeros((n, nf)),
                          change=float("nan"), iters=0, sim=None, sim_seed=int(rng.integers(1 << 31)))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        r, m = d["r"], d["m"]
        miss = m.sum(axis=1) / np.maximum(r.sum(axis=1), 1e-300)
        return [d["change"], float(miss.mean()), float(m.sum() / d["lam"].sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, rule, d = state.compiled.data, state.compiled.rule, state.data
        r, q, m = anet_iteration(d["m"], d["lam"], d["nxt_file"], c["size"], rule.sca)
        d["change"] = float(np.mean((r - d["r"]) ** 2)) if d["iters"] else float("inf")
        d.update(r=r, q=q, m=m)
        d["iters"] += 1
        state.time = float(d["iters"])
        if d["iters"] > 1 and d["change"] < c["v"]["tolerance"]:
            if int(c["v"]["requests"]) > 0:
                cdf = np.cumsum(d["pop"])
                d["sim"] = simulate_network(d["nxt_file"], c["size"], cdf, int(c["v"]["requests"]),
                                            int(c["v"]["warmup"]), d["sim_seed"])
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        r, m = d["r"], d["m"]
        pred = m.sum(axis=1) / np.maximum(r.sum(axis=1), 1e-300)
        out: dict[str, Any] = {"iterations": d["iters"], "change": d["change"],
                               "predicted_miss": pred.tolist(),
                               "predicted_hops": float(m.sum() / d["lam"].sum()),
                               "source_nodes": d["nodes"].tolist()}
        if d["sim"] is not None:
            arrivals, misses, fh, fr, _ = d["sim"]
            sim = misses / np.maximum(arrivals, 1)
            used = arrivals > 0
            mpr = np.where(used & (pred > 0), sim / np.where(pred > 0, pred, 1), np.nan)
            out.update(simulated_miss=sim.tolist(), mpr=mpr.tolist(),
                       mean_mpr=float(np.nanmean(mpr)),
                       simulated_hops=float(fh.sum() / max(fr.sum(), 1)))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        r, m = d["r"], d["m"]
        out = {"predicted miss probability": m.sum(axis=1) / np.maximum(r.sum(axis=1), 1e-300),
               "incoming rate": r.sum(axis=1)}
        if d["sim"] is not None:
            arrivals, misses, *_ = d["sim"]
            out["simulated miss probability"] = misses / np.maximum(arrivals, 1)
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        out = {"rates": d["r"].copy(), "in_cache": d["q"].copy(), "next_hop": d["nxt_file"].copy()}
        if d["sim"] is not None:
            out["simulated_incoming"] = d["sim"][4].astype(np.float64)
            out["file_hops"] = d["sim"][2].astype(np.float64)
            out["file_requests"] = d["sim"][3].astype(np.float64)
        return out
