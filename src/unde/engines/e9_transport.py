"""Engine E9, particle transport: exclusion process, zero-range process and
loss network, each simulated event by event in continuous time.

Executes :class:`~unde.spec.TransportRule` specs; :func:`unde.engines.engine_for`
finds this engine from the kind of rule.  The three processes are Markov jump
processes and are sampled exactly, with no time step:

``exclusion`` (no network).  A line of ``sites`` sites, each empty or holding
one particle.  Every bond between neighbouring sites carries a clock of rate
1; when it rings, the particle on the left site of the bond moves to the
right site if that is empty.  On a ring the last site is followed by the
first and the number of particles is fixed.  With open boundaries a particle
enters the first site at rate ``alpha`` when it is empty and the particle on
the last site leaves at rate ``beta``.

``zero-range`` (static network).  Any number of particles per node.  A node
holding n >= 1 particles sends one away at rate u(n) = 1 + b/n, to one of its
out-neighbours chosen uniformly.  Sampled by thinning: candidate events come
at rate (number of nodes) x (1 + b), a candidate picks a node uniformly and
is accepted with probability u(n)/(1 + b).

``loss-network`` (static undirected network).  Every link has a whole number
of circuits.  Calls for route r arrive as a Poisson stream; a call is
accepted if every link of its route has a free circuit, holds one circuit on
each of them for an exponential time of mean 1, and is lost otherwise.

A run needs an end time and is recorded at ``OUTPUT_STEPS`` equally spaced
instants.  The recording grid does not influence the trajectory: the time of
the next candidate event is carried across grid points and the random numbers
come from one stream per run (:mod:`unde.engines.rng`), so a run to time T and
the first half of a run to time 2T are the same sample path.

Averages over time exclude the first ``warmup`` time units.  They are exact
integrals over the run (each quantity is integrated between the instants at
which it changes), not samples on the recording grid.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TransportRule
from .base import Compiled
from .rng import exponential, randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, generator

OUTPUT_STEPS = 200
#: a loss network may have at most this many (route, link) pairs and circuits in all
MAX_ROUTE_CELLS = 5_000_000
MAX_CIRCUITS = 50_000_000

# positions in the float work array (all processes)
_T, _NEXT, _AREA = 0, 1, 2
# positions in the integer work array
_COUNT, _IN, _HOPS, _OUT, _MOVES_ALL = 0, 1, 2, 3, 4          # exclusion, zero-range
_CALLS, _OFFERED_ALL, _LOST_ALL, _CALLS_LAST = 0, 1, 2, 3     # loss network (the last in ``fw``)


# ------------------------------------------------------------------ kernels
@njit(cache=True, nogil=True)
def _exclusion(t_end, warmup, ring, alpha, beta, rs, occ, last, area, iw, fw):  # type: ignore[no-untyped-def]
    """Advance the exclusion process to ``t_end``.  All state is in the arrays."""
    n = occ.size
    rate = float(n) if ring else alpha + beta + (n - 1)
    while True:
        if fw[_NEXT] < 0.0:
            fw[_NEXT] = fw[_T] + exponential(rs, rate)
        if fw[_NEXT] > t_end:
            fw[_T] = t_end
            return
        t = fw[_NEXT]
        fw[_T] = t
        fw[_NEXT] = -1.0
        x = uniform(rs) * rate
        src, dst = -2, -2  # -1 stands for the outside
        if ring:
            i = int(x)
            if i >= n:
                i = n - 1
            j = i + 1 if i + 1 < n else 0
            if occ[i] == 1 and occ[j] == 0:
                src, dst = i, j
        elif x < alpha:
            if occ[0] == 0:
                src, dst = -1, 0
        elif x < alpha + beta or n < 2:
            if occ[n - 1] == 1:
                src, dst = n - 1, -1
        else:
            i = int(x - alpha - beta)
            if i > n - 2:
                i = n - 2
            if occ[i] == 1 and occ[i + 1] == 0:
                src, dst = i, i + 1
        if src == -2:
            continue
        counted = t >= warmup
        if src >= 0:
            if counted:
                area[src] += t - max(last[src], warmup)
            last[src] = t
            occ[src] = 0
        else:
            iw[_COUNT] += 1
        if dst >= 0:
            last[dst] = t
            occ[dst] = 1
        else:
            iw[_COUNT] -= 1
        iw[_MOVES_ALL] += 1
        if counted:
            if src < 0:
                iw[_IN] += 1
            elif dst < 0:
                iw[_OUT] += 1
            else:
                iw[_HOPS] += 1


@njit(cache=True, nogil=True)
def _zero_range(t_end, warmup, b, rs, indptr, indices, occ, last, area,  # type: ignore[no-untyped-def]
                cnt, hlast, harea, iw, fw):
    """Advance the zero-range process to ``t_end``.  ``cnt[k]`` is the number of
    nodes holding k particles; ``area`` and ``harea`` integrate ``occ`` and
    ``cnt`` over time after the warm-up."""
    n = occ.size
    umax = 1.0 + b
    rate = n * umax
    while True:
        if fw[_NEXT] < 0.0:
            fw[_NEXT] = fw[_T] + exponential(rs, rate)
        if fw[_NEXT] > t_end:
            fw[_T] = t_end
            return
        t = fw[_NEXT]
        fw[_T] = t
        fw[_NEXT] = -1.0
        i = randint(rs, n)
        k = occ[i]
        if k == 0:
            continue
        if uniform(rs) * umax >= 1.0 + b / k:
            continue
        j = indices[indptr[i] + randint(rs, indptr[i + 1] - indptr[i])]
        m = occ[j]
        if t >= warmup:
            area[i] += k * (t - max(last[i], warmup))
            area[j] += m * (t - max(last[j], warmup))
            for q in (k, k - 1, m, m + 1):
                harea[q] += cnt[q] * (t - max(hlast[q], warmup))
                hlast[q] = t
            iw[_HOPS] += 1
        last[i] = t
        last[j] = t
        cnt[k] -= 1
        cnt[k - 1] += 1
        cnt[m] -= 1
        cnt[m + 1] += 1
        occ[i] = k - 1
        occ[j] = m + 1
        iw[_MOVES_ALL] += 1


@njit(cache=True, nogil=True)
def _loss_network(t_end, warmup, rs, cum, rptr, rlinks, cap, used, calls,  # type: ignore[no-untyped-def]
                  llast, larea, offered, lost, iw, fw):
    """Advance the loss network to ``t_end``.  ``cum`` holds the running sums of
    the route arrival rates, ``calls[:iw[_CALLS]]`` the routes of the calls in
    progress."""
    n_routes = cum.size
    arrivals = cum[n_routes - 1]
    while True:
        if fw[_NEXT] < 0.0:
            fw[_NEXT] = fw[_T] + exponential(rs, arrivals + iw[_CALLS])
        if fw[_NEXT] > t_end:
            fw[_T] = t_end
            return
        t = fw[_NEXT]
        fw[_T] = t
        fw[_NEXT] = -1.0
        counted = t >= warmup
        x = uniform(rs) * (arrivals + iw[_CALLS])
        if x < arrivals:
            r = np.searchsorted(cum, x, side="right")
            if r >= n_routes:
                r = n_routes - 1
            ok = True
            for a in range(rptr[r], rptr[r + 1]):
                if used[rlinks[a]] >= cap[rlinks[a]]:
                    ok = False
                    break
            iw[_OFFERED_ALL] += 1
            if counted:
                offered[r] += 1
            if not ok:
                iw[_LOST_ALL] += 1
                if counted:
                    lost[r] += 1
                continue
            change = 1
        else:
            k = int(x - arrivals)
            if k >= iw[_CALLS]:
                k = iw[_CALLS] - 1
            r = calls[k]
            calls[k] = calls[iw[_CALLS] - 1]
            change = -1
        if counted:
            fw[_AREA] += iw[_CALLS] * (t - max(fw[_CALLS_LAST], warmup))
        fw[_CALLS_LAST] = t
        for a in range(rptr[r], rptr[r + 1]):
            j = rlinks[a]
            if counted:
                larea[j] += used[j] * (t - max(llast[j], warmup))
            llast[j] = t
            used[j] += change
        if change == 1:
            calls[iw[_CALLS]] = r
        iw[_CALLS] += change


@njit(cache=True)
def _pair_routes(indptr, indices, link_of, fill, rptr, rlinks, ends):  # type: ignore[no-untyped-def]
    """One route for every pair of nodes u < v that are connected: a shortest
    path, found by a breadth-first search from u that looks at neighbours in
    node order (so among several shortest paths the choice is fixed).  With
    ``fill`` false only counts; returns (number of routes, total length)."""
    n = indptr.size - 1
    parent = np.empty(n, np.int64)
    via = np.empty(n, np.int64)
    dist = np.empty(n, np.int64)
    queue = np.empty(n, np.int64)
    n_routes, cells = 0, 0
    for u in range(n):
        dist[:] = -1
        dist[u] = 0
        queue[0] = u
        head, tail = 0, 1
        while head < tail:
            x = queue[head]
            head += 1
            for p in range(indptr[x], indptr[x + 1]):
                y = indices[p]
                if dist[y] < 0:
                    dist[y] = dist[x] + 1
                    parent[y] = x
                    via[y] = link_of[p]
                    queue[tail] = y
                    tail += 1
        for v in range(u + 1, n):
            if dist[v] < 0:
                continue
            if fill:
                ends[n_routes, 0] = u
                ends[n_routes, 1] = v
                y = v
                pos = cells + dist[v]
                while y != u:  # links in order from u to v
                    pos -= 1
                    rlinks[pos] = via[y]
                    y = parent[y]
                rptr[n_routes + 1] = cells + dist[v]
            n_routes += 1
            cells += dist[v]
    return n_routes, cells


# ------------------------------------------------------------------ helpers
def _whole(spec: ModelSpec, params: dict[str, Any], name: str) -> int:
    v = float(params[name])
    if v != int(v):
        raise ValueError(f"{spec.id}: {name} must be a whole number")
    return int(v)


def _since(t: float, last: Any, warmup: float) -> Any:
    """Length of the part of [last, t] that lies after the warm-up."""
    return np.maximum(0.0, t - np.maximum(last, warmup))


def links_of(graph: Any) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """The links of an undirected graph, numbered in order of (smaller node,
    larger node): their two end nodes, and for every stored direction of the
    adjacency the number of its link."""
    n = graph.n_nodes
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.indptr))
    cols = graph.indices.astype(np.int64)
    upper = rows < cols
    keys = rows[upper] * n + cols[upper]  # already sorted: rows ascend, columns ascend in a row
    link_of = np.searchsorted(keys, np.minimum(rows, cols) * n + np.maximum(rows, cols))
    return rows[upper], cols[upper], link_of.astype(np.int64)


def _listed_routes(spec: ModelSpec, graph: Any, listed: NDArray[np.float64],
                   link_of: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64],
                                                        NDArray[np.int64]]:
    """Routes typed as node numbers along each route, routes separated by -1."""
    if np.any(listed != np.floor(listed)):
        raise ValueError(f"{spec.id}: route_nodes must be whole numbers")
    indptr, indices = graph.indptr, graph.indices
    rptr, rlinks, ends = [0], [], []
    route: list[int] = []
    for x in [*(int(v) for v in listed), -1]:
        if x != -1:
            if not 0 <= x < graph.n_nodes:
                raise ValueError(f"{spec.id}: route_nodes names node {x}, which is not in the network")
            route.append(x)
            continue
        if not route:
            continue
        if len(route) < 2:
            raise ValueError(f"{spec.id}: a route needs at least two nodes")
        links = []
        for a, b in itertools.pairwise(route):
            row = indices[indptr[a]:indptr[a + 1]]
            at = int(np.searchsorted(row, b))
            if at >= row.size or row[at] != b:
                raise ValueError(f"{spec.id}: route_nodes goes from node {a} to node {b}, "
                                 "which are not linked")
            links.append(int(link_of[indptr[a] + at]))
        if len(set(links)) != len(links):
            raise ValueError(f"{spec.id}: a route may use a link only once")
        rlinks.extend(links)
        rptr.append(len(rlinks))
        ends.append((route[0], route[-1]))
        route = []
    if not ends:
        raise ValueError(f"{spec.id}: route_nodes lists no route (give the nodes along each route, "
                         "routes separated by -1)")
    return (np.asarray(rptr, np.int64), np.asarray(rlinks, np.int64),
            np.asarray(ends, np.int64).reshape(-1, 2))


def loss_network_layout(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Links, capacities, routes and arrival rates of a loss network, from the
    graph and the parameters: what the kernel runs on, also used by the
    closed-form comparisons."""
    if graph.kind != "static" or graph.directed:
        raise ValueError(f"{spec.id}: a loss network needs an undirected network (a link is a "
                         "group of circuits used in both directions)")
    if graph.n_edges == 0:
        raise ValueError(f"{spec.id}: the network has no links")
    node_a, node_b, link_of = links_of(graph)
    n_links = node_a.size
    circuits = np.atleast_1d(np.asarray(params["circuits"], np.float64))
    if np.any(circuits != np.floor(circuits)):
        raise ValueError(f"{spec.id}: circuits must be whole numbers")
    if circuits.size == 1:
        cap = np.full(n_links, int(circuits[0]), np.int64)
    elif circuits.size == n_links:
        cap = circuits.astype(np.int64)
    else:
        raise ValueError(f"{spec.id}: circuits must be one number for all links or one per link; "
                         f"there are {n_links} links and {circuits.size} values")
    if int(cap.sum()) > MAX_CIRCUITS:
        raise ValueError(f"{spec.id}: more than {MAX_CIRCUITS} circuits in all")
    if params["routes"] == "listed":
        rptr, rlinks, ends = _listed_routes(spec, graph, np.atleast_1d(params["route_nodes"]), link_of)
    else:
        indptr, indices = graph.indptr, graph.indices.astype(np.int64)
        none = np.empty(0, np.int64)
        n_routes, cells = _pair_routes(indptr, indices, link_of, False, none, none,
                                       np.empty((0, 2), np.int64))
        if cells > MAX_ROUTE_CELLS:
            raise ValueError(f"{spec.id}: one route for every pair of nodes is too many for this "
                             f"network ({n_routes} routes, {cells} links in all); list the routes")
        rptr = np.zeros(n_routes + 1, np.int64)
        rlinks = np.empty(cells, np.int64)
        ends = np.empty((n_routes, 2), np.int64)
        _pair_routes(indptr, indices, link_of, True, rptr, rlinks, ends)
    n_routes = rptr.size - 1
    nu = np.atleast_1d(np.asarray(params["arrival_rate"], np.float64))
    if nu.size == 1:
        nu = np.full(n_routes, float(nu[0]))
    elif nu.size != n_routes:
        raise ValueError(f"{spec.id}: arrival_rate must be one number for all routes or one per "
                         f"route; there are {n_routes} routes and {nu.size} values")
    if nu.sum() <= 0:
        raise ValueError(f"{spec.id}: at least one route needs an arrival rate above 0")
    return {"node_a": node_a, "node_b": node_b, "cap": cap, "rptr": rptr, "rlinks": rlinks,
            "ends": ends, "nu": nu}


def hop_weights(graph: Any) -> NDArray[np.float64]:
    """The weights s of a single particle that leaves a node at rate 1 for a
    uniformly chosen out-neighbour: s_l = sum_k s_k / (out-degree of k) over
    the nodes k with a link to l.  Normalised to mean 1.  On an undirected
    connected network s is proportional to the degree."""
    n = graph.n_nodes
    deg = graph.out_degree.astype(np.float64)
    if not graph.directed:
        return np.asarray(deg / deg.mean(), np.float64)
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    rows = np.repeat(np.arange(n), np.diff(graph.indptr))
    w = sp.csr_array((1.0 / deg[rows], (graph.indices, rows)), shape=(n, n))  # column-stochastic
    a = (w - sp.identity(n, format="csr")).tolil()
    a[n - 1, :] = 1.0
    rhs = np.zeros(n)
    rhs[n - 1] = float(n)
    return np.asarray(spla.spsolve(a.tocsc(), rhs), np.float64)


# ------------------------------------------------------------------ engine
class TransportEngine(SteppedEngine):
    """Engine E9 for :class:`~unde.spec.TransportRule`.  The exclusion process
    starts empty (open boundaries) or with its particles on random sites
    (ring); the zero-range process starts with every particle on a node drawn
    uniformly; a loss network starts with no calls in progress.  There is no
    free initial condition."""

    code = "E9"
    default_max_steps = 1_000_000
    time_label = "Time"
    substrate_kinds = ("none", "static")
    allow_directed = True
    needs_max_time = True
    threaded = True  # the kernels release the GIL

    # ---- parameters ------------------------------------------------------
    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TransportRule)
        if rule.process == "exclusion":
            n = _whole(spec, params, "sites")
            if params["boundary"] == "ring":
                p = _whole(spec, params, "particles")
                if n < 2:
                    raise ValueError(f"{spec.id}: a ring needs at least 2 sites")
                if not 1 <= p <= n:
                    raise ValueError(f"{spec.id}: on a ring of {n} sites particles must be "
                                     f"between 1 and {n}")
            elif not (float(params["alpha"]) > 0 and float(params["beta"]) > 0):
                raise ValueError(f"{spec.id}: with open boundaries alpha and beta must be above 0")
        elif rule.process == "loss-network":
            circuits = np.asarray(params["circuits"], np.float64)
            if np.any(circuits != np.floor(circuits)):
                raise ValueError(f"{spec.id}: circuits must be whole numbers")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        process = rule.process
        if (graph.kind == "none") != (process == "exclusion"):
            raise ValueError(f"{spec.id} {spec.name} runs "
                             + ("without a network" if process == "exclusion" else "on a network"))
        data: dict[str, Any] = {"process": process, "warmup": float(params["warmup"])}
        if process == "exclusion":
            ring = params["boundary"] == "ring"
            data.update(n=_whole(spec, params, "sites"), ring=ring,
                        particles=_whole(spec, params, "particles") if ring else 0,
                        alpha=float(params["alpha"]), beta=float(params["beta"]))
        elif process == "zero-range":
            n = graph.n_nodes
            if n < 2 or np.any(graph.out_degree == 0):
                raise ValueError(f"{spec.id}: every node needs at least one "
                                 + ("outgoing link" if graph.directed else "link")
                                 + " (a particle must have somewhere to go)")
            total = round(float(params["density"]) * n)
            if total < 1:
                raise ValueError(f"{spec.id}: density × number of nodes rounds to no particle at all")
            data.update(n=n, total=total, b=float(params["b"]), indptr=graph.indptr,
                        indices=graph.indices.astype(np.int64))
        else:
            data.update(loss_network_layout(spec, graph, params))
            data["cum"] = np.cumsum(data["nu"])
        return data

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        process = compiled.data["process"]
        if process == "exclusion":
            return ("density", "density of the first half", "density of the second half", "current")
        if process == "zero-range":
            return ("share of particles on the fullest node", "share of empty nodes", "mean hop rate")
        return ("calls in progress", "share of circuits busy", "share of calls lost")

    # ---- run -------------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        rng = generator(state.seed)
        fw = np.zeros(4, np.float64)
        fw[_NEXT] = -1.0
        iw = np.zeros(5, np.int64)
        d.update(rs=seed_state(np.uint64(state.seed)), fw=fw, iw=iw, moves_seen=0, t_seen=0.0)
        if c["process"] == "exclusion":
            n = c["n"]
            occ = np.zeros(n, np.int8)
            if c["ring"]:
                occ[rng.choice(n, size=c["particles"], replace=False)] = 1
            iw[_COUNT] = int(occ.sum())
            d.update(occ=occ, last=np.zeros(n), area=np.zeros(n))
        elif c["process"] == "zero-range":
            n, total = c["n"], c["total"]
            occ = np.bincount(rng.integers(0, n, size=total), minlength=n).astype(np.int64)
            cnt = np.zeros(total + 2, np.int64)
            np.add.at(cnt, occ, 1)
            iw[_COUNT] = total
            d.update(occ=occ, last=np.zeros(n), area=np.zeros(n), cnt=cnt,
                     hlast=np.zeros(total + 2), harea=np.zeros(total + 2))
        else:
            n_links, n_routes = c["cap"].size, c["nu"].size
            d.update(used=np.zeros(n_links, np.int64), calls=np.empty(int(c["cap"].sum()) + 1, np.int64),
                     llast=np.zeros(n_links), larea=np.zeros(n_links),
                     offered=np.zeros(n_routes, np.int64), lost=np.zeros(n_routes, np.int64))

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if stop.max_time is None:
            raise ValueError("this model has no natural end: give a max_time")
        end = float(stop.max_time)
        dt = end / OUTPUT_STEPS
        t1 = state.time + dt
        if t1 > end - 1e-9 * dt:
            t1 = end
        d["moves_seen"], d["t_seen"] = int(d["iw"][_MOVES_ALL]), state.time
        if c["process"] == "exclusion":
            _exclusion(t1, c["warmup"], c["ring"], c["alpha"], c["beta"], d["rs"], d["occ"],
                       d["last"], d["area"], d["iw"], d["fw"])
        elif c["process"] == "zero-range":
            _zero_range(t1, c["warmup"], c["b"], d["rs"], c["indptr"], c["indices"], d["occ"],
                        d["last"], d["area"], d["cnt"], d["hlast"], d["harea"], d["iw"], d["fw"])
        else:
            _loss_network(t1, c["warmup"], d["rs"], c["cum"], c["rptr"], c["rlinks"], c["cap"],
                          d["used"], d["calls"], d["llast"], d["larea"], d["offered"], d["lost"],
                          d["iw"], d["fw"])
        state.time = t1
        return "time-limit" if t1 >= end else None

    # ---- output ----------------------------------------------------------
    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        iw = d["iw"]
        if c["process"] == "exclusion":
            occ, n = d["occ"], c["n"]
            half = n // 2
            span = state.time - d["t_seen"]
            bonds = n if c["ring"] else n + 1
            current = (int(iw[_MOVES_ALL]) - d["moves_seen"]) / (bonds * span) if span > 0 else 0.0
            return [float(occ.mean()), float(occ[:half].mean()) if half else float(occ.mean()),
                    float(occ[half:].mean()), current]
        if c["process"] == "zero-range":
            occ = d["occ"]
            rates = np.where(occ > 0, 1.0 + c["b"] / np.maximum(occ, 1), 0.0)
            return [float(occ.max()) / c["total"], float(np.count_nonzero(occ == 0)) / c["n"],
                    float(rates.mean())]
        offered = int(iw[_OFFERED_ALL])
        total = int(c["cap"].sum())
        return [float(iw[_CALLS]), float(d["used"].sum()) / total if total else 0.0,
                int(iw[_LOST_ALL]) / offered if offered else 0.0]

    def _profile(self, state: SteppedState) -> tuple[NDArray[np.float64], float]:
        """Time-averaged occupation of every site or node, and the averaging span."""
        c, d = state.compiled.data, state.data
        t = float(d["fw"][_T])
        span = t - c["warmup"]
        if span <= 0:
            return np.full(d["occ"].size, np.nan), span
        return (d["area"] + d["occ"] * _since(t, d["last"], c["warmup"])) / span, span

    def _occupation_shares(self, state: SteppedState) -> NDArray[np.float64]:
        """Zero-range: time-averaged share of nodes holding 0, 1, 2, ... particles."""
        c, d = state.compiled.data, state.data
        t = float(d["fw"][_T])
        span = t - c["warmup"]
        if span <= 0:
            return np.full(d["cnt"].size, np.nan)
        return np.asarray((d["harea"] + d["cnt"] * _since(t, d["hlast"], c["warmup"])) / (span * c["n"]))

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        iw, nan = d["iw"], float("nan")
        if c["process"] == "exclusion":
            profile, span = self._profile(state)
            n = c["n"]
            moves = int(iw[_IN] + iw[_HOPS] + iw[_OUT])
            bonds = n if c["ring"] else n + 1
            count = int(iw[_COUNT])
            return {"n_sites": n, "n_particles": count,
                    "mean_density": float(profile.mean()),
                    "current": moves / (bonds * span) if span > 0 else nan,
                    "velocity": moves / (count * span) if c["ring"] and span > 0 else nan,
                    "mean_density_first_site": float(profile[0]),
                    "mean_density_centre_site": float(profile[(n - 1) // 2]),
                    "mean_density_last_site": float(profile[-1]),
                    "moves": moves, "entered": int(iw[_IN]), "left": int(iw[_OUT])}
        if c["process"] == "zero-range":
            shares = self._occupation_shares(state)
            span = float(d["fw"][_T]) - c["warmup"]
            k = np.arange(1, shares.size)
            return {"n_nodes": c["n"], "n_particles": c["total"], "density": c["total"] / c["n"],
                    "mean_hop_rate": float(np.sum(shares[1:] * (1.0 + c["b"] / k))),
                    "share_of_empty_nodes": float(shares[0]),
                    "hops_per_node_per_time": int(iw[_HOPS]) / (c["n"] * span) if span > 0 else nan,
                    "largest_occupation": int(d["occ"].max()),
                    "share_on_fullest_node": float(d["occ"].max()) / c["total"]}
        t = float(d["fw"][_T])
        span = t - c["warmup"]
        offered, lost = int(d["offered"].sum()), int(d["lost"].sum())
        total = int(c["cap"].sum())
        if span > 0:
            calls = (float(d["fw"][_AREA]) + int(iw[_CALLS]) * float(_since(t, d["fw"][_CALLS_LAST],
                                                                             c["warmup"]))) / span
            busy = float(self._link_busy(state).sum()) / total if total else nan
        else:
            calls = busy = nan
        return {"n_links": int(c["cap"].size), "n_routes": int(c["nu"].size),
                "calls_offered": offered, "calls_lost": lost,
                "loss_probability": lost / offered if offered else nan,
                "mean_calls_in_progress": calls, "mean_share_of_circuits_busy": busy}

    def _link_busy(self, state: SteppedState) -> NDArray[np.float64]:
        """Loss network: time-averaged number of busy circuits on every link."""
        c, d = state.compiled.data, state.data
        t = float(d["fw"][_T])
        span = t - c["warmup"]
        if span <= 0:
            return np.full(d["used"].size, np.nan)
        return np.asarray((d["larea"] + d["used"] * _since(t, d["llast"], c["warmup"])) / span)

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        if state.compiled.data["process"] != "zero-range":
            return {}
        return {"final_occupation": state.data["occ"].copy(),
                "mean_occupation": self._profile(state)[0]}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        if c["process"] == "exclusion":
            return {"site": np.arange(1, c["n"] + 1), "mean_occupation": self._profile(state)[0]}
        if c["process"] == "zero-range":
            shares = self._occupation_shares(state)
            top = int(np.flatnonzero(shares > 0).max()) + 1 if np.any(shares > 0) else 1
            return {"occupation": np.arange(top), "share_of_nodes": shares[:top]}
        return {"route_first_node": c["ends"][:, 0], "route_last_node": c["ends"][:, 1],
                "route_links": np.diff(c["rptr"]), "route_arrival_rate": c["nu"],
                "route_offered": d["offered"].copy(), "route_lost": d["lost"].copy(),
                "link_node_a": c["node_a"], "link_node_b": c["node_b"], "link_circuits": c["cap"],
                "link_mean_busy": self._link_busy(state)}


__all__ = ["TransportEngine", "hop_weights", "links_of", "loss_network_layout"]
