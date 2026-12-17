"""The Olami-Feder-Christensen stress-release automaton as run by engine E7.

Executes :class:`~unde.spec.ThresholdReleaseRule` specs.

Source of the rule: Olami, Feder, Christensen, Phys. Rev. Lett. 68, 1244
(1992), the algorithm printed on p. 1245, steps (1) to (4), with Eq. 7:

1. every site of an L x L array gets a random value between 0 and F_th;
2. every site with F >= F_th is set to 0 and each of its four nearest
   neighbours gains alpha times the value the site had;
3. step 2 is repeated until no site is at the threshold (the earthquake has
   'fully evolved');
4. the site with the largest value, F_max, is found, F_th - F_max is added to
   all sites, and step 2 follows.

The boundary is 'rigid, implying F = 0 on the boundary' (p. 1245): the sites
beyond the edge are held at 0, so what a site on the edge sends outwards is
lost.  Here that is an open lattice, on which an edge site simply has fewer
neighbours.

One step of a run is one earthquake: the drive of step 4 followed by the
complete relaxation of steps 2 and 3.  Its size is 'the total number of
relaxations' (p. 1245).

Step 2 is applied to all sites at the threshold at once (one sweep), and the
sweep is repeated.  The source does not say in so many words whether the sites
relax together or one after the other.  On the square lattice it makes no
difference within a sweep: an earthquake starts at one site, so the sites of a
sweep all lie on the same sublattice and none is the neighbour of another.

Arithmetic: the drive adds F_th - F_max to every site.  The largest site, and
any site whose value is exactly equal to it, is then put at the threshold
whatever the rounding of that sum.  Exact ties are not rare: two sites that
relax in the same earthquake are both set to 0 and rise together until one of
them receives something.  They reach the threshold at the same moment and
belong to the same earthquake.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ThresholdReleaseRule
from .base import STOP_REASONS, Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: an earthquake is cut off after this many relaxations per site of the lattice
#: (the run then ends with the reason 'size-limit').  With alpha <= 1/4 on an
#: open lattice every earthquake ends by itself; the limit only bounds the work
#: of one step.
MAX_RELAXATIONS_PER_SITE = 1000

#: largest allowed product of warm-up earthquakes and sites (the drive touches
#: every site once per earthquake; this is some tens of seconds of work)
MAX_WARMUP_WORK = 10_000_000_000

#: earthquakes per kernel call in an ensemble run
_BLOCK = 65536

SERIES = ("size", "sites", "loading", "mean force")


@njit(cache=True, nogil=True)
def earthquake(force, indptr, indices, alpha, threshold, active, nxt, amount, stamp, seen, tick, count,  # type: ignore[no-untyped-def]
               limit):
    """Drive the array to the threshold and relax it completely; ``force`` is changed in place.

    Returns ``(size, sites, added, lost, tick, capped)``: the number of
    relaxations, the number of distinct sites that relaxed, the amount added
    to every site by the drive, the total amount that left the system, the
    advanced scratch counter and whether the relaxation was cut off because it
    would have passed ``limit`` relaxations.  ``count[i]`` is increased by the
    relaxations of site ``i``.  ``active``, ``nxt``, ``amount``, ``stamp`` and
    ``seen`` are scratch arrays with one entry per site; ``stamp`` and ``seen``
    must be 0 before the first call, and ``tick`` must be the value returned by
    the previous call (0 at first).
    """
    n = force.shape[0]
    largest = force[0]
    for i in range(1, n):
        if force[i] > largest:
            largest = force[i]
    added = threshold - largest
    m = 0
    for i in range(n):
        if force[i] == largest:
            force[i] = threshold  # the largest site (and any site tied with it) is at the threshold
        else:
            force[i] += added
        if force[i] >= threshold:
            active[m] = i
            m += 1
    tick += 1
    quake = tick  # seen[i] == quake marks a site that has relaxed in this earthquake
    size = 0
    sites = 0
    lost = 0.0
    capped = False
    while m > 0:
        if size + m > limit:
            capped = True
            break
        size += m
        tick += 1  # stamp[i] == tick marks a site already listed for the next sweep
        for a in range(m):
            i = active[a]
            amount[a] = alpha * force[i]
            lost += force[i] - (indptr[i + 1] - indptr[i]) * amount[a]
            force[i] = 0.0
            count[i] += 1
            if seen[i] != quake:
                seen[i] = quake
                sites += 1
        k = 0
        for a in range(m):
            x = amount[a]
            i = active[a]
            for j in range(indptr[i], indptr[i + 1]):
                v = indices[j]
                force[v] += x
                if force[v] >= threshold and stamp[v] != tick:
                    stamp[v] = tick
                    nxt[k] = v
                    k += 1
        for a in range(k):
            active[a] = nxt[a]
        m = k
    return size, sites, added, lost, tick, capped


@njit(cache=True, nogil=True)
def sequence(force, indptr, indices, alpha, threshold, sizes, count, limit):  # type: ignore[no-untyped-def]
    """``sizes.shape[0]`` earthquakes in a row; their sizes are written to ``sizes``.

    Returns ``(done, added, lost)``: the number of earthquakes completed (fewer
    than asked for only if one was cut off at ``limit`` relaxations; that one is
    not counted), the total amount added to every site and the total amount
    that left the system.
    """
    n = force.shape[0]
    active = np.empty(n, np.int64)
    nxt = np.empty(n, np.int64)
    amount = np.empty(n, np.float64)
    stamp = np.zeros(n, np.int64)
    seen = np.zeros(n, np.int64)
    tick = 0
    added = 0.0
    lost = 0.0
    for q in range(sizes.shape[0]):
        size, _sites, up, gone, tick, capped = earthquake(force, indptr, indices, alpha, threshold, active,
                                                          nxt, amount, stamp, seen, tick, count, limit)
        added += up
        lost += gone
        if capped:
            return q, added, lost
        sizes[q] = size
    return sizes.shape[0], added, lost


def open_square_lattice(graph: Any) -> tuple[int, int]:
    """Side lengths of an open two-dimensional square lattice; ``ValueError`` otherwise.

    The source defines the model on a square array with a rigid boundary only,
    so it is restricted to graphs made by
    ``unde.substrates.lattice([a, b], periodic=False)``.
    """
    spec = getattr(graph, "spec", None)
    shape = list(spec.args.get("shape", [])) if spec is not None and spec.generator == "lattice" else []
    if spec is None or len(shape) != 2 or min(shape) < 2:
        raise ValueError("the model runs on a two-dimensional square lattice with open edges: build the "
                         "network with lattice([a, b], periodic=False), both sides at least 2")
    if spec.args.get("periodic", True):
        raise ValueError("the model needs a lattice with open edges (the rigid boundary of the source, "
                         "where force is lost); use periodic=False")
    return int(shape[0]), int(shape[1])


def _whole(spec: ModelSpec, params: dict[str, Any], name: str) -> int:
    v = float(params[name])
    if v != int(v):
        raise ValueError(f"{spec.id}: {name} must be a whole number")
    return int(v)


class ThresholdReleaseEngine(SteppedEngine):
    """Engine E7 for :class:`ThresholdReleaseRule` (see the module docstring)."""

    code = "E7"
    #: a run has no natural end; this many earthquakes are run unless a limit is given
    default_max_steps = 10_000
    time_label = "Earthquake"
    threaded = True
    substrate_kinds = ("static",)
    init_modes = ()

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ThresholdReleaseRule)
        if not float(params[rule.threshold]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.threshold} must be above 0")
        _whole(spec, params, rule.warmup)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ThresholdReleaseRule)
        open_square_lattice(graph)
        warmup = _whole(spec, params, rule.warmup)
        if warmup * graph.n_nodes > MAX_WARMUP_WORK:
            raise ValueError(f"{spec.id}: {rule.warmup} is too large for this lattice: at most "
                             f"{MAX_WARMUP_WORK // graph.n_nodes} earthquakes before the run on "
                             f"{graph.n_nodes} sites")
        return {"alpha": float(params[rule.alpha]), "threshold": float(params[rule.threshold]),
                "warmup": warmup, "limit": MAX_RELAXATIONS_PER_SITE * graph.n_nodes}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return SERIES

    def _start(self, compiled: Compiled, seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
        """(values after the warm-up, values drawn at first, whether the warm-up was cut off)."""
        g, d = compiled.graph, compiled.data
        first = d["threshold"] * generator(seed).random(g.n_nodes)
        force = first.copy()
        done, _added, _lost = sequence(force, g.indptr, g.indices, d["alpha"], d["threshold"],
                                       np.empty(d["warmup"], np.int64), np.zeros(g.n_nodes, np.int64),
                                       d["limit"])
        return force, first, int(done) < d["warmup"]

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        force, first, capped = self._start(state.compiled, state.seed)
        state.data.update(force=force, first=first, capped=capped, active=np.empty(n, np.int64),
                          nxt=np.empty(n, np.int64), amount=np.empty(n, np.float64),
                          stamp=np.zeros(n, np.int64), seen=np.zeros(n, np.int64), tick=0, count=np.zeros(n, np.int64),
                          quakes=0, relaxations=0, largest=0, added=0.0, lost=0.0, last=(0, 0, 0.0))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        size, sites, added = d["last"]
        return [float(size), float(sites), float(added / state.compiled.data["threshold"]),
                float(d["force"].mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled, state.data
        if d["capped"]:
            return "size-limit"
        g = c.graph
        state.time = float(state.step + 1)
        size, sites, added, lost, tick, capped = earthquake(
            d["force"], g.indptr, g.indices, c.data["alpha"], c.data["threshold"], d["active"], d["nxt"],
            d["amount"], d["stamp"], d["seen"], d["tick"], d["count"], c.data["limit"])
        d["tick"] = int(tick)
        d["added"] += float(added)
        d["lost"] += float(lost)
        d["last"] = (int(size), int(sites), float(added))
        if capped:
            d["capped"] = True
            return "size-limit"
        d["quakes"] += 1
        d["relaxations"] += int(size)
        d["largest"] = max(d["largest"], int(size))
        return None

    def _summary(self, n: int, quakes: int, relaxations: int, largest: int, added: float, lost: float,
                 force: NDArray[np.float64], threshold: float) -> dict[str, Any]:
        return {"n_nodes": n, "earthquakes": quakes, "relaxations": relaxations,
                "mean_size": relaxations / quakes if quakes else 0.0, "largest_size": largest,
                "loading": added / threshold, "lost": lost / threshold,
                "mean_force": float(force.mean()) / threshold}

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        return self._summary(state.compiled.graph.n_nodes, int(d["quakes"]), int(d["relaxations"]),
                             int(d["largest"]), float(d["added"]), float(d["lost"]), d["force"],
                             state.compiled.data["threshold"])

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"force": d["force"].copy(), "initial_force": d["first"].copy(),
                "relaxations": d["count"].copy()}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1

    def _one(self, compiled: Compiled, init: InitSpec, seed: int, stop: StopSpec) -> tuple[dict[str, Any], int]:
        """A whole run in one kernel call (same result as stepping; used by ensembles)."""
        if stop.max_time is not None:
            return super()._one(compiled, init, seed, stop)
        g, d = compiled.graph, compiled.data
        n = g.n_nodes
        steps = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        force, _first, capped = self._start(compiled, seed)
        count = np.zeros(n, np.int64)
        left = 0 if capped else max(steps, 0)
        quakes = relaxations = largest = 0
        added = lost = 0.0
        while left > 0 and not capped:  # in blocks, so that a large step limit needs no large array
            sizes = np.zeros(min(left, _BLOCK), np.int64)
            done, up, gone = sequence(force, g.indptr, g.indices, d["alpha"], d["threshold"], sizes, count,
                                      d["limit"])
            capped = int(done) < sizes.shape[0]
            sizes = sizes[:int(done)]
            left -= sizes.shape[0]
            quakes += sizes.shape[0]
            relaxations += int(sizes.sum())
            largest = max(largest, int(sizes.max()) if sizes.size else 0)
            added += float(up)
            lost += float(gone)
        out = self._summary(n, quakes, relaxations, largest, added, lost, force, d["threshold"])
        return out, STOP_REASONS.index("size-limit" if capped else "step-limit")
