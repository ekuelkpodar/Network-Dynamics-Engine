"""The Bak-Tang-Wiesenfeld sandpile as run by engine E7.

Executes :class:`~unde.spec.SandpileRule` specs; :class:`~unde.engines.e7_load.LoadEngine`
hands such specs to the :class:`Sandpile` defined here.

One run is one avalanche, measured the way the source measures it (Bak, Tang,
Wiesenfeld 1987, p. 382-383): a square array is set up with random values far
above the critical value and left to topple until it stops; the resulting
array is then perturbed at a single site and the response is recorded.

How the arrays are prepared, exactly:

* ``piles`` arrays are available, numbered 0 .. piles - 1.  Array ``i`` starts
  from independent integers drawn uniformly from ``threshold + 1`` to
  ``threshold + initial_excess`` by a NumPy PCG64 generator seeded with
  ``SeedSequence([pile_seed, i])``, and is relaxed with :func:`sandpile.relax`.
  It therefore depends only on the lattice, the parameters and ``i``: not on
  the run seed, the order of realisations or the number of threads.  An array
  is built the first time a run needs it and kept for the rest of the ensemble;
  a large ensemble builds all of them at the start, on several threads, which
  changes when they are built and nothing else.
* A run draws, from its own random stream, first the array number and then the
  site (uniformly; or uses the site given as the initial node).  It works on a
  copy: the prepared array is never changed, so runs do not affect each other.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SandpileRule
from . import sandpile as sp
from .base import Compiled, check_nodes
from .stepped import SteppedEngine, SteppedState, generator

#: node states for display: a stable site is 3, 2, 1 or 0 units below the critical value
STATES = ("three below", "two below", "one below", "at threshold", "toppling")


def lattice_sides(graph: Any) -> tuple[int, int]:
    """Side lengths of an open two-dimensional square lattice; ``ValueError`` otherwise.

    The source prints its rule for two dimensions only and removes units at a
    fixed boundary, so the model is restricted to graphs made by
    ``unde.substrates.lattice([a, b], periodic=False)``.
    """
    spec = getattr(graph, "spec", None)
    shape = list(spec.args.get("shape", [])) if spec is not None and spec.generator == "lattice" else []
    if spec is None or len(shape) != 2 or min(shape) < 2:
        raise ValueError("the sandpile runs on a two-dimensional square lattice that does not wrap around: "
                         "build the graph with lattice([a, b], periodic=False), both sides at least 2")
    if spec.args.get("periodic", True):
        raise ValueError("the sandpile needs a lattice with open edges, where units leave the system; on "
                         "one that wraps around nothing leaves and the toppling never stops. "
                         "Use periodic=False")
    return int(shape[0]), int(shape[1])


def prepare_pile(indptr: NDArray[np.int64], indices: NDArray[np.int32], threshold: int, quantum: int,
                 initial_excess: int, pile_seed: int, index: int) -> NDArray[np.int64]:
    """Prepared array number ``index``: random values above the critical value, relaxed."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(pile_seed), int(index)])))
    n = indptr.shape[0] - 1
    z = rng.integers(threshold + 1, threshold + initial_excess + 1, size=n, dtype=np.int64)
    sp.relax(z, indptr, indices, threshold, quantum)
    return np.asarray(z, np.int64)


def _whole(spec: ModelSpec, params: dict[str, Any], name: str) -> int:
    v = float(params[name])
    if v != int(v):
        raise ValueError(f"{spec.id}: {name} must be a whole number")
    return int(v)


class Sandpile(SteppedEngine):
    """The sandpile half of engine E7 (see the module docstring)."""

    code = "E7"
    default_max_steps = 1_000_000
    time_label = "Round"
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SandpileRule)
        for name in (rule.threshold, rule.initial_excess, rule.piles, rule.pile_seed):
            _whole(spec, params, name)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        lattice_sides(graph)
        return {"threshold": _whole(spec, params, rule.threshold), "quantum": 4,
                "initial_excess": _whole(spec, params, rule.initial_excess),
                "piles": _whole(spec, params, rule.piles), "pile_seed": _whole(spec, params, rule.pile_seed),
                "cache": {}, "lock": threading.Lock()}

    def pile(self, compiled: Compiled, index: int) -> NDArray[np.int64]:
        """Prepared array ``index`` (built on first use; do not modify the result)."""
        d = compiled.data
        with d["lock"]:
            if index not in d["cache"]:
                g = compiled.graph
                d["cache"][index] = prepare_pile(g.indptr, g.indices, d["threshold"], d["quantum"],
                                                 d["initial_excess"], d["pile_seed"], index)
            return d["cache"][index]  # type: ignore[no-any-return]

    def prepare_all(self, compiled: Compiled) -> None:
        """Build every prepared array now, on a thread pool (the kernel releases the GIL)."""
        d = compiled.data
        g = compiled.graph
        with d["lock"]:
            missing = [i for i in range(d["piles"]) if i not in d["cache"]]
        if not missing:
            return
        with ThreadPoolExecutor(max_workers=int(numba.get_num_threads())) as pool:
            built = list(pool.map(lambda i: prepare_pile(g.indptr, g.indices, d["threshold"], d["quantum"],
                                                         d["initial_excess"], d["pile_seed"], i), missing))
        with d["lock"]:
            d["cache"].update(zip(missing, built, strict=True))

    def _draw(self, compiled: Compiled, init: InitSpec, seed: int) -> tuple[int, int]:
        """(array number, perturbed site) of the run with this seed."""
        n = compiled.graph.n_nodes
        rng = generator(seed)
        index = int(rng.integers(compiled.data["piles"]))
        if init.mode == "nodes":
            nodes = check_nodes(init.nodes, n)
            if nodes.size != 1:
                raise ValueError("the sandpile is perturbed at a single site: give exactly one node")
            return index, int(nodes[0])
        if init.mode != "random" or init.count != 1:
            raise ValueError("the sandpile is perturbed at a single site: use one random site "
                             "(init mode 'random' with count 1) or one listed node")
        return index, int(rng.integers(n))

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return STATES

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*STATES, "sites toppled")

    def _codes(self, state: SteppedState) -> NDArray[np.int8]:
        k = state.compiled.data["threshold"]
        return np.asarray(np.clip(state.data["z"] - (k - 3), 0, 4), np.int8)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        n = c.graph.n_nodes
        index, site = self._draw(c, init, state.seed)
        before = self.pile(c, index)
        z = before.copy()
        z[site] += 1
        active = np.empty(n, np.int64)
        active[0] = site
        state.data.update(z=z, before=before, pile=index, site=site, active=active,
                          n_active=int(z[site] > c.data["threshold"]), nxt=np.empty(n, np.int64),
                          stamp=np.zeros(n, np.int64), toppled=np.zeros(n, np.int64),
                          sites=0, topplings=0, updates=0, lost=0)
        state.codes = self._codes(state)

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [*(float(x) for x in np.bincount(state.codes, minlength=5)), float(state.data["sites"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled, state.data
        if d["n_active"] == 0:
            return "absorbed"  # the added unit left the site stable: no avalanche
        g = c.graph
        state.time = float(state.step + 1)
        d["updates"] += 1
        d["topplings"] += d["n_active"]
        m, lost, fresh = sp.sweep(d["z"], g.indptr, g.indices, c.data["threshold"], c.data["quantum"],
                                  d["active"], d["n_active"], d["nxt"], d["stamp"], d["updates"],
                                  d["toppled"])
        d["active"], d["nxt"] = d["nxt"], d["active"]
        d["n_active"] = int(m)
        d["lost"] += int(lost)
        d["sites"] += int(fresh)
        state.codes = self._codes(state)
        return "absorbed" if m == 0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        return {"n_nodes": state.compiled.graph.n_nodes, "size": int(d["sites"]),
                "topplings": int(d["topplings"]), "duration": int(d["updates"]),
                "lost": int(d["lost"]), "pile": int(d["pile"]), "site": int(d["site"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "height_before": d["before"].copy(),
                "height": d["z"].copy(), "topplings": d["toppled"].copy()}

    def _one(self, compiled: Compiled, init: InitSpec, seed: int, stop: StopSpec) -> tuple[dict[str, Any], int]:
        """A whole run in one kernel call (same result as stepping; used by ensembles)."""
        g, d = compiled.graph, compiled.data
        index, site = self._draw(compiled, init, seed)
        z = self.pile(compiled, index).copy()
        sites, topplings, updates, lost = sp.avalanche(z, g.indptr, g.indices, d["threshold"], d["quantum"],
                                                       site, np.zeros(g.n_nodes, np.int64))
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if stop.max_time is not None or updates > limit:
            return super()._one(compiled, init, seed, stop)  # a limit ends the run early: step and check
        return ({"n_nodes": g.n_nodes, "size": int(sites), "topplings": int(topplings),
                 "duration": int(updates), "lost": int(lost), "pile": index, "site": site}, 0)
