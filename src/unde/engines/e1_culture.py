"""Engine E1, feature copying: sites that hold a list of cultural features and
take over one trait of a neighbour with a probability equal to their
similarity (Axelrod 1997).

Executes :class:`~unde.spec.FeatureCopyRule` specs on an undirected,
unweighted :class:`~unde.substrates.static.StaticGraph`.

The state of a site is its culture: F features, each holding one of q traits
(coded 0 to q - 1).  One event (the source's two steps, in the form of its
footnote 4):

1. a site s is picked at random, then one of its neighbours n at random;
2. a feature f is picked at random; if s and n have the same trait on f and
   differ on at least one other feature, one of the features on which they
   differ is picked at random and s takes n's trait on it.

The chance that s and n agree on a random feature is the share of features
they share, so the two interact with probability equal to their similarity.
Only the picked site changes.  Events are done one at a time.

One step of a run is N events (N sites), the source's "events per site".
After each step the engine counts the cultural regions (connected sets of
sites with identical cultures), the cultural zones (connected sets in which
neighbouring sites share at least one feature) and the links whose two ends
can still interact (they share some but not all features).  With no such
link nothing can change any more and the run ends.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FeatureCopyRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState, generator

Ints = NDArray[np.int64]

#: largest number of features and of traits per feature accepted
MAX_FEATURES = 1_000
MAX_TRAITS = 1_000_000_000


@njit(cache=True, nogil=True)
def run_events(indptr: Ints, indices: Ints, culture: Ints, n_events: int,
               rng: NDArray[np.uint64]) -> tuple[int, int]:
    """Do ``n_events`` events in place.  Returns the number of events that
    changed a trait and the index (from 1) of the last such event, 0 if none."""
    n, f = culture.shape
    changed = 0
    last = 0
    for e in range(n_events):
        s = randint(rng, n)
        degree = indptr[s + 1] - indptr[s]
        if degree == 0:
            continue
        other = indices[indptr[s] + randint(rng, degree)]
        g = randint(rng, f)
        if culture[s, g] != culture[other, g]:
            continue
        differ = 0
        for k in range(f):
            if culture[s, k] != culture[other, k]:
                differ += 1
        if differ == 0:
            continue
        pick = randint(rng, differ)
        for k in range(f):
            if culture[s, k] != culture[other, k]:
                if pick == 0:
                    culture[s, k] = culture[other, k]
                    break
                pick -= 1
        changed += 1
        last = e + 1
    return changed, last


@njit(cache=True, nogil=True)
def _find(parent: Ints, i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True, nogil=True)
def survey(indptr: Ints, indices: Ints, culture: Ints, region: Ints) -> tuple[int, int, int, int]:
    """Count regions, zones and links that can still change; label the regions.

    Returns (regions, zones, active links, size of the largest region) and
    writes into ``region`` a label per site, numbered from 0 in order of the
    first site of each region.
    """
    n, f = culture.shape
    same = np.arange(n)
    zone = np.arange(n)
    active = 0
    for u in range(n):
        for j in range(indptr[u], indptr[u + 1]):
            v = indices[j]
            if v <= u:
                continue
            shared = 0
            for k in range(f):
                if culture[u, k] == culture[v, k]:
                    shared += 1
            if shared == 0:
                continue
            a, b = _find(zone, u), _find(zone, v)
            if a != b:
                zone[b] = a
            if shared == f:
                a, b = _find(same, u), _find(same, v)
                if a != b:
                    same[b] = a
            else:
                active += 1
    regions = 0
    zones = 0
    size = np.zeros(n, np.int64)
    label = np.full(n, -1, np.int64)
    largest = 0
    for u in range(n):
        root = _find(same, u)
        if label[root] < 0:
            label[root] = regions
            regions += 1
        region[u] = label[root]
        size[root] += 1
        if size[root] > largest:
            largest = size[root]
        if _find(zone, u) == u:
            zones += 1
    return regions, zones, active, largest


class FeatureCopyEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.FeatureCopyRule` (see the module docstring)."""

    code = "E1"
    #: steps are events per site; the source reports "a little more than 100,000 events" per
    #: site for its largest territory (100 x 100 sites)
    default_max_steps = 200_000
    time_label = "Events per site"
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FeatureCopyRule)
        for name, top in ((rule.features, MAX_FEATURES), (rule.traits, MAX_TRAITS)):
            value = float(params[name])
            if value != int(value) or not 1 <= value <= top:
                raise ValueError(f"{spec.id}: {name} must be a whole number between 1 and {top}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, FeatureCopyRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights "
                             "(a site picks one of its neighbours with equal chances)")
        return {"indptr": graph.indptr.astype(np.int64), "indices": graph.indices.astype(np.int64),
                "features": int(params[rule.features]), "traits": int(params[rule.traits])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("regions", "zones", "links that can still change")

    def _survey(self, state: SteppedState) -> None:
        c, d = state.compiled.data, state.data
        d["regions"], d["zones"], d["active"], d["largest"] = (
            int(x) for x in survey(c["indptr"], c["indices"], d["culture"], d["region"]))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = int(state.compiled.graph.n_nodes)
        f, q = c["features"], c["traits"]
        gen = generator(state.seed)
        if init.mode == "values":
            # an explicit start: the traits site by site, F numbers per site
            given = np.asarray(init.values if init.values is not None else [], np.float64)
            if given.size != n * f or np.any(given != np.floor(given)) or np.any((given < 0) | (given >= q)):
                raise ValueError(f"{state.compiled.spec.id}: initial values must be {n} x {f} whole "
                                 f"numbers from 0 to {q - 1} (the traits of every site in turn)")
            culture = given.astype(np.int64).reshape(n, f)
        else:
            culture = gen.integers(0, q, size=(n, f), dtype=np.int64)
        state.data.update(culture=culture, initial=culture.copy(), region=np.zeros(n, np.int64),
                          rng=seed_state(np.uint64(gen.integers(0, 2**63))), changes=0, events=0,
                          last_change=0)
        self._survey(state)
        state.data["initial_regions"] = state.data["regions"]
        if state.data["active"] == 0:
            state.stop_reason = "absorbed"

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["regions"]), float(d["zones"]), float(d["active"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = int(d["culture"].shape[0])
        changed, last = run_events(c["indptr"], c["indices"], d["culture"], n, d["rng"])
        if changed:
            d["changes"] += int(changed)
            d["last_change"] = d["events"] + int(last)
            self._survey(state)
        d["events"] += n
        state.time = float(state.step + 1)
        return "absorbed" if d["active"] == 0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = int(d["culture"].shape[0])
        return {"n_sites": n, "regions": int(d["regions"]), "zones": int(d["zones"]),
                "initial_regions": int(d["initial_regions"]),
                "links_that_can_change": int(d["active"]),
                "stable": int(d["active"] == 0),
                "largest_region_share": d["largest"] / n,
                "events": int(d["events"]), "trait_changes": int(d["changes"]),
                "last_change_event": int(d["last_change"]),
                "last_change_events_per_site": d["last_change"] / n}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        out: dict[str, NDArray[Any]] = {"region": d["region"].copy()}
        for k in range(min(int(d["culture"].shape[1]), 20)):
            out[f"feature_{k + 1}"] = d["culture"][:, k].copy()
        return out
