"""Engine E10, network observability transitions (Yang, Wang and Motter,
Phys. Rev. Lett. 109 (2012) 258701).

Executes :class:`~unde.spec.ObservabilityRule`.  The engine draws a
configuration-model network (degrees i.i.d. from the chosen
distribution, half-edges matched at random, self-loops and repeated
links dropped), gives every node a uniform random number, and at step j
places a measurement unit (PMU) on every node whose number is below
phi_j, so the placements are nested as phi rises.  A PMU makes its node
directly observable and every neighbour indirectly observable; the
largest observable component (LOC) is the largest connected component of
the subgraph of observable nodes.  Its size is compared at every step
with the source's Eq. 3.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

from ..analytic_observability import (
    gamma_degrees,
    observability_loc,
    observability_moments,
    observability_threshold,
    poisson_degrees,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ObservabilityRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("nodes", "mean_degree", "variance", "max_fraction", "steps")


def configuration_model(pk: NDArray[np.float64], n: int,
                        rng: np.random.Generator) -> sp.csr_matrix:
    """A simple graph from the configuration model with degree distribution ``pk``."""
    deg = rng.choice(pk.size, size=n, p=pk)
    if deg.sum() % 2:
        deg[int(rng.integers(n))] += 1
    stubs = rng.permutation(np.repeat(np.arange(n), deg))
    a, b = stubs[0::2], stubs[1::2]
    keep = a != b
    adj = sp.coo_matrix((np.ones(int(keep.sum())), (a[keep], b[keep])), shape=(n, n)).tocsr()
    adj = adj + adj.T
    adj.data[:] = 1.0
    return adj.tocsr()


class ObservabilityEngine(SteppedEngine):
    """Engine E10 for observability transitions (see the module docstring)."""

    code = "E10"
    default_max_steps = 100_000
    time_label = "Fraction of nodes with a PMU"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: ObservabilityRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ObservabilityRule)
        v = self._values(params, rule)
        for name in ("nodes", "steps"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        pk = (poisson_degrees(v["mean_degree"]) if rule.poisson_degrees
              else gamma_degrees(v["mean_degree"], v["variance"]))
        return {**v, "n": int(v["nodes"]), "pk": pk, "threshold": observability_threshold(pk),
                "moments": observability_moments(pk)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("LOC size", "predicted LOC size", "observable fraction",
                "second largest component")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        adj = configuration_model(c["pk"], c["n"], rng)
        state.data.update(rng=rng, adj=adj, draw=rng.random(c["n"]), phi=0.0, loc=0.0,
                          predicted=0.0, observable=0.0, second=0.0, peak=(0.0, 0.0),
                          pmu=np.zeros(c["n"], bool), loc_mask=np.zeros(c["n"], bool))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["loc"], d["predicted"], d["observable"], d["second"]]

    def _measure(self, state: SteppedState) -> None:
        c, d = state.compiled.data, state.data
        n, adj = c["n"], d["adj"]
        pmu = d["draw"] < d["phi"]
        observable = pmu | (adj @ pmu.astype(np.float64) > 0)
        idx = np.flatnonzero(observable)
        loc = second = 0
        mask = np.zeros(n, bool)
        if idx.size:
            _, labels = connected_components(adj[idx][:, idx], directed=False)
            sizes = np.bincount(labels)
            order = np.argsort(sizes)[::-1]
            loc = int(sizes[order[0]])
            second = int(sizes[order[1]]) if sizes.size > 1 else 0
            mask[idx[labels == order[0]]] = True
        d.update(pmu=pmu, loc_mask=mask, loc=loc / n, second=second / n,
                 observable=float(observable.mean()),
                 predicted=observability_loc(c["pk"], d["phi"]))
        if second / n > d["peak"][1]:
            d["peak"] = (d["phi"], second / n)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        steps = int(c["steps"])
        d["phi"] = c["max_fraction"] * (state.step + 1) / steps
        self._measure(state)
        state.time = d["phi"]
        return "absorbed" if state.step + 1 >= steps else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        m = c["moments"]
        return {"n_nodes": c["n"], "n_links": int(d["adj"].nnz // 2), "phi": d["phi"],
                "loc_size": d["loc"], "predicted_loc_size": d["predicted"],
                "observable_fraction": d["observable"],
                "predicted_threshold": float(c["threshold"]),
                "measured_threshold": float(d["peak"][0]),
                "mean_degree": m["mean"], "degree_variance": m["variance"], "c": m["c"],
                "k3_over_k": m["k3_over_k"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"pmu": d["pmu"].astype(np.float64), "in_loc": d["loc_mask"].astype(np.float64)}
