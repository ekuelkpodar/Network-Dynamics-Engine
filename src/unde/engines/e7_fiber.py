"""The fibre bundle as run by engine E7.

Executes :class:`~unde.spec.FiberBundleRule` specs.  Every node of the graph is
a fibre; the bundle carries a fixed load of ``stress`` per fibre.  One run draws
the breaking thresholds and then repeats: work out the stress on every intact
fibre, break every fibre whose stress has reached its threshold, until a step
breaks nothing (Pradhan, Hansen, Chakrabarti 2010, Sec. III.A.1 for equal
sharing, Sec. V.D.1 for local sharing on a network).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FiberBundleRule, ModelSpec
from . import structural as sk
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

STATES = ("intact", "broken")


@njit(cache=True, nogil=True)
def local_load_factors(indptr, indices, broken):  # type: ignore[no-untyped-def]
    """Load concentration factor of every intact node under local sharing.

    The broken nodes fall into connected clusters.  A cluster of m broken nodes
    that has k intact nodes next to it hands each of them m / k times the
    applied stress, so an intact node carries 1 + the sum of m / k over the
    clusters it touches.  Broken nodes get 0.  The load of a cluster with no
    intact node next to it is carried by nobody.
    """
    n = indptr.shape[0] - 1
    label, sizes = sk.components(indptr, indices, broken, np.zeros(n, np.int64))
    n_comp = sizes.shape[0]
    takers = np.zeros(n_comp, np.int64)
    mark = np.full(n_comp, -1, np.int64)
    for i in range(n):
        if broken[i]:
            continue
        for j in range(indptr[i], indptr[i + 1]):
            v = indices[j]
            if broken[v] and mark[label[v]] != i:
                mark[label[v]] = i
                takers[label[v]] += 1
    mark[:] = -1
    factor = np.zeros(n, np.float64)
    for i in range(n):
        if broken[i]:
            continue
        f = 1.0
        for j in range(indptr[i], indptr[i + 1]):
            v = indices[j]
            if broken[v] and mark[label[v]] != i:
                mark[label[v]] = i
                f += sizes[label[v]] / takers[label[v]]
        factor[i] = f
    return factor


class FiberBundleEngine(SteppedEngine):
    """Engine E7 for :class:`FiberBundleRule`."""

    code = "E7"
    default_max_steps = 10_000_000  # a run needs at most one step per fibre, plus one
    time_label = "Step"
    threaded = True
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FiberBundleRule)
        for name in (rule.stress, rule.scale, rule.index):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be greater than 0")

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return STATES

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return STATES

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        rule = c.rule
        assert isinstance(rule, FiberBundleRule)
        n = c.graph.n_nodes
        rng = generator(state.seed)
        scale = float(c.params[rule.scale])
        if c.params[rule.thresholds] == "uniform":
            thr = scale * rng.random(n)
        else:
            thr = scale * rng.weibull(float(c.params[rule.index]), n)
        sigma = float(c.params[rule.stress])
        state.codes = np.zeros(n, np.int8)
        state.data.update(threshold=thr, broken=np.zeros(n, np.bool_), stress=np.full(n, sigma),
                          broken_step=np.full(n, np.nan), rounds=0, sigma=sigma,
                          local=c.params[rule.sharing] == "local")

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [float(x) for x in np.bincount(state.codes, minlength=2)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        g = state.compiled.graph
        broken = d["broken"]
        assert state.codes is not None
        state.time = float(state.step + 1)
        n = g.n_nodes
        n_intact = n - int(np.count_nonzero(broken))
        if n_intact == 0:
            return "absorbed"
        if d["local"]:
            stress = d["sigma"] * local_load_factors(g.indptr, g.indices, broken)
        else:
            stress = np.where(broken, 0.0, d["sigma"] * n / n_intact)
        d["stress"] = stress
        new = np.flatnonzero(~broken & (d["threshold"] <= stress))
        if new.size == 0:
            return "absorbed"
        broken[new] = True
        state.codes[new] = 1
        d["broken_step"][new] = state.time
        d["rounds"] += 1
        if new.size == n_intact:
            d["stress"] = np.zeros(n)
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = state.compiled.graph.n_nodes
        n_broken = int(np.count_nonzero(d["broken"]))
        return {"n_nodes": n, "surviving_fraction": (n - n_broken) / n, "n_broken": n_broken,
                "collapsed": int(n_broken == n), "n_steps": int(d["rounds"]),
                "largest_stress": float(d["stress"].max())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "threshold": d["threshold"],
                "stress": d["stress"], "broken_step": d["broken_step"]}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1
