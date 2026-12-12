"""The efficiency cascade as run by engine E7.

Executes :class:`~unde.spec.EfficiencyRule` specs (Crucitti, Latora, Marchiori
2004).  Overloaded nodes stay in the network; the links of an overloaded node
lose efficiency, so traffic moves to other paths.  Every step recomputes the
most efficient paths of the whole network with
:func:`unde.engines.efficiency.efficient_path_load`.

Because a link returns to its initial efficiency as soon as its nodes are no
longer overloaded, a run need not come to rest: it can end in a repeating
cycle of states.  A run therefore ends (stop reason ``absorbed``) at the first
step whose link efficiencies are exactly those of an earlier step; from then
on everything repeats.  The reported efficiency is the mean over that cycle
(for a cycle of length 1, the resting value).
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import EfficiencyRule, ModelSpec
from . import efficiency as ef
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: a node is congested when load > capacity * (1 + RTOL); the margin absorbs
#: floating-point noise between two computations of the same load
RTOL = 1e-9

STATES = ("removed at start", "congested", "working")


def _digest(length: NDArray[np.float64]) -> bytes:
    """A fingerprint of the link lengths, to recognise a state that has occurred before."""
    return hashlib.blake2b(length.tobytes(), digest_size=16).digest()


class EfficiencyCascadeEngine(SteppedEngine):
    """Engine E7 for :class:`EfficiencyRule`."""

    code = "E7"
    #: runs normally end much earlier, when a state repeats; the source shows 50 steps (its Fig. 1)
    default_max_steps = 1000
    time_label = "Step"
    threaded = False  # the path kernel is itself parallel
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, EfficiencyRule)
        n = graph.n_nodes
        if n < 2:
            raise ValueError(f"{spec.id}: the network needs at least 2 nodes")
        if graph.weights is None:
            base = np.ones(graph.indices.shape[0], np.float64)
        else:
            base = np.asarray(graph.weights, np.float64)
            if np.any(base <= 0.0) or np.any(base > 1.0):
                raise ValueError(f"{spec.id}: link weights are the initial link efficiencies and must "
                                 "lie in (0, 1]")
        endpoints = params["endpoints"] == "counted"
        load0, total = ef.efficient_path_load(graph.indptr, graph.indices, 1.0 / base,
                                              np.ones(n, np.bool_), endpoints)
        return {"base": base, "load0": load0, "capacity": float(params[rule.tolerance]) * load0,
                "endpoints": endpoints, "efficiency0": total / (n * (n - 1.0))}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return STATES

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*STATES, "efficiency")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        n = c.graph.n_nodes
        if c.params["removal"] == "random":
            trigger = choose_nodes(init, n, generator(state.seed))
        else:
            if init.mode != "random":
                raise ValueError("a load-based removal chooses its own nodes; "
                                 "use init mode 'random' with a count")
            if init.count > n:
                raise ValueError("more initial nodes than nodes in the graph")
            # highest initial load first; equal loads in node order
            trigger = np.argsort(-c.data["load0"], kind="stable")[: init.count]
        state.codes = np.full(n, 2, np.int8)
        length = 1.0 / c.data["base"]
        state.data.update(alive=np.ones(n, np.bool_), trigger=np.asarray(trigger, np.int64),
                          length=length, load=c.data["load0"], efficiency=[c.data["efficiency0"]],
                          seen={_digest(length): 0}, cycle_start=-1)

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [*(float(x) for x in np.bincount(state.codes, minlength=3)),
                float(state.data["efficiency"][-1])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled, state.data
        g = c.graph
        n = g.n_nodes
        alive, codes = d["alive"], state.codes
        assert codes is not None
        state.time = float(state.step + 1)
        if state.step == 0:
            alive[d["trigger"]] = False
            codes[d["trigger"]] = 0
        load, total = ef.efficient_path_load(g.indptr, g.indices, d["length"], alive, c.data["endpoints"])
        d["load"] = load
        d["efficiency"].append(total / (n * (n - 1.0)))
        capacity = c.data["capacity"]
        over = alive & (load > capacity * (1.0 + RTOL))
        codes[alive] = 2
        codes[over] = 1
        factor = np.ones(n, np.float64)
        factor[over] = capacity[over] / load[over]
        d["length"] = ef.congested_lengths(g.indptr, g.indices, c.data["base"], factor)
        key = _digest(d["length"])
        if key in d["seen"]:
            # the efficiencies set after this step equal those set after step seen[key]:
            # steps seen[key] + 1 .. this one will repeat for ever
            d["cycle_start"] = d["seen"][key] + 1
            return "absorbed"
        d["seen"][key] = state.step + 1
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled, state.data
        assert state.codes is not None
        eff = np.asarray(d["efficiency"], np.float64)
        if d["cycle_start"] >= 0:
            window = eff[d["cycle_start"]:]
            period = int(window.size)
        else:  # no repeat found (yet): the later half of the steps taken
            window = eff[eff.size // 2:]
            period = 0
        e0 = float(c.data["efficiency0"])
        mean = float(window.mean())
        return {"n_nodes": c.graph.n_nodes, "efficiency_initial": e0, "efficiency": mean,
                "relative_efficiency": mean / e0 if e0 > 0 else float("nan"),
                "efficiency_low": float(window.min()), "efficiency_high": float(window.max()),
                "period": period, "n_congested": int(np.count_nonzero(state.codes == 1)),
                "n_steps": int(eff.size - 1)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled, state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_load": c.data["load0"],
                "capacity": c.data["capacity"], "final_load": d["load"]}
