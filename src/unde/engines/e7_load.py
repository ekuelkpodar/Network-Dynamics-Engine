"""Engine E7: load redistribution.

Executes :class:`~unde.spec.LoadRule` specs.  After every round of failures the
loads are recomputed on what is left of the network by a structural routine
(:func:`unde.engines.structural.shortest_path_load`), so this engine is a
composition: its own failure rule around another engine's kernels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LoadRule, ModelSpec
from . import structural as sk
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: a node fails when load > capacity * (1 + RTOL).  The margin only absorbs
#: floating-point noise between two computations of what is mathematically the
#: same load; without it a tolerance of exactly 0 would produce spurious failures.
RTOL = 1e-9


class LoadEngine(SteppedEngine):
    """Engine E7."""

    code = "E7"
    default_max_steps = 1_000_000
    time_label = "Round"
    threaded = False  # the load kernel is itself parallel
    substrate_kinds = ("static",)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LoadRule)
        n = graph.n_nodes
        alive = np.ones(n, np.bool_)
        endpoints = params["endpoints"] == "counted"
        load0 = sk.shortest_path_load(graph.indptr, graph.indices, alive, endpoints)
        _label, sizes = sk.components(graph.indptr, graph.indices, alive, np.zeros(n, np.int64))
        return {"load0": load0, "capacity": (1.0 + float(params[rule.tolerance])) * load0,
                "endpoints": endpoints, "largest0": sk.largest(sizes)}

    init_modes = ("random", "nodes")

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("removed at start", "overloaded", "working")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "largest component")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        g = c.graph
        n = g.n_nodes
        attack = c.params["attack"]
        if attack == "random":
            trigger = choose_nodes(init, n, generator(state.seed))
        else:
            if init.mode != "random":
                raise ValueError("an attack on the highest-ranked nodes chooses its own targets; "
                                 "use init mode 'random' with a count")
            score = c.data["load0"] if attack == "highest-load" else g.out_degree
            # highest first; equal scores in node order
            trigger = np.argsort(-np.asarray(score, np.float64), kind="stable")[: init.count]
        state.codes = np.full(n, 2, np.int8)
        state.data.update(alive=np.ones(n, np.bool_), pending=np.asarray(trigger, np.int64),
                          pending_code=0, largest=c.data["largest0"], rounds=0,
                          load=c.data["load0"], trigger=np.asarray(trigger, np.int64))

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [*(float(x) for x in np.bincount(state.codes, minlength=3)), float(state.data["largest"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled, state.data
        g = c.graph
        alive, codes = d["alive"], state.codes
        assert codes is not None
        state.time = float(state.step + 1)
        alive[d["pending"]] = False
        codes[d["pending"]] = d["pending_code"]
        if d["pending_code"] == 1:
            d["rounds"] += 1
        load = sk.shortest_path_load(g.indptr, g.indices, alive, c.data["endpoints"])
        _label, sizes = sk.components(g.indptr, g.indices, alive, np.zeros(g.n_nodes, np.int64))
        over = np.flatnonzero(alive & (load > c.data["capacity"] * (1.0 + RTOL)))
        d.update(load=load, largest=sk.largest(sizes), pending=over, pending_code=1)
        return "absorbed" if over.size == 0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled, state.data
        assert state.codes is not None
        failed = int(np.count_nonzero(state.codes == 1))
        return {"n_nodes": c.graph.n_nodes, "G": d["largest"] / c.data["largest0"],
                "largest_component": int(d["largest"]), "n_overloaded": failed,
                "n_rounds": int(d["rounds"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled, state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_load": c.data["load0"],
                "capacity": c.data["capacity"], "final_load": d["load"]}
