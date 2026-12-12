"""Engine E7: load redistribution.

Executes :class:`~unde.spec.LoadRule` specs here and hands
:class:`~unde.spec.SandpileRule` specs to :mod:`unde.engines.e7_sandpile`.

For ``LoadRule``: after every round of failures the loads are recomputed on
what is left of the network by a structural routine
(:func:`unde.engines.structural.shortest_path_load`), so this engine is a
composition: its own failure rule around another engine's kernels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LoadRule, ModelSpec, SandpileRule
from . import structural as sk
from .base import BatchOutput, Compiled
from .e7_sandpile import Sandpile
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: a node fails when load > capacity * (1 + RTOL).  The margin only absorbs
#: floating-point noise between two computations of what is mathematically the
#: same load; without it a tolerance of exactly 0 would produce spurious failures.
RTOL = 1e-9

_SANDPILE = Sandpile()


class LoadEngine(SteppedEngine):
    """Engine E7."""

    code = "E7"
    default_max_steps = 1_000_000
    time_label = "Round"
    threaded = False  # the load kernel is itself parallel
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        if isinstance(rule, SandpileRule):
            _SANDPILE.check_params(spec, params, rule)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        if isinstance(rule, SandpileRule):
            return _SANDPILE._check(spec, graph, params, rule)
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
        if isinstance(rule, SandpileRule):
            return _SANDPILE.state_names(rule)
        return ("removed at start", "overloaded", "working")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if isinstance(compiled.rule, SandpileRule):
            return _SANDPILE.series_names(compiled)
        return (*self.states(compiled), "largest component")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        if isinstance(state.compiled.rule, SandpileRule):
            return _SANDPILE._begin(state, init)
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
        if isinstance(state.compiled.rule, SandpileRule):
            return _SANDPILE._row(state)
        assert state.codes is not None
        return [*(float(x) for x in np.bincount(state.codes, minlength=3)), float(state.data["largest"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        if isinstance(state.compiled.rule, SandpileRule):
            return _SANDPILE._step(state, stop)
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
        if isinstance(state.compiled.rule, SandpileRule):
            return _SANDPILE.scalars(state)
        c, d = state.compiled, state.data
        assert state.codes is not None
        failed = int(np.count_nonzero(state.codes == 1))
        return {"n_nodes": c.graph.n_nodes, "G": d["largest"] / c.data["largest0"],
                "largest_component": int(d["largest"]), "n_overloaded": failed,
                "n_rounds": int(d["rounds"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        if isinstance(state.compiled.rule, SandpileRule):
            return _SANDPILE.node(state)
        c, d = state.compiled, state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_load": c.data["load0"],
                "capacity": c.data["capacity"], "final_load": d["load"]}

    def _one(self, compiled: Compiled, init: InitSpec, seed: int, stop: StopSpec) -> tuple[dict[str, Any], int]:
        if isinstance(compiled.rule, SandpileRule):
            return _SANDPILE._one(compiled, init, seed, stop)
        return super()._one(compiled, init, seed, stop)

    def run_batch(self, compiled: Compiled, init: InitSpec, seeds: NDArray[np.uint64], stop: StopSpec,
                  *, n_grid: int = 0, keep_series: bool = False, keep_node_times: bool = False) -> BatchOutput:
        if isinstance(compiled.rule, SandpileRule) and seeds.size >= 4 * compiled.data["piles"]:
            _SANDPILE.prepare_all(compiled)  # nearly every array will be drawn: build them together
        return super().run_batch(compiled, init, seeds, stop, n_grid=n_grid, keep_series=keep_series,
                                 keep_node_times=keep_node_times)
