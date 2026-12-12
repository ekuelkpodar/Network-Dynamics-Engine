"""Engine E1, group updates: discrete node states changed a whole group at a time.

Executes :class:`~unde.spec.GroupUpdateRule` specs on a
:class:`~unde.substrates.higher_order.Hypergraph`.  It shares the engine code
E1 (discrete-state update) with the event-driven compartmental engine in
:mod:`unde.engines.e1_discrete`; :func:`unde.engines.engine_for` picks the
implementation from the kind of rule.

One step of the ``majority`` update (Galam 2002): the opinions are shuffled
uniformly at random over the nodes (people move between gatherings), then every
hyperedge is examined once and all its members take the opinion of more than
half of them, or the rule's tie opinion when the hyperedge is split in half.
The hypergraph is used as the set of meeting places: each node is a seat, each
hyperedge a place, and a node's state is the opinion of whoever sits there
after the discussion.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import GroupUpdateRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator


class GroupUpdateEngine(SteppedEngine):
    """Engine E1 for group updates.  The initial nodes hold ``states[1]``."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Cycle"
    substrate_kinds = ("higher-order",)
    init_modes = ("random", "nodes")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, GroupUpdateRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the hypergraph has no nodes")
        if not graph.is_partition():
            raise ValueError(f"{spec.id}: every node must belong to exactly one group "
                             "(build the hypergraph with 'gatherings' or 'equal_groups')")
        sizes = graph.sizes
        if int(sizes.max()) < 2:
            raise ValueError(f"{spec.id}: every group has a single member, so nothing can change")
        return {"sizes": sizes, "starts": graph.edge_ptr[:-1], "members": graph.edge_nodes,
                "tie_wins": rule.tie == rule.states[1]}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, GroupUpdateRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        rng = generator(state.seed)
        codes = np.zeros(n, np.int8)
        codes[choose_nodes(init, n, rng)] = 1
        state.codes = codes
        up = int(codes.sum())
        state.data.update(rng=rng, up=up, initial=codes.copy(),
                          consensus_at=0 if up in (0, n) else None)

    def _row(self, state: SteppedState) -> list[float]:
        up = state.data["up"]
        return [float(state.compiled.graph.n_nodes - up), float(up)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        n = codes.size
        state.time = float(state.step + 1)
        if d["consensus_at"] is not None:
            return "absorbed"
        # people move: a uniformly random assignment of the opinions to the seats
        seated = d["rng"].permutation(codes)
        # every group counts its members holding states[1] and decides
        twice = 2 * np.add.reduceat(seated[c["members"]].astype(np.int64), c["starts"])
        wins = (twice >= c["sizes"]) if c["tie_wins"] else (twice > c["sizes"])
        codes[c["members"]] = np.repeat(wins, c["sizes"])
        d["up"] = int(wins @ c["sizes"])
        if d["up"] in (0, n):
            d["consensus_at"] = state.step + 1
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        rule = state.compiled.rule
        n = state.compiled.graph.n_nodes
        up = d["up"]
        a, b = (s.replace(" ", "_") for s in rule.states)
        done = d["consensus_at"] is not None
        return {"n_nodes": n, f"final_{b}": up, f"final_{a}": n - up, "support": up / n,
                f"all_{b}": int(up == n), f"all_{a}": int(up == 0),
                "cycles": float(d["consensus_at"]) if done else float("nan")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"]}
