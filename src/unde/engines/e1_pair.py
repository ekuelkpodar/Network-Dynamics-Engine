"""Engine E1, pair influence: a linked pair of nodes sets the states of the nodes next to it.

Executes :class:`~unde.spec.PairInfluenceRule` specs on a chain (a path graph).
It shares the engine code E1 (discrete-state update) with the event-driven
compartmental engine in :mod:`unde.engines.e1_discrete`;
:func:`unde.engines.engine_for` picks the implementation from the kind of rule.

One update (Sznajd-Weron and Sznajd 2000, rules r1 and r2): a link (u, v) of
the chain is drawn uniformly at random.  If u and v agree, the node on the
other side of u and the node on the other side of v take their state.  If they
disagree, the node on the other side of u takes the state of v and the node on
the other side of v takes the state of u (or, in the variant that keeps only
the first rule, nothing happens).  At an end of the chain the missing node is
skipped.  One step of the engine is N updates, N being the number of nodes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PairInfluenceRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator


@njit(cache=True, nogil=True)
def _pair_updates(codes: NDArray[np.int8], links: NDArray[np.int64], src: NDArray[np.int64],
                  dst: NDArray[np.int64], indptr: NDArray[np.int64], indices: NDArray[np.int32],
                  oppose: bool) -> None:
    """Apply the updates for the drawn ``links`` in order.

    The nodes changed are the neighbours of the pair outside the pair; on a
    chain they are different from both members, so reading the pair's states
    before writing is all the care the update needs.
    """
    for k in range(links.size):
        u = src[links[k]]
        v = dst[links[k]]
        su = codes[u]
        sv = codes[v]
        if su != sv and not oppose:
            continue
        # agreeing pair: su == sv, both sides take it; disagreeing pair: the far
        # side of u takes the state of v and the far side of v the state of u
        for q in range(indptr[u], indptr[u + 1]):
            w = indices[q]
            if w != v:
                codes[w] = sv
        for q in range(indptr[v], indptr[v + 1]):
            w = indices[q]
            if w != u:
                codes[w] = su


class PairInfluenceEngine(SteppedEngine):
    """Engine E1 for pair influence.  The initial nodes hold ``states[1]``."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Monte Carlo step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PairInfluenceRule)
        n = graph.n_nodes
        degree = np.diff(graph.indptr)
        chain = (n >= 3 and graph.n_edges == n - 1 and int(degree.max()) == 2
                 and int(np.count_nonzero(degree == 1)) == 2)
        if chain:  # n - 1 links and degrees 1, 2, ..., 2, 1: a chain unless it has a separate ring
            seen = np.zeros(n, bool)
            at, came = int(np.flatnonzero(degree == 1)[0]), -1
            while True:
                seen[at] = True
                onward = [int(w) for w in graph.indices[graph.indptr[at]:graph.indptr[at + 1]] if w != came]
                if not onward:
                    break
                at, came = onward[0], at
            chain = bool(seen.all())
        if not chain:
            raise ValueError(f"{spec.id}: the network must be a chain with two free ends and at least "
                             "three nodes (build a 'path', or a one-dimensional lattice that is not periodic)")
        src = np.repeat(np.arange(n, dtype=np.int64), degree)
        dst = graph.indices.astype(np.int64)
        keep = src < dst
        return {"src": src[keep], "dst": dst[keep], "oppose": rule.disagreement == "oppose"}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, PairInfluenceRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "mean opinion")

    @staticmethod
    def _measure(state: SteppedState) -> None:
        """Count the nodes in ``states[1]`` and the links whose two ends agree."""
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        d["up"] = int(codes.sum())
        d["agreeing"] = int(np.count_nonzero(codes[c["src"]] == codes[c["dst"]]))

    def _fixed(self, state: SteppedState) -> bool:
        """No update can change anything: all links agree, or no link agrees,
        which on a chain is strict alternation.  (When disagreeing pairs do
        nothing, strict alternation is frozen too, but only a run that starts
        there is ever in it: every update that changes something leaves an
        agreeing pair behind.)"""
        c, d = state.compiled.data, state.data
        return bool(d["agreeing"] == c["src"].size or d["agreeing"] == 0)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        rng = generator(state.seed)
        codes = np.zeros(n, np.int8)
        codes[choose_nodes(init, n, rng)] = 1
        state.codes = codes
        state.data.update(rng=rng, initial=codes.copy())
        self._measure(state)
        state.data["fixed_at"] = 0 if self._fixed(state) else None

    def _row(self, state: SteppedState) -> list[float]:
        n = state.compiled.graph.n_nodes
        up = state.data["up"]
        return [float(n - up), float(up), (n - 2 * up) / n]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        g = state.compiled.graph
        codes = state.codes
        assert codes is not None
        state.time = float(state.step + 1)
        if d["fixed_at"] is not None:
            return "absorbed"
        links = d["rng"].integers(0, c["src"].size, size=g.n_nodes)
        _pair_updates(codes, links, c["src"], c["dst"], g.indptr, g.indices, c["oppose"])
        self._measure(state)
        if self._fixed(state):
            d["fixed_at"] = state.step + 1
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        rule = state.compiled.rule
        n = state.compiled.graph.n_nodes
        up = d["up"]
        a, b = (s.replace(" ", "_") for s in rule.states)
        done = d["fixed_at"] is not None
        return {"n_nodes": n, f"final_{b}": up, f"final_{a}": n - up, "mean_opinion": (n - 2 * up) / n,
                f"all_{b}": int(up == n), f"all_{a}": int(up == 0),
                "alternating": int(d["agreeing"] == 0),
                "steps_to_end": float(d["fixed_at"]) if done else float("nan")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"]}
