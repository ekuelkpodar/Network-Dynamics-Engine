"""Engine E8, cascades of reactions that can no longer carry a steady flux.

Executes :class:`~unde.spec.FluxCascadeRule` (Smart, Amaral, Ottino 2008).
The network is directed and two-sided: nodes 0 .. M-1 are metabolites, the
others are reaction nodes.  An arc metabolite -> reaction means the reaction
consumes the metabolite, an arc reaction -> metabolite that it produces it.

A metabolite can be held at a steady non-zero concentration only if at least
one present reaction produces it and at least one consumes it.  The run
removes one or more reactions and then repeats two stages until nothing
changes; one step is one pass through both:

1. every metabolite left without a producer or without a consumer is deleted;
2. every reaction node linked to a deleted metabolite is deleted.

Metabolites that have no producer or no consumer in the intact network, and
those the caller lists, are reservoirs: the criterion does not apply to them.

A reversible reaction is a pair of reaction nodes whose arcs are mirror images
of each other (a forward and a reverse half).  When the only present producer,
or the only present consumer, of a metabolite is one half of such a pair, the
reaction must run in that direction and the other half is deleted, during
stage 1.  A reaction counts as lost when none of its nodes is left.

Before any removal the same two stages are applied to the intact network, so
that reversible reactions whose direction the network fixes are already
reduced to one half; what a run reports is the further loss.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FluxCascadeRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: node states
PRESENT, REMOVED, LOST, HALF_DELETED, INOPERATIVE = 0, 1, 2, 3, 4


def mirror_pairs(graph: Any, metabolites: int) -> NDArray[np.int64]:
    """For every node, the reaction node whose arcs are the exact mirror image
    of its own (same metabolites, every arc reversed), or -1.  Each node is
    paired at most once; among several candidates the lowest-numbered free one
    is taken."""
    n = graph.n_nodes
    partner = np.full(n, -1, np.int64)
    free: dict[tuple[tuple[int, ...], tuple[int, ...]], list[int]] = {}
    for r in range(metabolites, n):
        consumed = tuple(sorted(int(m) for m in graph.in_indices[graph.in_indptr[r]:graph.in_indptr[r + 1]]))
        produced = tuple(sorted(int(m) for m in graph.indices[graph.indptr[r]:graph.indptr[r + 1]]))
        if consumed == produced:
            continue  # its own mirror image: not a pair
        waiting = free.get((produced, consumed))
        if waiting:
            other = waiting.pop(0)
            partner[r], partner[other] = other, r
        else:
            free.setdefault((consumed, produced), []).append(r)
    return partner


@njit(cache=True)
def _delete_reaction(r, out_ptr, out_idx, in_ptr, in_idx, alive, producers, consumers):  # type: ignore[no-untyped-def]
    alive[r] = False
    for j in range(out_ptr[r], out_ptr[r + 1]):
        producers[out_idx[j]] -= 1
    for j in range(in_ptr[r], in_ptr[r + 1]):
        consumers[in_idx[j]] -= 1


@njit(cache=True)
def _round(n_met, out_ptr, out_idx, in_ptr, in_idx, partner, exempt, alive, producers,  # type: ignore[no-untyped-def]
           consumers, codes, lost_at, step, lost_code, half_code, mark):
    """One pass: stage 1 for all metabolites at once (deletions and fixed
    directions decided from the state at the start of the pass), then stage 2.
    Returns the number of nodes deleted."""
    n = alive.shape[0]
    mark[:] = 0
    changed = 0
    for m in range(n_met):
        if not alive[m] or exempt[m]:
            continue
        if producers[m] == 0 or consumers[m] == 0:
            mark[m] = 1
            continue
        if producers[m] == 1:
            for j in range(in_ptr[m], in_ptr[m + 1]):
                h = in_idx[j]
                if alive[h]:
                    if partner[h] >= 0 and alive[partner[h]]:
                        mark[partner[h]] = 2
                    break
        if consumers[m] == 1:
            for j in range(out_ptr[m], out_ptr[m + 1]):
                h = out_idx[j]
                if alive[h]:
                    if partner[h] >= 0 and alive[partner[h]]:
                        mark[partner[h]] = 2
                    break
    # stage 1: metabolites go, and with them their arcs
    for m in range(n_met):
        if mark[m] == 1:
            alive[m] = False
            codes[m] = lost_code
            lost_at[m] = step
            changed += 1
    for r in range(n_met, n):
        if mark[r] == 2 and alive[r]:
            _delete_reaction(r, out_ptr, out_idx, in_ptr, in_idx, alive, producers, consumers)
            codes[r] = half_code
            lost_at[r] = step
            changed += 1
    # stage 2: every reaction node linked to a metabolite deleted in this pass
    for m in range(n_met):
        if mark[m] != 1:
            continue
        for ptr, idx in ((in_ptr, in_idx), (out_ptr, out_idx)):
            for j in range(ptr[m], ptr[m + 1]):
                r = idx[j]
                if alive[r]:
                    _delete_reaction(r, out_ptr, out_idx, in_ptr, in_idx, alive, producers, consumers)
                    codes[r] = lost_code
                    lost_at[r] = step
                    changed += 1
    return changed


def _reactions_present(alive: NDArray[np.bool_], reaction_of: NDArray[np.int64], n_reactions: int,
                       n_met: int) -> NDArray[np.bool_]:
    """Per reaction: whether at least one of its nodes is present."""
    present = np.zeros(n_reactions, np.bool_)
    present[reaction_of[n_met:][alive[n_met:]]] = True
    return present


class FluxCascadeEngine(SteppedEngine):
    """Engine E8 for :class:`~unde.spec.FluxCascadeRule`."""

    code = "E8"
    default_max_steps = 10_000_000
    time_label = "Round"
    allow_directed = True
    needs_directed = True
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FluxCascadeRule)
        m = float(params[rule.metabolites])
        if m != int(m) or m < 1:
            raise ValueError(f"{spec.id}: {rule.metabolites} must be a whole number of at least 1")
        listed = np.asarray(params[rule.reservoirs], np.float64)
        if np.any(listed != np.floor(listed)) or np.any(listed < -1) or (listed.size > 1 and np.any(listed < 0)):
            raise ValueError(f"{spec.id}: {rule.reservoirs} must list node numbers, or be -1 alone for none")
        if np.any(listed >= m):
            raise ValueError(f"{spec.id}: {rule.reservoirs} must be metabolites (node numbers below {int(m)})")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, FluxCascadeRule)
        n, n_met = graph.n_nodes, int(params[rule.metabolites])
        if n_met >= n:
            raise ValueError(f"{spec.id}: the network has {n} nodes, so {n_met} metabolites leave no reaction")
        src = np.repeat(np.arange(n), np.diff(graph.indptr))
        if np.any((src < n_met) == (graph.indices < n_met)):
            raise ValueError(f"{spec.id}: every arrow must join a metabolite (nodes 0 to {n_met - 1}) and a "
                             f"reaction (nodes {n_met} to {n - 1}); this network has arrows between two "
                             "metabolites or two reactions")
        out_ptr, out_idx = graph.indptr, graph.indices.astype(np.int64)
        in_ptr, in_idx = graph.in_indptr, graph.in_indices.astype(np.int64)
        partner = (mirror_pairs(graph, n_met) if params[rule.reversible] == "mirror-pairs"
                   else np.full(n, -1, np.int64))
        # reactions: a pair of halves is one reaction
        reaction_of = np.full(n, -1, np.int64)
        count = 0
        for r in range(n_met, n):
            if reaction_of[r] < 0:
                reaction_of[r] = count
                if partner[r] >= 0:
                    reaction_of[partner[r]] = count
                count += 1
        producers = np.diff(in_ptr).astype(np.int64)
        consumers = np.diff(out_ptr).astype(np.int64)
        producers[n_met:] = 0
        consumers[n_met:] = 0
        exempt = np.zeros(n, np.bool_)
        exempt[:n_met] = (producers[:n_met] == 0) | (consumers[:n_met] == 0)
        listed = np.asarray(params[rule.reservoirs], np.float64).astype(np.int64)
        exempt[listed[listed >= 0]] = True
        # the intact network, with fixed directions and their consequences taken out
        alive = np.ones(n, np.bool_)
        codes = np.zeros(n, np.int8)
        lost_at = np.zeros(n, np.int64)
        mark = np.zeros(n, np.int8)
        while _round(n_met, out_ptr, out_idx, in_ptr, in_idx, partner, exempt, alive, producers,
                     consumers, codes, lost_at, 0, INOPERATIVE, HALF_DELETED, mark):
            pass
        present = _reactions_present(alive, reaction_of, count, n_met)
        if not present.any():
            raise ValueError(f"{spec.id}: no reaction of this network can carry a steady flux")
        return {"n_met": n_met, "out_ptr": out_ptr, "out_idx": out_idx, "in_ptr": in_ptr, "in_idx": in_idx,
                "partner": partner, "reaction_of": reaction_of, "n_reactions": count, "exempt": exempt,
                "alive": alive, "codes": codes, "producers": producers, "consumers": consumers,
                "present": present, "n_viable": int(np.count_nonzero(alive[:n_met] & ~exempt[:n_met]))}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("present", "removed", "lost", "half deleted (direction fixed)", "inoperative from the start")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("reactions_present", "reactions_lost", "metabolites_lost")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, n_met = state.compiled.graph.n_nodes, c["n_met"]
        if init.mode == "nodes":
            if not init.nodes:
                raise ValueError("list at least one reaction node to remove")
            nodes = np.asarray(init.nodes, np.int64)
            if np.any(nodes < n_met) or np.any(nodes >= n):
                raise ValueError(f"the nodes to remove must be reaction nodes ({n_met} to {n - 1})")
            reactions = np.unique(c["reaction_of"][nodes])
            if not c["present"][reactions].all():
                raise ValueError("a listed reaction is inoperative before any removal")
        elif init.mode == "random":
            candidates = np.flatnonzero(c["present"])
            if init.count > candidates.size:
                raise ValueError(f"cannot remove {init.count} reactions: {candidates.size} are operative")
            reactions = np.sort(generator(state.seed).choice(candidates, size=init.count, replace=False))
        else:
            raise ValueError(f"init mode {init.mode!r} is not available for this model")
        alive = c["alive"].copy()
        producers, consumers = c["producers"].copy(), c["consumers"].copy()
        codes = c["codes"].copy()
        removed = np.isin(c["reaction_of"], reactions) & alive
        removed[:n_met] = False
        for r in np.flatnonzero(removed):
            _delete_reaction(int(r), c["out_ptr"], c["out_idx"], c["in_ptr"], c["in_idx"], alive,
                             producers, consumers)
        codes[removed] = REMOVED
        state.codes = codes
        state.data.update(alive=alive, producers=producers, consumers=consumers,
                          lost_at=np.zeros(n, np.int64), mark=np.zeros(n, np.int8),
                          n_removed=int(reactions.size))

    def _counts(self, state: SteppedState) -> tuple[int, int]:
        """Reactions and metabolites lost since the start, the removed reactions included."""
        c, alive = state.compiled.data, state.data["alive"]
        n_met = c["n_met"]
        present = _reactions_present(alive, c["reaction_of"], c["n_reactions"], n_met)
        reactions = int(np.count_nonzero(c["present"])) - int(np.count_nonzero(present))
        metabolites = int(np.count_nonzero(c["alive"][:n_met])) - int(np.count_nonzero(alive[:n_met]))
        return reactions, metabolites

    def _row(self, state: SteppedState) -> list[float]:
        reactions, metabolites = self._counts(state)
        return [float(np.count_nonzero(state.compiled.data["present"]) - reactions), float(reactions),
                float(metabolites)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        changed = _round(c["n_met"], c["out_ptr"], c["out_idx"], c["in_ptr"], c["in_idx"], c["partner"],
                         c["exempt"], d["alive"], d["producers"], d["consumers"], state.codes, d["lost_at"],
                         state.step + 1, LOST, HALF_DELETED, d["mark"])
        state.time = float(state.step + 1)
        return None if changed else "absorbed"

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        reactions, metabolites = self._counts(state)
        operative = int(np.count_nonzero(c["present"]))
        return {"damage": reactions, "damage_fraction": reactions / operative,
                "n_removed": state.data["n_removed"], "metabolites_lost": metabolites,
                "rounds": max(state.step - 1, 0) if state.stop_reason == "absorbed" else state.step,
                "n_reactions": c["n_reactions"], "n_operative_reactions": operative,
                "n_metabolites": c["n_met"], "n_reservoirs": int(np.count_nonzero(c["exempt"])),
                "n_viable_metabolites": c["n_viable"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        # lost_at: the round in which the node was deleted; 0: present, removed at the start or
        # inoperative from the start
        return {"final_state": state.codes.copy(), "lost_at": state.data["lost_at"].copy()}
