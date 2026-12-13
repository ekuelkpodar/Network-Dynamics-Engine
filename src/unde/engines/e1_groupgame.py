"""Engine E1, group games: a public goods game in the groups a network
defines, with imitation of better-paid neighbours.

Executes :class:`~unde.spec.GroupGameImitationRule`, the model of Santos,
Santos and Pacheco (Nature 454, 213 (2008)), on an undirected
:class:`~unde.substrates.static.StaticGraph`; link weights are ignored.  It
shares the engine code E1 with the other discrete-state engines;
:func:`unde.engines.engine_for` picks the implementation from the kind of rule.

Payoffs.  Node x and its k_x neighbours form the group centred on x.  With
``q_i`` the amount node i pays into each of its groups (0 for a defector,
``cost`` or ``cost / (k_i + 1)`` for a cooperator), the pot of group x is the
sum of ``q`` over its members, and every member receives ``r * pot /
(k_x + 1)``.  The payoff of node y is the sum of what it receives from its
k_y + 1 groups minus the ``(k_y + 1) q_y`` it paid.  With B the adjacency
matrix plus the identity this is ``B (r / (k + 1) * (B q)) - (k + 1) q``: two
sparse products per step.

Update (all nodes at once).  Node x draws a neighbour y uniformly at random
and, if ``P_y > P_x``, takes y's strategy with probability
``(P_y - P_x) / M``.

The normalisation M.  The payoff difference of two nodes is a linear function
of the strategies of all nodes, ``P_y - P_x = sum_i a_i s_i`` with s = 0 or 1,
so its largest possible size is ``max(sum of the positive a_i, minus the sum
of the negative a_i)``.  The coefficient ``a_i`` is ``r c_i`` times (the sum
of 1 / (k_g + 1) over the groups g that hold both i and y) minus (the same
for x), minus what y pays itself (for i = y), plus what x pays itself (for
i = x).  :func:`_pair_bounds` computes this exactly for every link when the
model is compiled; the work is the number of (link, group of an end node,
member of the group) triples and is capped (:data:`MOST_PAIR_WORK`).  With
the ``population`` normalisation every link uses the largest of these values.

A run is *absorbed* when no node has a neighbour with another strategy and a
higher payoff: payoffs then stay as they are and nothing can change any more
(in particular when all nodes hold the same strategy).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import GroupGameImitationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

DEFECT, COOPERATE = 0, 1

#: generations over which the share of cooperators is averaged (the source's Methods)
AVERAGE_WINDOW = 2000
#: most (link, group, member) triples visited when the normalisation is computed
MOST_PAIR_WORK = 400_000_000


@njit(cache=True, nogil=True)
def _pair_bounds(indptr, indices, share, give, own, out):  # type: ignore[no-untyped-def]
    """For every stored link (x, y): the largest size of P_y - P_x over all strategies.

    ``share[g]`` is 1 / (size of group g), ``give[i]`` is r times what a
    cooperating i pays per game and ``own[i]`` what it pays in all its games.
    """
    n = indptr.shape[0] - 1
    a = np.zeros(n)
    seen = np.zeros(n, np.bool_)
    touched = np.empty(n, np.int64)
    for x in range(n):
        for e in range(indptr[x], indptr[x + 1]):
            y = indices[e]
            m = 0
            for side in range(2):
                centre = y if side == 0 else x
                sign = 1.0 if side == 0 else -1.0
                # the groups the node belongs to: its own and its neighbours'
                for j in range(indptr[centre] - 1, indptr[centre + 1]):
                    g = centre if j < indptr[centre] else indices[j]
                    w = sign * share[g]
                    for h in range(indptr[g] - 1, indptr[g + 1]):
                        i = g if h < indptr[g] else indices[h]
                        if not seen[i]:
                            seen[i] = True
                            touched[m] = i
                            m += 1
                        a[i] += w
            pos = 0.0
            neg = 0.0
            for t in range(m):
                i = touched[t]
                v = a[i] * give[i]
                if i == y:
                    v -= own[i]
                elif i == x:
                    v += own[i]
                if v > 0.0:
                    pos += v
                else:
                    neg -= v
                a[i] = 0.0
                seen[i] = False
            out[e] = max(pos, neg)


class GroupGameEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.GroupGameImitationRule`.  The initial nodes cooperate."""

    code = "E1"
    #: the source's runs: a transient of 10^5 generations, then 2000 averaged
    default_max_steps = 102_000
    time_label = "Generations"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GroupGameImitationRule)
        if not float(params[rule.enhancement]) >= 0.0:
            raise ValueError(f"{spec.id}: {rule.enhancement} must not be negative")
        if not float(params[rule.cost]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.cost} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, GroupGameImitationRule)
        n = graph.n_nodes
        src = np.repeat(np.arange(n), np.diff(graph.indptr))
        dst = np.asarray(graph.indices, np.int64)
        keep = src != dst  # a node is a member of its own group once, with or without a self-link
        # links count once each whatever their weight
        adjacency = sp.csr_array((np.ones(int(keep.sum())), (src[keep], dst[keep])), shape=(n, n))
        adjacency.sum_duplicates()
        adjacency.sort_indices()
        adjacency.data[:] = 1.0
        if adjacency.nnz == 0:
            raise ValueError(f"{spec.id}: the network has no links")
        indptr = np.ascontiguousarray(adjacency.indptr, np.int64)
        indices = np.ascontiguousarray(adjacency.indices, np.int64)
        degree = np.diff(indptr).astype(np.float64)
        size = degree + 1.0
        # members of all groups of a node, and that summed over the two ends of every link
        members = size + adjacency @ size
        work = 2.0 * float(degree @ members)
        if work > MOST_PAIR_WORK:
            raise ValueError(f"{spec.id}: the network is too large or too dense for the exact "
                             f"normalisation of the imitation probabilities (about {work:.3g} "
                             f"operations; at most {MOST_PAIR_WORK:.3g})")
        r, c = float(params[rule.enhancement]), float(params[rule.cost])
        each = c / size if str(params[rule.contribution]) == "per-individual" else np.full(n, c)
        bound = np.zeros(indices.size)
        _pair_bounds(indptr, indices, 1.0 / size, r * each, size * each, bound)
        pair_bound = bound.copy()
        if str(params[rule.normalisation]) == "population":
            bound[:] = bound.max()
        closed = (adjacency + sp.eye_array(n, format="csr")).tocsr()
        return {"indptr": indptr, "indices": indices, "degree": degree.astype(np.int64), "size": size,
                "each": each, "closed": closed, "r": r, "bound": bound, "pair_bound": pair_bound,
                "source": np.repeat(np.arange(n), np.diff(indptr))}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, GroupGameImitationRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "average payoff")

    def payoffs(self, compiled: Compiled, codes: NDArray[Any]) -> NDArray[np.float64]:
        """The accumulated payoff of every node when the strategies are ``codes``."""
        c = compiled.data
        q = c["each"] * (np.asarray(codes) == COOPERATE)
        out: NDArray[np.float64] = c["closed"] @ (c["r"] / c["size"] * (c["closed"] @ q)) - c["size"] * q
        return out

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        rng = generator(state.seed)
        codes = np.zeros(n, np.int8)
        codes[choose_nodes(init, n, rng)] = COOPERATE
        state.codes = codes
        state.data.update(rng=rng, initial=codes.copy(), payoff=self.payoffs(state.compiled, codes),
                          changes=0)

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        n = state.compiled.graph.n_nodes
        cooperators = int(state.codes.sum())
        return [float(n - cooperators), float(cooperators), float(state.data["payoff"].mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        payoff = d["payoff"]
        src, dst = c["source"], c["indices"]
        if not np.any((codes[src] != codes[dst]) & (payoff[dst] > payoff[src])):
            return "absorbed"
        n = codes.size
        rng = d["rng"]
        degree = c["degree"]
        # one neighbour per node, uniformly; nodes without neighbours keep their strategy
        pick = np.minimum((rng.random(n) * degree).astype(np.int64), np.maximum(degree - 1, 0))
        entry = np.minimum(c["indptr"][:-1] + pick, dst.size - 1)
        other = dst[entry]
        gain = np.where(degree > 0, payoff[other] - payoff, 0.0)
        bound = c["bound"][entry]
        chance = np.divide(gain, bound, out=np.zeros(n), where=(gain > 0.0) & (bound > 0.0))
        adopt = rng.random(n) < chance
        new = np.where(adopt, codes[other], codes).astype(np.int8)
        d["changes"] += int(np.count_nonzero(new != codes))
        state.codes = new
        d["payoff"] = self.payoffs(state.compiled, new)
        state.time += 1.0
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        assert state.codes is not None
        c, d = state.compiled.data, state.data
        defector, cooperator = (s.replace(" ", "_") for s in state.compiled.rule.states)
        n = state.compiled.graph.n_nodes
        cooperators = int(state.codes.sum())
        share = cooperators / n
        if state.stop_reason == "absorbed" or not state.rows:
            average = share  # nothing changes any more: the share stays what it is
        else:
            average = float(np.mean([row[1] for row in state.rows[-AVERAGE_WINDOW:]])) / n
        mean_degree = float(c["degree"].mean())
        return {"n_nodes": n, f"final_{cooperator}": cooperators, f"final_{defector}": n - cooperators,
                "cooperator_fraction": share, "average_cooperator_fraction": average,
                "initial_cooperators": int(d["initial"].sum()),
                "all_cooperate": int(cooperators == n), "all_defect": int(cooperators == 0),
                "strategy_changes": int(d["changes"]),
                "total_payoff": float(d["payoff"].sum()), "average_payoff": float(d["payoff"].mean()),
                "largest_payoff": float(d["payoff"].max()),
                "mean_degree": mean_degree, "renormalised_factor": c["r"] / (mean_degree + 1.0),
                "generations": int(state.time)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"],
                "payoff": state.data["payoff"].copy()}
