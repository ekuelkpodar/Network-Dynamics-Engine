"""Engine E4, non-Bayesian social learning: agents mix the Bayesian update of
their own belief on a private signal with their neighbours' beliefs.

Executes :class:`~unde.spec.SocialLearningRule` specs on a
:class:`~unde.substrates.static.StaticGraph`, directed or not, with or without
link weights.  It shares the engine code E4 with the differential-equation
engine; :func:`unde.engines.engine_for` picks the implementation from the kind
of rule.

What is simulated.  There are K states of the world, one of them true.  Agent
i holds a belief mu_i (a probability for every state).  In every period each
agent sees a private signal, one of two, drawn independently of the other
agents and of the past, and then all agents update at once:

    mu_i(t+1)(s) = a_ii mu_i(t)(s) l_i(signal | s) / m_i  +  sum_j a_ij mu_j(t)(s),

m_i = sum_s mu_i(t)(s) l_i(signal | s) being the probability agent i gave to
the signal it saw.  A link from i to j means that i listens to j; a_ii is the
agent's self-reliance and a_ij = (1 - a_ii) w_ij / sum_k w_ik.  An agent that
listens to nobody has a_ii = 1.

Signals.  Agent i's marked state is 1 + (i mod (K - 1)).  Its signal is the
first of the two with probability ``marked`` if the state is its marked state
and ``other`` in any other state, so the agent cannot tell the unmarked states
apart.  The signals of a run are drawn at the true state.

One step of the engine is one period.  The run is *absorbed* when every agent
gives probability exactly 1 to one and the same state and exactly 0 to all
others: such beliefs are not changed by any signal or neighbour.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SocialLearningRule
from .base import Compiled
from .rng import seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: largest number of states of the world (each is a column of the belief table)
MAX_STATES = 64


@njit(cache=True, nogil=True)
def _period(indptr, indices, share, own, marked, p_marked, p_other, truth, mu, new, firsts, rng):  # type: ignore[no-untyped-def]
    """One period: draw every agent's signal at the true state and apply the
    update to all agents at once (``new`` receives the beliefs, ``firsts`` the
    count of first signals seen by each agent)."""
    n, k = mu.shape
    for i in range(n):
        chance = p_marked[i] if marked[i] == truth else p_other[i]
        first = uniform(rng) < chance
        if first:
            firsts[i] += 1
        seen = 0.0
        for s in range(k):
            like = p_marked[i] if marked[i] == s else p_other[i]
            if not first:
                like = 1.0 - like
            new[i, s] = mu[i, s] * like
            seen += new[i, s]
        for s in range(k):
            new[i, s] = own[i] * new[i, s] / seen
        for e in range(indptr[i], indptr[i + 1]):
            j = indices[e]
            for s in range(k):
                new[i, s] += share[e] * mu[j, s]


def marked_states(n: int, k: int) -> NDArray[np.int64]:
    """The state each agent can tell from the others: 1 + (i mod (K - 1))."""
    out: NDArray[np.int64] = 1 + np.arange(n, dtype=np.int64) % (k - 1)
    return out


def listening_weights(graph: Any, self_reliance: NDArray[np.float64]) -> tuple[NDArray[np.float64],
                                                                              NDArray[np.float64]]:
    """``(own, share)``: the weight a_ii of every agent and the weight a_ij of
    every link i -> j in the order of the graph's CSR arrays."""
    n = graph.n_nodes
    indptr = np.asarray(graph.indptr, np.int64)
    raw = np.ones(indptr[-1]) if graph.weights is None else np.asarray(graph.weights, np.float64)
    row = np.repeat(np.arange(n), np.diff(indptr))
    total = np.bincount(row, weights=raw, minlength=n)
    own = np.where(total > 0.0, self_reliance, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(total[row] > 0.0, (1.0 - own[row]) * raw / total[row], 0.0)
    return np.ascontiguousarray(own, np.float64), np.ascontiguousarray(share, np.float64)


class SocialLearningEngine(SteppedEngine):
    """Engine E4 for non-Bayesian social learning (see the module docstring)."""

    code = "E4"
    default_max_steps = 100_000
    time_label = "Period"
    threaded = True
    substrate_kinds = ("static",)
    allow_directed = True
    init_modes = ("random", "nodes")

    @staticmethod
    def _per_node(spec: ModelSpec, name: str, value: Any, n: int | None) -> NDArray[np.float64]:
        arr = np.asarray(value, np.float64)
        if arr.ndim > 1 or (arr.ndim == 1 and n is not None and arr.size != n):
            raise ValueError(f"{spec.id}: {name} must be one number or one number per node"
                             + (f" ({n})" if n is not None else ""))
        return arr if n is None else np.ascontiguousarray(np.broadcast_to(arr, (n,)))

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SocialLearningRule)
        k = float(params[rule.n_states])
        if k != int(k) or not 2 <= k <= MAX_STATES:
            raise ValueError(f"{spec.id}: {rule.n_states} must be a whole number from 2 to {MAX_STATES}")
        truth = float(params[rule.truth])
        if truth != int(truth) or not 0 <= truth < k:
            raise ValueError(f"{spec.id}: {rule.truth} must be the number of a state, 0 to {int(k) - 1}")
        for name in (rule.signal_marked, rule.signal_other):
            p = self._per_node(spec, name, params[name], None)
            if not np.all((p > 0.0) & (p < 1.0)):
                raise ValueError(f"{spec.id}: {name} must lie strictly between 0 and 1 (every signal "
                                 "must be possible in every state)")
        a = self._per_node(spec, rule.self_reliance, params[rule.self_reliance], None)
        if not np.all((a >= 0.0) & (a <= 1.0)):
            raise ValueError(f"{spec.id}: {rule.self_reliance} must lie between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SocialLearningRule)
        n = int(graph.n_nodes)
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None and np.any(np.asarray(graph.weights) < 0.0):
            raise ValueError(f"{spec.id}: link weights must not be negative (they are shares of attention)")
        k = int(params[rule.n_states])
        own, share = listening_weights(graph, self._per_node(spec, rule.self_reliance,
                                                             params[rule.self_reliance], n))
        names = rule.states if k == len(rule.states) else tuple(f"state {s}" for s in range(k))
        return {
            "indptr": np.ascontiguousarray(graph.indptr, np.int64),
            "indices": np.ascontiguousarray(graph.indices, np.int64),
            "own": own, "share": share, "k": k, "truth": int(params[rule.truth]), "names": names,
            "marked": marked_states(n, k),
            "p_marked": self._per_node(spec, rule.signal_marked, params[rule.signal_marked], n),
            "p_other": self._per_node(spec, rule.signal_other, params[rule.signal_other], n),
            "seeded": params[rule.start] == "seeded",
        }

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, SocialLearningRule)
        return rule.states

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        """Ten periods per frame of a live run: beliefs move slowly."""
        return 10

    def states(self, compiled: Compiled) -> tuple[str, ...]:
        names: tuple[str, ...] = compiled.data["names"]
        return names

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "mean belief in the true state",
                "lowest belief in the true state", "largest disagreement")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, k, truth = state.compiled.graph.n_nodes, c["k"], c["truth"]
        rng = generator(state.seed)
        mu = np.full((n, k), 1.0 / k)
        if c["seeded"]:
            open_minded = np.zeros(n, bool)
            open_minded[choose_nodes(init, n, rng)] = True
            mu[~open_minded] = 1.0 / (k - 1)
            mu[~open_minded, truth] = 0.0
        state.codes = np.argmax(mu, axis=1).astype(np.int8)
        state.data.update(
            mu=mu, new=np.empty_like(mu), firsts=np.zeros(n, np.int64), initial=state.codes.copy(),
            prior=mu.copy(), rng=seed_state(np.uint64(rng.integers(0, 2**63))), periods=0,
            favour_at=None, settled=False)
        self._note(state)

    def _note(self, state: SteppedState) -> None:
        d = state.data
        assert state.codes is not None
        if d["favour_at"] is None and np.all(state.codes == state.compiled.data["truth"]):
            d["favour_at"] = d["periods"]

    def _row(self, state: SteppedState) -> list[float]:
        c, mu = state.compiled.data, state.data["mu"]
        assert state.codes is not None
        counts = np.bincount(state.codes, minlength=c["k"])
        own = mu[:, c["truth"]]
        gap = float((mu.max(axis=0) - mu.min(axis=0)).max())
        return [*(float(x) for x in counts), float(own.mean()), float(own.min()), gap]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        if d["settled"]:
            return "absorbed"
        _period(c["indptr"], c["indices"], c["share"], c["own"], c["marked"], c["p_marked"],
                c["p_other"], c["truth"], d["mu"], d["new"], d["firsts"], d["rng"])
        d["mu"], d["new"] = d["new"], d["mu"]
        d["periods"] += 1
        state.time = float(d["periods"])
        state.codes[:] = np.argmax(d["mu"], axis=1)
        self._note(state)
        mu = d["mu"]
        if (np.all(mu.max(axis=1) == 1.0) and np.all(np.count_nonzero(mu, axis=1) == 1)
                and np.all(state.codes == state.codes[0])):
            d["settled"] = True
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        mu = d["mu"]
        own = mu[:, c["truth"]]
        n = state.compiled.graph.n_nodes
        return {
            "n_nodes": n, "n_states": int(c["k"]), "true_state": int(c["truth"]),
            "periods": int(d["periods"]),
            "mean_belief_in_truth": float(own.mean()), "lowest_belief_in_truth": float(own.min()),
            "largest_disagreement": float((mu.max(axis=0) - mu.min(axis=0)).max()),
            "nodes_favouring_truth": int(np.count_nonzero(state.codes == c["truth"])),
            "all_favour_truth": int(np.all(state.codes == c["truth"])),
            "first_period_all_favour_truth": (float("nan") if d["favour_at"] is None
                                              else float(d["favour_at"])),
            "first_signals": int(d["firsts"].sum()),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        out = {"final_state": state.codes.copy(), "initial_state": d["initial"],
               "belief_in_truth": d["mu"][:, c["truth"]].copy(),
               "first_signals_seen": d["firsts"].copy()}
        for s in range(int(c["k"])):
            out[f"belief_{s}"] = d["mu"][:, s].copy()
            out[f"initial_belief_{s}"] = d["prior"][:, s].copy()
        return out
