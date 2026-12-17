"""Engine E1, imitation: two opinions that spread by copying neighbours.

Executes :class:`~unde.spec.ImitationRule` specs on an undirected, unweighted
:class:`~unde.substrates.static.StaticGraph`.  It shares the engine code E1
with the event-driven compartmental engine and the group-update engine;
:func:`unde.engines.engine_for` picks the implementation from the kind of rule.

What is simulated.  Three kinds of event can change a node (see the rule's
docstring for their meaning): it *consults* its neighbours and changes opinion
with probability ``f(x)``, ``x`` being the fraction of its neighbours that
disagree; it changes opinion spontaneously (*noise*); or, if it is a biased
node holding ``states[0]``, it switches to ``states[1]`` (*bias*).

How.  The kernel keeps, for every node, the number of its neighbours that hold
``states[1]``, so the probability of a consultation changing the node costs
no work; a change of opinion updates the neighbours' counts.

* ``random-sequential`` clock: one node chosen uniformly at random consults
  per elementary step; N elementary steps are one unit of time.
* ``continuous`` clock: consultations, noise events and bias events are three
  independent Poisson streams with total rates ``N * copy_rate``,
  ``N * noise`` and ``(number of biased nodes) * bias_rate``.  The kernel draws
  the exponential waiting time to the next event of the merged stream, picks
  the stream in proportion to its rate and the node uniformly within it; an
  event that changes nothing (a consultation that is not followed, a bias
  event on a node already holding ``states[1]``) is simply passed over.  This
  is an exact simulation of the Markov process in which every node changes at
  rate ``copy_rate * f(x) + noise (+ bias_rate)``.

Majority vote (``majority_noise`` given, random-sequential clock): the node
chosen in an elementary step changes opinion with probability p if fewer than
half of its neighbours disagree with it, 1 - p if more than half do, and 1/2
if exactly half do; see :func:`majority_flip_probability`.  With p > 0 every
configuration can change, so the run has no end state and needs a time limit;
with p = 0 it is absorbed when every node agrees with more than half of its
neighbours.

A run is cut into steps of one unit of time (the last one shorter, to end at
``max_time``).  Because waiting times are exponential, the event pending at
the end of a step can be forgotten and drawn again.  The run is *absorbed*
when nothing can change any more: no link joins two different opinions, there
is no noise, and no biased node holds ``states[0]``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ImitationRule, ModelSpec
from .base import Compiled
from .rng import exponential, randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: indices into the kernel's integer counters
N_UP, ACTIVE, FLIPS, ATTEMPTS, BIASED_DOWN = range(5)


@njit(cache=True, nogil=True)
def flip_probability(x: float, q: float, e: float) -> float:
    """f(x) = x^q + e (1 - x^q - (1 - x)^q): the probability that a consulting
    node changes opinion when a fraction ``x`` of its neighbours disagree."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if q == 1.0:
        return x
    a = x ** q
    return a + e * (1.0 - a - (1.0 - x) ** q)  # type: ignore[no-any-return]


@njit(cache=True, nogil=True)
def _flip(i, indptr, indices, codes, up, ic, is_biased):  # type: ignore[no-untyped-def]
    """Change the opinion of node ``i`` and bring the counters up to date."""
    k = indptr[i + 1] - indptr[i]
    if codes[i] == 0:
        disagree = up[i]
        codes[i] = 1
        step = 1
    else:
        disagree = k - up[i]
        codes[i] = 0
        step = -1
    ic[N_UP] += step
    ic[ACTIVE] += k - 2 * disagree
    ic[FLIPS] += 1
    if is_biased[i]:
        ic[BIASED_DOWN] -= step
    for j in range(indptr[i], indptr[i + 1]):
        up[indices[j]] += step


@njit(cache=True, nogil=True)
def _run(  # type: ignore[no-untyped-def]
    indptr, indices, codes, up, ic, is_biased, biased, rng,
    continuous, t, t_end, attempts, copy, q, e, noise, bias,
):
    """Advance to time ``t_end`` (continuous clock) or by ``attempts``
    elementary steps (random-sequential clock).  Returns the time reached on
    the continuous clock and whether the run was absorbed."""
    n = codes.shape[0]
    r_copy = n * copy
    r_noise = n * noise
    r_bias = biased.shape[0] * bias
    total = r_copy + r_noise + r_bias
    done = 0
    while True:
        if ic[ACTIVE] == 0 and r_noise == 0.0 and (r_bias == 0.0 or ic[BIASED_DOWN] == 0):
            return t, True
        kind = 0
        if continuous:
            if total <= 0.0:
                return t, True
            t_next = t + exponential(rng, total)
            if t_next >= t_end:
                return t_end, False
            t = t_next
            u = uniform(rng) * total
            if u >= r_copy:
                kind = 1 if u < r_copy + r_noise else 2
        else:
            if done >= attempts:
                return t, False
            done += 1
        ic[ATTEMPTS] += 1
        if kind == 0:
            i = randint(rng, n)
            k = indptr[i + 1] - indptr[i]
            if k == 0:
                continue
            disagree = up[i] if codes[i] == 0 else k - up[i]
            if disagree == 0:
                continue
            if disagree == k or uniform(rng) < flip_probability(disagree / k, q, e):
                _flip(i, indptr, indices, codes, up, ic, is_biased)
        elif kind == 1:
            _flip(randint(rng, n), indptr, indices, codes, up, ic, is_biased)
        else:
            i = biased[randint(rng, biased.shape[0])]
            if codes[i] == 0:
                _flip(i, indptr, indices, codes, up, ic, is_biased)


@njit(cache=True, nogil=True)
def majority_flip_probability(disagree: int, k: int, p: float) -> float:
    """The probability that a consulting node with ``k`` neighbours, ``disagree``
    of which hold the other opinion, changes opinion under the majority vote
    with noise ``p``: p if it agrees with the majority, 1 - p if it does not,
    1/2 on a tie (also for a node without neighbours)."""
    if 2 * disagree < k:
        return p
    if 2 * disagree > k:
        return 1.0 - p
    return 0.5


@njit(cache=True, nogil=True)
def _run_majority(indptr, indices, codes, up, ic, is_biased, rng, attempts, p):  # type: ignore[no-untyped-def]
    """``attempts`` elementary steps of the majority vote with noise ``p``."""
    n = codes.shape[0]
    for _ in range(attempts):
        i = randint(rng, n)
        k = indptr[i + 1] - indptr[i]
        disagree = up[i] if codes[i] == 0 else k - up[i]
        if uniform(rng) < majority_flip_probability(disagree, k, p):
            _flip(i, indptr, indices, codes, up, ic, is_biased)
    ic[ATTEMPTS] += attempts


def _whole_nodes(spec: ModelSpec, name: str, value: Any, n: int | None) -> NDArray[np.int64]:
    """A parameter that lists node numbers, checked."""
    arr = np.atleast_1d(np.asarray(value, np.float64))
    if arr.size and not np.all(arr == np.round(arr)):
        raise ValueError(f"{spec.id}: {name} must be whole node numbers")
    nodes = arr.astype(np.int64)
    if np.unique(nodes).size != nodes.size:
        raise ValueError(f"{spec.id}: {name} lists a node twice")
    if nodes.size and (nodes.min() < 0 or (n is not None and nodes.max() >= n)):
        raise ValueError(f"{spec.id}: {name} names a node that is not in the network")
    return nodes


class ImitationEngine(SteppedEngine):
    """Engine E1 for imitation rules.  The initial nodes hold ``states[1]``."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Time"
    threaded = True
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ImitationRule)
        if rule.panel is not None and not float(params[rule.panel]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.panel} must be greater than 0")
        if rule.biased_nodes is not None:
            _whole_nodes(spec, rule.biased_nodes, params[rule.biased_nodes], None)
        if rule.majority_noise is not None and not 0.0 <= float(params[rule.majority_noise]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.majority_noise} is a probability, between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ImitationRule)
        n = graph.n_nodes
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights "
                             "(a neighbour is chosen uniformly at random)")

        def value(name: str | None, default: float) -> float:
            return default if name is None else float(params[name])

        biased = (np.empty(0, np.int64) if rule.biased_nodes is None
                  else _whole_nodes(spec, rule.biased_nodes, params[rule.biased_nodes], n))
        is_biased = np.zeros(n, np.bool_)
        is_biased[biased] = True
        return {
            "indptr": np.ascontiguousarray(graph.indptr, np.int64),
            "indices": np.ascontiguousarray(graph.indices, np.int64),
            "degree": np.diff(graph.indptr).astype(np.int64),
            "continuous": rule.clock == "continuous",
            "copy": value(rule.copy_rate, 1.0), "q": value(rule.panel, 1.0),
            "e": value(rule.flip_on_split, 0.0), "noise": value(rule.noise, 0.0),
            "bias": value(rule.bias_rate, 0.0), "biased": biased, "is_biased": is_biased,
            "majority": None if rule.majority_noise is None else float(params[rule.majority_noise]),
        }

    def requires_max_time(self, rule: Any) -> bool:
        """With spontaneous changes of opinion, or a majority vote with noise,
        there is no state the run can end in."""
        return isinstance(rule, ImitationRule) and (rule.noise is not None or rule.majority_noise is not None)

    @staticmethod
    def _majority_settled(state: SteppedState) -> bool:
        """Majority vote without noise: whether every node agrees with more than
        half of its neighbours, so that no node can change any more."""
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        disagree = np.where(state.codes == 0, d["up"], c["degree"] - d["up"])
        return bool(np.all(2 * disagree < c["degree"]))

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, ImitationRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "active links")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        codes = np.zeros(n, np.int8)
        codes[choose_nodes(init, n, generator(state.seed))] = 1
        # neighbours holding states[1], and links that join two different opinions
        owner = np.repeat(np.arange(n), c["degree"])
        up = np.bincount(owner, weights=codes[c["indices"]], minlength=n).astype(np.int64)
        ic = np.zeros(5, np.int64)
        ic[N_UP] = int(codes.sum())
        ic[ACTIVE] = int(np.count_nonzero(codes[owner] != codes[c["indices"]])) // 2
        ic[BIASED_DOWN] = int(np.count_nonzero(codes[c["biased"]] == 0))
        state.codes = codes
        state.data.update(up=up, ic=ic, rng=seed_state(np.uint64(state.seed)), initial=codes.copy(),
                          absorbed_at=None)

    def _row(self, state: SteppedState) -> list[float]:
        ic = state.data["ic"]
        n = state.compiled.graph.n_nodes
        return [float(n - ic[N_UP]), float(ic[N_UP]), float(ic[ACTIVE])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        ic = d["ic"]
        t_end = state.time + 1.0
        attempts = n
        if stop.max_time is not None:
            t_end = min(t_end, float(stop.max_time))
            if not c["continuous"]:
                # whole elementary steps only: the last one at or before max_time
                attempts = min(n, math.floor(float(stop.max_time) * n + 1e-9) - int(ic[ATTEMPTS]))
                if attempts <= 0:
                    state.time = float(stop.max_time)
                    return "time-limit"
        if c["majority"] is not None:
            if c["majority"] == 0.0 and self._majority_settled(state):
                d["absorbed_at"] = state.time
                return "absorbed"
            _run_majority(c["indptr"], c["indices"], state.codes, d["up"], ic, c["is_biased"], d["rng"],
                          attempts, c["majority"])
            state.time = float(ic[ATTEMPTS]) / n
            if c["majority"] == 0.0 and self._majority_settled(state):
                d["absorbed_at"] = state.time
                return "absorbed"
            return None
        t, absorbed = _run(
            c["indptr"], c["indices"], state.codes, d["up"], ic, c["is_biased"], c["biased"],
            d["rng"], c["continuous"], state.time, t_end, attempts,
            c["copy"], c["q"], c["e"], c["noise"], c["bias"],
        )
        state.time = float(t) if c["continuous"] else float(ic[ATTEMPTS]) / n
        if absorbed:
            d["absorbed_at"] = state.time
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        rule = state.compiled.rule
        n = state.compiled.graph.n_nodes
        up = int(d["ic"][N_UP])
        a, b = (s.replace(" ", "_") for s in rule.states)
        done = d["absorbed_at"] is not None
        return {"n_nodes": n, f"final_{b}": up, f"final_{a}": n - up,
                "magnetization": (2 * up - n) / n, "active_links": int(d["ic"][ACTIVE]),
                f"all_{b}": int(up == n), f"all_{a}": int(up == 0),
                "changes": int(d["ic"][FLIPS]), "duration": float(state.time),
                "absorbed_time": float(d["absorbed_at"]) if done else float("nan")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"]}
