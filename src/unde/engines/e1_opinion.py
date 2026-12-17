"""Engine E1, opinion updates: continuous opinions, one agent updated at a time.

Executes :class:`~unde.spec.OpinionUpdateRule` specs.  Every agent holds one
real number, its opinion.  At each moment one agent, picked uniformly at
random, gets a turn and may change its opinion; nobody else changes.  The
rule's ``update`` says what happens in a turn:

* ``attraction-repulsion``  (no network; the number of agents is a parameter.)
  The agent picks one other agent uniformly at random.  The two interact with
  probability (1/2)^(d/E), d being the distance between their opinions.  If
  they do and d is at most the tolerance T, the agent moves the fraction R of
  d towards the other; if d is more than T it moves the same amount away.  The
  result is kept within [0, 1].  With probability P the agent instead moves the
  fraction R of the way back to its own starting opinion.
* ``weighted-median``  (on a network.)  The agent takes the weighted median of
  the opinions of the nodes its links point to, itself included with the
  weight named by ``self_weight``.  See :func:`weighted_median`.

One step of the engine is N turns (N agents), so that the recorded series has
a resolution that does not depend on N; the time axis counts turns.  The block
length does not enter the dynamics.  After every block the engine tests
exactly whether any turn could still change an opinion and ends the run
(``absorbed``) if none could.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, OpinionUpdateRule
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


# ======================================================= attraction-repulsion
def interaction_probability(distance: float, exposure: float) -> float:
    """(1/2)^(distance/exposure): the chance that two agents this far apart interact."""
    return float(0.5 ** (distance / exposure))


@njit(cache=True, nogil=True)
def attract_or_repel(mine: float, other: float, tolerance: float, responsiveness: float) -> float:
    """The opinion of an agent at ``mine`` after it interacts with one at ``other``:
    the fraction ``responsiveness`` of their distance closer if the distance is
    at most ``tolerance``, that much further away otherwise, kept within [0, 1]."""
    step = responsiveness * (other - mine)
    new = mine + step if abs(other - mine) <= tolerance else mine - step
    return min(1.0, max(0.0, new))


@njit(cache=True, nogil=True)
def _ar_turns(x: Floats, x0: Floats, rng: NDArray[np.uint64], count: int, tolerance: float,
              responsiveness: float, exposure: float, self_interest: float) -> int:
    """``count`` turns of the attraction-repulsion rule; returns how many changed an opinion."""
    n = x.size
    moved = 0
    for _ in range(count):
        i = randint(rng, n)
        before = x[i]
        if self_interest > 0.0 and uniform(rng) < self_interest:
            x[i] = before + responsiveness * (x0[i] - before)
        else:
            j = randint(rng, n - 1)
            if j >= i:
                j += 1
            if uniform(rng) < 0.5 ** (abs(before - x[j]) / exposure):
                x[i] = attract_or_repel(before, x[j], tolerance, responsiveness)
        if x[i] != before:
            moved += 1
    return moved


def _ar_frozen(x: Floats, x0: Floats, tolerance: float, self_interest: float) -> bool:
    """Whether no turn can change any opinion: all agents hold one opinion, or
    all sit at the two ends 0 and 1 and repel each other (tolerance below 1);
    with self-interest, every agent must also sit at its starting opinion."""
    if self_interest > 0.0 and not np.array_equal(x, x0):
        return False
    if np.all(x == x[0]):
        return True
    return bool(tolerance < 1.0 and np.all((x == 0.0) | (x == 1.0)))


def truncated_normal(rng: np.random.Generator, n: int, mean: float, sd: float) -> Floats:
    """``n`` draws from a normal distribution, each redrawn until it lies in [0, 1]."""
    out = rng.normal(mean, sd, n)
    bad = np.flatnonzero((out < 0.0) | (out > 1.0))
    while bad.size:
        out[bad] = rng.normal(mean, sd, bad.size)
        bad = bad[(out[bad] < 0.0) | (out[bad] > 1.0)]
    return np.asarray(out, np.float64)


# ============================================================ weighted median
@njit(cache=True, nogil=True)
def weighted_median(values: Floats, weights: Floats, own: float) -> float:
    """The weighted median of ``values`` (weights positive, any total) for an
    agent whose opinion is ``own``.

    A weighted median is a value v with at most half of the total weight on
    values below v and at most half on values above v.  It is unique unless
    some value splits the weight into two exact halves; then every value from
    the largest of the lower half (lo) to the smallest of the upper half (hi)
    qualifies and the one closest to ``own`` is taken: lo if own <= lo, hi if
    own >= hi, and ``own`` itself in between.  Without any values the agent
    keeps ``own``.
    """
    m = values.size
    if m == 0:
        return own
    order = np.argsort(values)
    total = 0.0
    for k in range(m):
        total += weights[k]
    below = 0.0  # weight of the values at or below the current one
    for k in range(m):
        below += weights[order[k]]
        v = float(values[order[k]])
        if k + 1 < m and values[order[k + 1]] == v:
            continue  # more weight on this same value
        if 2.0 * below > total:
            return v
        if 2.0 * below == total:
            hi = float(values[order[k + 1]])
            if own <= v:
                return v
            if own >= hi:
                return hi
            return own
    return float(values[order[m - 1]])


@njit(cache=True, nogil=True)
def _median_of(i: int, x: Floats, indptr: Ints, indices: Ints, weights: Floats, self_weight: Floats) -> float:
    """The opinion node ``i`` would take in a turn."""
    a, b = indptr[i], indptr[i + 1]
    own = 1 if self_weight[i] > 0.0 else 0
    vals = np.empty(b - a + own, np.float64)
    wts = np.empty(b - a + own, np.float64)
    for q in range(a, b):
        vals[q - a] = x[indices[q]]
        wts[q - a] = weights[q]
    if own:
        vals[b - a] = x[i]
        wts[b - a] = self_weight[i]
    return weighted_median(vals, wts, x[i])


@njit(cache=True, nogil=True)
def _wm_turns(x: Floats, rng: NDArray[np.uint64], count: int, indptr: Ints, indices: Ints,
              weights: Floats, self_weight: Floats) -> int:
    """``count`` turns of the weighted-median rule; returns how many changed an opinion."""
    n = x.size
    moved = 0
    for _ in range(count):
        i = randint(rng, n)
        new = _median_of(i, x, indptr, indices, weights, self_weight)
        if new != x[i]:
            x[i] = new
            moved += 1
    return moved


@njit(cache=True, nogil=True)
def _wm_frozen(x: Floats, indptr: Ints, indices: Ints, weights: Floats, self_weight: Floats) -> bool:
    """Whether every node already holds its weighted median (an equilibrium)."""
    for i in range(x.size):
        if _median_of(i, x, indptr, indices, weights, self_weight) != x[i]:
            return False
    return True


def median_updates(x: Floats, graph: Any, link_weights: Floats, self_weight: Floats) -> Floats:
    """For every node, the opinion it would take if it had the next turn."""
    indptr, indices = graph.indptr.astype(np.int64), graph.indices.astype(np.int64)
    return np.asarray([_median_of(i, x, indptr, indices, link_weights, self_weight)
                       for i in range(x.size)], np.float64)


# --------------------------------------------------------------------- engine
class OpinionUpdateEngine(SteppedEngine):
    """Engine E1 for opinion updates (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    time_label = "Turns"
    threaded = True
    substrate_kinds = ("none", "static")
    #: the weighted median reads a link from i to j as "i listens to j"; the
    #: attraction-repulsion rule has no network, so the setting does not touch it
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, OpinionUpdateRule)
        p = params
        if rule.update == "attraction-repulsion":
            agents = float(p[rule.agents])
            if agents != int(agents) or agents < 2:
                raise ValueError(f"{spec.id}: {rule.agents} must be a whole number, 2 or more")
            if not 0.0 < float(p[rule.responsiveness]) <= 1.0:
                raise ValueError(f"{spec.id}: {rule.responsiveness} must be above 0 and at most 1")
            if not float(p[rule.exposure]) > 0.0:
                raise ValueError(f"{spec.id}: {rule.exposure} must be greater than 0")
            if not 0.0 <= float(p[rule.tolerance]) <= 1.0:
                raise ValueError(f"{spec.id}: {rule.tolerance} must lie between 0 and 1 "
                                 "(opinions lie between 0 and 1)")
            if not 0.0 <= float(p[rule.self_interest]) <= 1.0:
                raise ValueError(f"{spec.id}: {rule.self_interest} is a probability, between 0 and 1")
            if not float(p[rule.initial_sd]) > 0.0:
                raise ValueError(f"{spec.id}: {rule.initial_sd} must be greater than 0")
            if not 0.0 <= float(p[rule.initial_mean]) <= 1.0:
                raise ValueError(f"{spec.id}: {rule.initial_mean} must lie between 0 and 1")
        elif np.any(np.asarray(p[rule.self_weight], np.float64) < 0.0):
            raise ValueError(f"{spec.id}: {rule.self_weight} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, OpinionUpdateRule)
        p = params
        if rule.update == "attraction-repulsion":
            if graph.kind != "none":
                raise ValueError(f"{spec.id}: {spec.name} has no network: any two agents can meet")
            return {"n": int(float(p[rule.agents])), "tolerance": float(p[rule.tolerance]),
                    "responsiveness": float(p[rule.responsiveness]), "exposure": float(p[rule.exposure]),
                    "self_interest": float(p[rule.self_interest]),
                    "mean": float(p[rule.initial_mean]), "sd": float(p[rule.initial_sd])}
        if graph.kind != "static":
            raise ValueError(f"{spec.id}: {spec.name} needs a network")
        n = graph.n_nodes
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None and np.any(graph.weights <= 0):
            raise ValueError(f"{spec.id}: link weights must be greater than 0")
        own = np.asarray(p[rule.self_weight], np.float64)
        if own.ndim == 1 and own.size != n:
            raise ValueError(f"{spec.id}: {rule.self_weight} needs one number, or one per node ({n})")
        return {"n": n, "indptr": graph.indptr.astype(np.int64), "indices": graph.indices.astype(np.int64),
                "weights": (np.ones(graph.indices.size, np.float64) if graph.weights is None
                            else graph.weights.astype(np.float64)),
                "self_weight": np.broadcast_to(own, (n,)).astype(np.float64)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.rule.update == "attraction-repulsion":
            return ("polarization (variance of opinions)", "mean opinion", "share of opinions at 0 or 1",
                    "share of turns that changed an opinion")
        return ("distinct opinions", "variance of opinions", "mean absolute opinion",
                "share of turns that changed an opinion")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, rule = state.compiled.data, state.compiled.rule
        n = c["n"]
        rng = generator(state.seed)
        median = rule.update == "weighted-median"
        if init.mode == "values":
            x = np.asarray(init.values, np.float64)
            if x.ndim != 1 or not np.all(np.isfinite(x)):
                raise ValueError("initial opinions must be a list of finite numbers")
            if x.size != n:
                raise ValueError(f"there must be one initial opinion per agent ({n})")
            if not median and (x.min() < 0.0 or x.max() > 1.0):
                raise ValueError("initial opinions must lie between 0 and 1")
        elif init.mode == "random":
            x = rng.uniform(-1.0, 1.0, n) if median else truncated_normal(rng, n, c["mean"], c["sd"])
        else:
            raise ValueError("this model starts from opinions drawn at random or from a list of "
                             "opinions (init mode 'values')")
        d = state.data
        d.update(x=x.copy(), x0=x.copy(), turns=0, moved=0, last=float("nan"),
                 rng=seed_state(np.uint64(rng.integers(0, 2**63))))
        if median:
            d["weights"] = c["weights"]
            d["self"] = c["self_weight"]
        d["frozen"] = self._frozen(state)

    def _frozen(self, state: SteppedState) -> bool:
        c, d = state.compiled.data, state.data
        if state.compiled.rule.update == "attraction-repulsion":
            return _ar_frozen(d["x"], d["x0"], c["tolerance"], c["self_interest"])
        return bool(_wm_frozen(d["x"], c["indptr"], c["indices"], d["weights"], d["self"]))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        x = d["x"]
        if state.compiled.rule.update == "attraction-repulsion":
            return [float(x.var()), float(x.mean()), float(np.mean((x == 0.0) | (x == 1.0))), d["last"]]
        return [float(np.unique(x).size), float(x.var()), float(np.abs(x).mean()), d["last"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["frozen"]:
            return "absorbed"
        n = c["n"]
        if state.compiled.rule.update == "attraction-repulsion":
            moved = _ar_turns(d["x"], d["x0"], d["rng"], n, c["tolerance"], c["responsiveness"],
                              c["exposure"], c["self_interest"])
        else:
            moved = _wm_turns(d["x"], d["rng"], n, c["indptr"], c["indices"], d["weights"], d["self"])
        d["turns"] += n
        d["moved"] += int(moved)
        d["last"] = moved / n
        state.time = float(d["turns"])
        d["frozen"] = self._frozen(state)
        return "absorbed" if d["frozen"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        x = d["x"]
        out: dict[str, Any] = {"n_agents": int(x.size), "turns": int(d["turns"]),
                               "turns_that_changed_an_opinion": int(d["moved"]),
                               "variance": float(x.var()), "mean_opinion": float(x.mean()),
                               "consensus": int(np.all(x == x[0])), "settled": int(d["frozen"])}
        if state.compiled.rule.update == "attraction-repulsion":
            out.update(polarization=float(x.var()), share_at_0=float(np.mean(x == 0.0)),
                       share_at_1=float(np.mean(x == 1.0)), lowest_opinion=float(x.min()),
                       highest_opinion=float(x.max()))
        else:
            out.update(n_opinions=int(np.unique(x).size), mean_absolute_opinion=float(np.abs(x).mean()),
                       share_keeping_initial_opinion=float(np.mean(x == d["x0"])))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"initial_opinion": d["x0"].copy(), "final_opinion": d["x"].copy()}
