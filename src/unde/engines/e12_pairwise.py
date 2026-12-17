"""Agent models of engine E12 in which one random pair of agents interacts at a time.

Two rule sets, registered in :data:`unde.engines.e12_agent.MODELS` when this
module is imported:

* ``deffuant-weisbuch``  continuous opinions; a pair meets and, if the two
  opinions differ by less than a threshold, each moves a fixed fraction of the
  way towards the other (Deffuant, Neau, Amblard, Weisbuch 2000).
* ``naming-game``  each agent keeps an inventory of words for one object; a
  speaker says one of its words to a hearer, and they either agree on it or
  the hearer learns it (Baronchelli, Felici, Loreto, Caglioti, Steels 2006).

In both sources time is counted in pair interactions.  One step of the engine
is a block of N interactions (N the number of agents), so that a run is
recorded at a resolution that does not depend on N; the recorded time is the
number of interactions so far.  The block length only sets how often the
series is recorded; it does not enter the dynamics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e12_agent import MODELS, AgentModel, Params
from .stepped import SteppedState, generator

#: opinions closer than this are treated as equal when deciding that nothing can change any more
AGREEMENT_TOLERANCE = 1e-9


def _random_pairs(rng: np.random.Generator, n: int, m: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """``m`` ordered pairs of distinct agents out of ``n``, every ordered pair equally likely."""
    first = rng.integers(0, n, size=m)
    second = rng.integers(0, n - 1, size=m)
    second += second >= first
    return first, second


# =========================================================== Deffuant-Weisbuch
@njit(cache=True, nogil=True)
def _dw_meetings(x: NDArray[np.float64], a: NDArray[np.int64], b: NDArray[np.int64],
                 d: float, mu: float) -> None:
    """The meetings (a[k], b[k]) in order.  Two agents whose opinions differ by
    less than ``d`` in magnitude each move the fraction ``mu`` of the difference
    towards the other; otherwise nothing happens."""
    for k in range(a.size):
        i = a[k]
        j = b[k]
        diff = x[j] - x[i]
        if abs(diff) < d:
            x[i] += mu * diff
            x[j] -= mu * diff


def opinion_clusters(x: NDArray[np.float64], gap: float) -> NDArray[np.int64]:
    """Sizes of the clusters of the values ``x``, in ascending order of opinion:
    a new cluster starts wherever two neighbouring sorted values are ``gap`` or
    more apart."""
    xs = np.sort(x)
    cuts = np.flatnonzero(np.diff(xs) >= gap) + 1
    return np.diff(np.concatenate(([0], cuts, [xs.size]))).astype(np.int64)


def _dw_can_change(x: NDArray[np.float64], d: float, data: dict[str, Any]) -> bool:
    """Whether some pair that can meet has opinions that differ by more than
    the agreement tolerance and by less than ``d``."""
    tol = AGREEMENT_TOLERANCE
    if "src" in data:
        diff = np.abs(x[data["src"]] - x[data["dst"]])
        return bool(np.any((diff > tol) & (diff < d)))
    # everyone can meet everyone: a pair in different clusters (split at gaps >= d) is at
    # least d apart, so the question is whether a cluster is wider than the tolerance
    xs = np.sort(x)
    cuts = np.flatnonzero(np.diff(xs) >= d) + 1
    lo = np.concatenate(([0], cuts))
    hi = np.concatenate((cuts, [xs.size])) - 1
    return bool(np.any(xs[hi] - xs[lo] > tol))


def _dw_check(spec: ModelSpec, p: Params) -> None:
    if float(p["epsilon"]) <= 0:
        raise ValueError(f"{spec.id}: the threshold epsilon must be positive")
    if not 0.0 < float(p["mu"]) <= 0.5:
        raise ValueError(f"{spec.id}: the convergence parameter mu must be above 0 and at most 0.5")


def _dw_prepare(spec: ModelSpec, graph: Any, p: Params) -> dict[str, Any]:
    if graph.kind != "static":
        return {}
    if graph.n_edges < 1:
        raise ValueError(f"{spec.id}: the network has no links, so no pair can meet")
    src = np.repeat(np.arange(graph.n_nodes, dtype=np.int64), np.diff(graph.indptr))
    dst = graph.indices.astype(np.int64)
    keep = src < dst  # every undirected link once
    return {"src": src[keep], "dst": dst[keep]}


def _dw_begin(state: SteppedState, init: InitSpec) -> None:
    graph = state.compiled.graph
    on_network = graph.kind == "static"
    rng = generator(state.seed)
    if init.mode == "values":
        x = np.asarray(init.values, np.float64)
        if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
            raise ValueError("initial opinions must be a non-empty list of finite numbers")
        if on_network and x.size != graph.n_nodes:
            raise ValueError("on a network there must be one initial opinion per node")
    elif init.mode == "random":
        x = rng.random(graph.n_nodes if on_network else int(init.count))
    else:
        raise ValueError("this model starts from opinions drawn at random (init mode 'random' "
                         "with the number of agents) or from a list of opinions ('values')")
    if x.size < 2:
        raise ValueError("needs at least two agents")
    state.data.update(rng=rng, x=x.copy(), x0=x.copy(), meetings=0,
                      active=_dw_can_change(x, float(state.compiled.params["epsilon"]), state.compiled.data))


def _dw_step(state: SteppedState) -> str | None:
    d, p, c = state.data, state.compiled.params, state.compiled.data
    if not d["active"]:
        return "absorbed"
    x = d["x"]
    n = x.size
    if "src" in c:
        link = d["rng"].integers(0, c["src"].size, size=n)
        a, b = c["src"][link], c["dst"][link]
    else:
        a, b = _random_pairs(d["rng"], n, n)
    _dw_meetings(x, a, b, float(p["epsilon"]), float(p["mu"]))
    d["meetings"] += n
    state.time = float(d["meetings"])
    d["active"] = _dw_can_change(x, float(p["epsilon"]), c)
    return None if d["active"] else "absorbed"


def _dw_row(state: SteppedState) -> list[float]:
    x = state.data["x"]
    return [float(opinion_clusters(x, float(state.compiled.params["epsilon"])).size),
            float(x.var()), float(x.mean())]


def _dw_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    x = d["x"]
    groups = opinion_clusters(x, float(state.compiled.params["epsilon"]))
    return {"n_agents": int(x.size), "n_groups": int(groups.size),
            "largest_group": float(groups.max() / x.size),
            "n_opinions": int(opinion_clusters(x, AGREEMENT_TOLERANCE).size),
            "mean_opinion": float(x.mean()), "opinion_variance": float(x.var()),
            "meetings": int(d["meetings"]), "settled": int(not d["active"])}


def _dw_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"initial_opinion": d["x0"].copy(), "final_opinion": d["x"].copy()}


# ================================================================ naming game
# entries of the counter array shared with the kernel
_NEXT, _TOTAL, _DIFFERENT, _SUCCESSES, _PEAK, _PEAK_AT, _GAMES, _AGREED_AT = range(8)


@njit(cache=True, nogil=True)
def _ng_games(speaker: NDArray[np.int64], hearer: NDArray[np.int64], u: NDArray[np.float64],
              start: int, inv: NDArray[np.int32], size: NDArray[np.int32],
              holders: NDArray[np.int32], c: NDArray[np.int64]) -> int:
    """Play the games ``start``, ``start + 1``, ... of a block and return the index
    of the first game not played.

    ``inv[i, :size[i]]`` is the inventory of agent i, ``holders[w]`` the number of
    agents that hold word w, ``c`` the counters named above.  The kernel stops
    early when the hearer's inventory is full (the caller enlarges ``inv`` and
    calls again with the same game) and when every agent holds the same single
    word (``c[_AGREED_AT]`` is then set to the number of games played).
    """
    n = size.size
    cap = inv.shape[1]
    k = start
    while k < speaker.size:
        s = speaker[k]
        h = hearer[k]
        if size[h] == cap:
            return k
        if size[s] == 0:  # nothing to say yet: invent a word no one has
            w = np.int32(c[_NEXT])
            c[_NEXT] += 1
            inv[s, 0] = w
            size[s] = 1
            holders[w] = 1
            c[_TOTAL] += 1
            c[_DIFFERENT] += 1
        else:  # any of its words, each equally likely
            w = inv[s, int(u[k] * size[s])]
        known = False
        for q in range(size[h]):
            if inv[h, q] == w:
                known = True
                break
        if known:  # success: both keep only the word that was said
            for agent in (s, h):
                for q in range(size[agent]):
                    other = inv[agent, q]
                    if other != w:
                        holders[other] -= 1
                        if holders[other] == 0:
                            c[_DIFFERENT] -= 1
                c[_TOTAL] -= size[agent] - 1
                inv[agent, 0] = w
                size[agent] = 1
            c[_SUCCESSES] += 1
        else:  # failure: the hearer learns the word
            inv[h, size[h]] = w
            size[h] += 1
            holders[w] += 1
            c[_TOTAL] += 1
        k += 1
        c[_GAMES] += 1
        if c[_TOTAL] > c[_PEAK]:
            c[_PEAK] = c[_TOTAL]
            c[_PEAK_AT] = c[_GAMES]
        if c[_DIFFERENT] == 1 and c[_TOTAL] == n:
            c[_AGREED_AT] = c[_GAMES]
            return k
    return k


def _ng_check(spec: ModelSpec, p: Params) -> None:
    """The model has no parameters."""


def _ng_begin(state: SteppedState, init: InitSpec) -> None:
    if init.mode != "random":
        raise ValueError("this model starts from a number of agents with empty inventories: "
                         "use init mode 'random' with a count")
    n = int(init.count)
    if n < 2:
        raise ValueError("needs at least two agents")
    counters = np.zeros(8, np.int64)
    counters[_AGREED_AT] = -1
    state.data.update(rng=generator(state.seed), inv=np.zeros((n, 4), np.int32),
                      size=np.zeros(n, np.int32), holders=np.zeros(n, np.int32),
                      c=counters, rate=0.0)


def _ng_step(state: SteppedState) -> str | None:
    d = state.data
    c = d["c"]
    if c[_AGREED_AT] >= 0:
        return "absorbed"
    n = d["size"].size
    speaker, hearer = _random_pairs(d["rng"], n, n)
    u = d["rng"].random(n)
    before, c[_SUCCESSES] = int(c[_GAMES]), 0
    k = 0
    while True:
        k = _ng_games(speaker, hearer, u, k, d["inv"], d["size"], d["holders"], c)
        if k == n or c[_AGREED_AT] >= 0:
            break
        wider = np.zeros((n, 2 * d["inv"].shape[1]), np.int32)  # an inventory was full
        wider[:, :d["inv"].shape[1]] = d["inv"]
        d["inv"] = wider
    d["rate"] = float(c[_SUCCESSES] / (int(c[_GAMES]) - before))
    state.time = float(c[_GAMES])
    return "absorbed" if c[_AGREED_AT] >= 0 else None


def _ng_row(state: SteppedState) -> list[float]:
    d = state.data
    return [float(d["c"][_TOTAL]), float(d["c"][_DIFFERENT]), float(d["rate"])]


def _ng_scalars(state: SteppedState) -> dict[str, Any]:
    c = state.data["c"]
    agreed = int(c[_AGREED_AT]) >= 0
    return {"n_agents": int(state.data["size"].size), "agreed": int(agreed),
            "convergence_time": float(c[_AGREED_AT]) if agreed else float("nan"),
            "max_total_words": int(c[_PEAK]), "time_of_max": int(c[_PEAK_AT]),
            "words_invented": int(c[_NEXT]), "total_words": int(c[_TOTAL]),
            "different_words": int(c[_DIFFERENT]), "games": int(c[_GAMES])}


def _ng_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    word = np.where(d["size"] == 1, d["inv"][:, 0], -1).astype(np.int64)
    return {"inventory_size": d["size"].astype(np.int64), "only_word": word}


MODELS.update({
    "deffuant-weisbuch": AgentModel(
        series=("opinion groups", "opinion variance", "mean opinion"),
        check=_dw_check, begin=_dw_begin, step=_dw_step, row=_dw_row,
        scalars=_dw_scalars, node=_dw_node, substrates=("none", "static"), prepare=_dw_prepare),
    "naming-game": AgentModel(
        series=("total words", "different words", "success rate"),
        check=_ng_check, begin=_ng_begin, step=_ng_step, row=_ng_row,
        scalars=_ng_scalars, node=_ng_node),
})
