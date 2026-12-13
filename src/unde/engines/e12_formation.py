"""An agent model of engine E12: players that form and cut links, each weighing
what a link brings against what it costs (the connections model of Jackson and
Wolinsky 1996).

The players are the nodes of the input network, which is the network at the
start; the links change during the run.  A player's utility is

    u_i(g) = sum over the other players j of delta^t_ij - cost x (links of i),

t_ij being the number of links on the shortest path from i to j (their
Sec. 3.1, the symmetric case; with a positive ``reach`` D, players more than D
links apart are worth nothing to each other, the truncated model).

The source defines which networks are stable, not how a network comes about.
Its definition (Sec. 2.3): a network is *defeated* by the network without the
link ij if i or j is strictly better off without it, and by the network with
the new link ij if one of the two is strictly better off with it and the other
is not worse off; a network that no single change defeats is pairwise stable.
A run follows that relation, one pair of players per step:

* the pair is linked: the link is cut if that defeats the present network;
* the pair is not linked: the link is added if that defeats it.

Which pair is looked at is not in the source.  ``order`` = ``sweep`` goes
through the pairs (0,1), (0,2), ..., (N-2,N-1) again and again;
``random`` draws a pair uniformly at every step.  The run ends when every pair
has been looked at since the last change and none changed: the network is then
pairwise stable.

Gains are computed from the change in the number of players at each distance,
so a change that brings nothing is worth exactly minus the cost and a tie is
never decided by rounding.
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

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]

#: the links are kept as a full N x N table and every step searches it
MAX_PLAYERS = 500


@njit(cache=True, nogil=True)
def distance_counts(adj: NDArray[np.int8], source: int, counts: Ints, dist: Ints, queue: Ints) -> None:
    """Fill ``counts[t]`` with the number of players at distance t from
    ``source`` (breadth-first search over the table of links ``adj``)."""
    n = adj.shape[0]
    for k in range(n):
        dist[k] = -1
        counts[k] = 0
    dist[source] = 0
    queue[0] = source
    head, tail = 0, 1
    while head < tail:
        u = queue[head]
        head += 1
        for v in range(n):
            if adj[u, v] != 0 and dist[v] < 0:
                dist[v] = dist[u] + 1
                counts[dist[v]] += 1
                queue[tail] = v
                tail += 1


@njit(cache=True, nogil=True)
def toggle_gains(adj: NDArray[np.int8], i: int, j: int, powers: Floats, cost: float,
                 work: Ints) -> tuple[float, float]:
    """What i and j each gain if the link between them is changed (added when
    absent, cut when present).  ``powers[t]`` is the worth of a player at
    distance t; ``work`` is scratch space of shape (4, N).  ``adj`` is left
    as it was."""
    n = adj.shape[0]
    linked = adj[i, j] != 0
    gains = np.zeros(2)
    for side in range(2):
        node = i if side == 0 else j
        distance_counts(adj, node, work[0], work[2], work[3])
        adj[i, j] = adj[j, i] = 0 if linked else 1
        distance_counts(adj, node, work[1], work[2], work[3])
        adj[i, j] = adj[j, i] = 1 if linked else 0
        total = 0.0
        for t in range(1, n):
            change = work[1, t] - work[0, t]
            if change != 0:
                total += change * powers[t]
        gains[side] = total + (cost if linked else -cost)
    return gains[0], gains[1]


@njit(cache=True, nogil=True)
def utilities(adj: NDArray[np.int8], powers: Floats, cost: float, work: Ints) -> Floats:
    """The utility of every player."""
    n = adj.shape[0]
    out = np.zeros(n)
    for i in range(n):
        distance_counts(adj, i, work[0], work[2], work[3])
        total = 0.0
        for t in range(1, n):
            total += work[0, t] * powers[t]
        degree = 0
        for v in range(n):
            degree += adj[i, v]
        out[i] = total - cost * degree
    return out


def consider(adj: NDArray[np.int8], i: int, j: int, powers: Floats, cost: float, work: Ints) -> bool:
    """Look at the pair (i, j) and change its link if that defeats the present
    network; returns whether the link changed."""
    gi, gj = toggle_gains(adj, i, j, powers, cost, work)
    if adj[i, j]:
        change = gi > 0 or gj > 0
    else:
        change = (gi > 0 and gj >= 0) or (gj > 0 and gi >= 0)
    if change:
        adj[i, j] = adj[j, i] = 0 if adj[i, j] else 1
    return bool(change)


def _check(spec: ModelSpec, p: Params) -> None:
    if not 0.0 < float(p["delta"]) < 1.0:
        raise ValueError(f"{spec.id}: delta must lie strictly between 0 and 1")
    if float(p["cost"]) < 0.0:
        raise ValueError(f"{spec.id}: the cost of a link must not be negative")
    if float(p["reach"]) != int(p["reach"]) or float(p["reach"]) < 0:
        raise ValueError(f"{spec.id}: reach must be a whole number, 0 (no bound) or more")


def _prepare(spec: ModelSpec, graph: Any, p: Params) -> dict[str, Any]:
    n = int(graph.n_nodes)
    if n < 2:
        raise ValueError(f"{spec.id}: a link needs at least two players")
    if n > MAX_PLAYERS:
        raise ValueError(f"{spec.id}: at most {MAX_PLAYERS} players (every step searches the whole "
                         "network from both players of a pair)")
    if graph.weights is not None:
        raise ValueError(f"{spec.id}: the starting network must have no link weights (a link is "
                         "there or it is not)")
    adj = np.zeros((n, n), np.int8)
    src = np.repeat(np.arange(n), np.diff(graph.indptr))
    adj[src, graph.indices] = 1
    delta, reach = float(p["delta"]), int(p["reach"])
    powers = np.power(delta, np.arange(n, dtype=np.float64))
    powers[0] = 0.0
    if reach > 0:
        powers[reach + 1:] = 0.0
    first, second = np.triu_indices(n, 1)
    return {"adj": adj, "powers": powers, "cost": float(p["cost"]), "order": str(p["order"]),
            "first": first.astype(np.int64), "second": second.astype(np.int64)}


def _begin(state: SteppedState, init: InitSpec) -> None:
    c = state.compiled.data
    n = c["adj"].shape[0]
    adj = c["adj"].copy()
    work = np.zeros((4, n), np.int64)
    state.data.update(adj=adj, work=work, rng=generator(state.seed), next=0, changes=0, added=0, cut=0,
                      looked=np.zeros(c["first"].size, bool), n_looked=0,
                      u=utilities(adj, c["powers"], c["cost"], work), initial_links=int(adj.sum()) // 2)


def _step(state: SteppedState) -> str | None:
    c, d = state.compiled.data, state.data
    pairs = c["first"].size
    if d["n_looked"] >= pairs:
        return "absorbed"
    if c["order"] == "sweep":
        k = d["next"]
        d["next"] = (k + 1) % pairs
    else:
        k = int(d["rng"].integers(pairs))
    i, j = int(c["first"][k]), int(c["second"][k])
    was_linked = bool(d["adj"][i, j])
    if consider(d["adj"], i, j, c["powers"], c["cost"], d["work"]):
        d["changes"] += 1
        d["cut" if was_linked else "added"] += 1
        d["looked"][:] = False
        d["n_looked"] = 0
        d["u"] = utilities(d["adj"], c["powers"], c["cost"], d["work"])
    elif not d["looked"][k]:
        d["looked"][k] = True
        d["n_looked"] += 1
    state.time = float(state.step + 1)
    return "absorbed" if d["n_looked"] >= pairs else None


def _row(state: SteppedState) -> list[float]:
    d = state.data
    return [float(int(d["adj"].sum()) // 2), float(d["u"].sum()),
            d["n_looked"] / state.compiled.data["first"].size]


def network_shape(adj: NDArray[np.int8]) -> str:
    """"empty", "complete", "star" (one player linked to all others, no other
    links) or "other"."""
    n = adj.shape[0]
    degree = adj.sum(axis=1)
    links = int(degree.sum()) // 2
    if links == 0:
        return "empty"
    if links == n * (n - 1) // 2:
        return "complete"
    if links == n - 1 and int(degree.max()) == n - 1:
        return "star"
    return "other"


def _scalars(state: SteppedState) -> dict[str, Any]:
    from ..analytic_markets2 import connections_efficient_network

    c, d = state.compiled.data, state.data
    p = state.compiled.params
    n = d["adj"].shape[0]
    shape = network_shape(d["adj"])
    value = float(d["u"].sum())
    best_shape, best = connections_efficient_network(n, float(p["delta"]), float(p["cost"]))
    truncated = int(p["reach"]) > 0
    out: dict[str, Any] = {
        "n_players": n, "links": int(d["adj"].sum()) // 2, "initial_links": int(d["initial_links"]),
        "links_added": int(d["added"]), "links_cut": int(d["cut"]), "pairs_looked_at": int(state.step),
        "pairwise_stable": int(d["n_looked"] >= c["first"].size), "total_value": value,
        "lowest_utility": float(d["u"].min()), "highest_utility": float(d["u"].max()),
        "is_empty": int(shape == "empty"), "is_complete": int(shape == "complete"),
        "is_star": int(shape == "star"),
        "players_with_links": int(np.count_nonzero(d["adj"].sum(axis=1)))}
    if not truncated or int(p["reach"]) >= 2:
        # Proposition 1 holds for the truncated model as well (it involves distances 1 and 2 only)
        out.update(efficient_value=float(best), efficient_is_complete=int(best_shape == "complete"),
                   efficient_is_star=int(best_shape == "star"),
                   share_of_efficient_value=float(value / best) if best > 0 else float("nan"))
    return out


def _node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"links": d["adj"].sum(axis=1).astype(np.int64), "utility": d["u"].copy(),
            "initial_links": state.compiled.data["adj"].sum(axis=1).astype(np.int64)}


def _events(state: SteppedState) -> dict[str, NDArray[Any]]:
    """The links at this point of the run, each once (lower number first)."""
    first, second = np.nonzero(np.triu(state.data["adj"], 1))
    return {"link_from": first.astype(np.int64), "link_to": second.astype(np.int64)}


MODELS["pairwise-link-formation"] = AgentModel(
    series=("links", "total value", "share of pairs looked at since the last change"),
    check=_check, begin=_begin, step=_step, row=_row, scalars=_scalars, node=_node,
    substrates=("static",), prepare=_prepare, init_modes=(), events=_events)
