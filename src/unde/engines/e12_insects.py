"""Two agent models of engine E12, registered in
:data:`unde.engines.e12_agent.MODELS` when this module is imported.

``contest-hierarchy``  the Monte Carlo simulation of Sec. 2 of Bonabeau,
Theraulaz and Deneubourg, "Phase diagram of a model of self-organizing
hierarchies" (Physica A 217, 373, 1995).  N individuals walk at random on a
square lattice; a site holds 0, 1 or 2 of them.  When two share a site they
fight: individual i wins with probability

    Q = 1 / (1 + exp(-eta (F_i - F_j))),

the winner's force F rises by 1 and the loser's falls by 1.  Then every
force relaxes towards zero, F -> F - mu tanh(F).  The dominance index of an
individual is X = D / (D + S), its wins over its fights, and the order
parameter is sigma^2 = sum_i (X_i - 1/2)^2.

``ant-system``  the ant-cycle algorithm of Dorigo, Maniezzo and Colorni, "Ant
System: optimization by a colony of cooperating agents" (IEEE Trans. Systems,
Man, and Cybernetics B 26, 29, 1996), Secs. II-III, on a travelling salesman
problem.  Each of m ants builds a tour of the n towns, moving from town i to
a town j it has not yet visited with probability (formula 4)

    p_ij = tau_ij^alpha eta_ij^beta / sum over allowed k of tau_ik^alpha eta_ik^beta,

with eta_ij = 1 / d_ij the visibility and tau_ij the trail on the edge.  After
all tours are complete the trail is updated (formulas 1-3),

    tau_ij <- rho tau_ij + sum over ants k that used edge (i, j) of Q / L_k,

L_k being the length of ant k's tour.  One step of the engine is one such
cycle.  With e elitist ants (Sec. V-C) the edges of the best tour found so far
receive e Q / L* more in every cycle.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..analytic_insects import hierarchy_lattice_side as lattice_side
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e12_agent import MODELS, AgentModel, Params
from .rng import randint, seed_state, uniform
from .stepped import SteppedState, generator

Arr = NDArray[np.float64]
Ints = NDArray[np.int64]

#: largest lattice side of the hierarchy model (two int32 arrays of side^2 entries)
MAX_SIDE = 2000
#: largest number of moves (individuals x time steps) in one step of the engine
MAX_MOVES = 200_000_000
#: largest number of towns of the ant system (the work per cycle grows as ants x towns^2)
MAX_TOWNS = 400
#: largest work of one cycle of the ant system, ants x towns^2
MAX_CYCLE_WORK = 100_000_000


def _whole(spec: ModelSpec, p: Params, name: str, least: int) -> int:
    value = float(p[name])
    if value != int(value) or value < least:
        raise ValueError(f"{spec.id}: {name} must be a whole number of at least {least}")
    return int(value)


# ========================================================== contest hierarchy
@njit(cache=True, nogil=True)
def win_probability(eta: float, f_i: float, f_j: float) -> float:
    """Probability that an individual of force ``f_i`` beats one of force
    ``f_j``: 1 / (1 + exp(-eta (f_i - f_j)))."""
    return 1.0 / (1.0 + math.exp(-eta * (f_i - f_j)))


@njit(cache=True, nogil=True)
def hierarchy_steps(side: int, pos: Ints, first: NDArray[np.int32], second: NDArray[np.int32],
                    force: Arr, wins: Ints, losses: Ints, eta: float, mu: float, linear: bool,
                    n_steps: int, rng: NDArray[np.uint64]) -> int:
    """``n_steps`` time steps of the lattice simulation, in place.  Returns the
    number of fights.

    ``pos[i]`` is the site of individual i (row * side + column); ``first`` and
    ``second`` hold the occupants of every site (-1: none; ``second`` is only
    used when ``first`` is).  One time step:

    1. every individual in turn (in the order of their numbers) picks one of
       the four neighbouring sites at random (the lattice is periodic) and
       moves there unless that site already holds two individuals;
    2. at every site that now holds two, they fight;
    3. every force relaxes: F -> F - mu tanh(F) (``linear``: F -> F - mu F).
    """
    n = pos.size
    fights = 0
    for _ in range(n_steps):
        for i in range(n):
            here = pos[i]
            row = here // side
            col = here - row * side
            d = randint(rng, 4)
            if d == 0:
                row = row + 1 if row + 1 < side else 0
            elif d == 1:
                row = row - 1 if row > 0 else side - 1
            elif d == 2:
                col = col + 1 if col + 1 < side else 0
            else:
                col = col - 1 if col > 0 else side - 1
            there = row * side + col
            if there == here or second[there] >= 0:
                continue
            if first[here] == i:
                first[here] = second[here]
            second[here] = -1
            if first[there] < 0:
                first[there] = i
            else:
                second[there] = i
            pos[i] = there
        for i in range(n):
            site = pos[i]
            if first[site] != i or second[site] < 0:
                continue
            j = second[site]
            fights += 1
            if uniform(rng) < win_probability(eta, force[i], force[j]):
                force[i] += 1.0
                force[j] -= 1.0
                wins[i] += 1
                losses[j] += 1
            else:
                force[i] -= 1.0
                force[j] += 1.0
                wins[j] += 1
                losses[i] += 1
        if linear:
            for i in range(n):
                force[i] -= mu * force[i]
        else:
            for i in range(n):
                force[i] -= mu * math.tanh(force[i])
    return fights


def dominance_index(wins: Ints, losses: Ints) -> Arr:
    """X = D / (D + S) of every individual; 1/2 for one that has not fought
    (the flat profile of the source)."""
    fought = wins + losses
    out = np.full(wins.size, 0.5)
    np.divide(wins, fought, out=out, where=fought > 0)
    return out


def hierarchy_variance(wins: Ints, losses: Ints) -> float:
    """The source's order parameter sigma^2 = sum_i (X_i - 1/2)^2."""
    return float(((dominance_index(wins, losses) - 0.5) ** 2).sum())


def _hierarchy_check(spec: ModelSpec, p: Params) -> None:
    n = _whole(spec, p, "individuals", 2)
    records = _whole(spec, p, "steps_per_record", 1)
    if not float(p["density"]) > 0.0 or float(p["density"]) > 2.0:
        raise ValueError(f"{spec.id}: the density must be above 0 and at most 2 (a site holds at most "
                         "two individuals)")
    if float(p["eta"]) < 0.0 or float(p["mu"]) < 0.0:
        raise ValueError(f"{spec.id}: eta and mu must not be negative")
    if p["relaxation"] == "linear" and float(p["mu"]) > 1.0:
        raise ValueError(f"{spec.id}: with linear relaxation mu must be at most 1")
    side = lattice_side(n, float(p["density"]))
    if side > MAX_SIDE:
        raise ValueError(f"{spec.id}: the lattice would have side {side}; the largest allowed is "
                         f"{MAX_SIDE} (raise the density or lower the number of individuals)")
    if n * records > MAX_MOVES:
        raise ValueError(f"{spec.id}: individuals x steps_per_record is {n * records}; at most "
                         f"{MAX_MOVES} moves are done in one step of the engine")


def _hierarchy_begin(state: SteppedState, init: InitSpec) -> None:
    p = state.compiled.params
    n = int(p["individuals"])
    side = lattice_side(n, float(p["density"]))
    rng = generator(state.seed)
    # a uniformly random choice of N of the 2 L^2 places (two per site)
    places = rng.permutation(2 * side * side)[:n]
    pos = (places // 2).astype(np.int64)
    first = np.full(side * side, -1, np.int32)
    second = np.full(side * side, -1, np.int32)
    for i in range(n):
        if first[pos[i]] < 0:
            first[pos[i]] = i
        else:
            second[pos[i]] = i
    state.data.update(side=side, pos=pos, first=first, second=second, force=np.zeros(n),
                      wins=np.zeros(n, np.int64), losses=np.zeros(n, np.int64), fights=0, last=0,
                      rng=seed_state(np.uint64(rng.integers(0, 2**63))))


def _hierarchy_step(state: SteppedState) -> str | None:
    d, p = state.data, state.compiled.params
    d["last"] = hierarchy_steps(d["side"], d["pos"], d["first"], d["second"], d["force"], d["wins"],
                                d["losses"], float(p["eta"]), float(p["mu"]),
                                p["relaxation"] == "linear", int(p["steps_per_record"]), d["rng"])
    d["fights"] += d["last"]
    state.time = float(state.step + 1)
    return None


def _hierarchy_row(state: SteppedState) -> list[float]:
    d, p = state.data, state.compiled.params
    n = d["force"].size
    return [hierarchy_variance(d["wins"], d["losses"]) / n,
            2.0 * d["last"] / (n * int(p["steps_per_record"])), float(d["force"].std())]


def _hierarchy_scalars(state: SteppedState) -> dict[str, Any]:
    d, p = state.data, state.compiled.params
    n = d["force"].size
    sigma2 = hierarchy_variance(d["wins"], d["losses"])
    steps = state.step * int(p["steps_per_record"])
    return {"n_individuals": int(n), "lattice_side": int(d["side"]),
            "density": n / float(d["side"] ** 2), "time_steps": int(steps),
            "fights": int(d["fights"]),
            "fights_per_individual_per_step": 2.0 * d["fights"] / (n * steps) if steps else 0.0,
            "hierarchy_variance": sigma2, "hierarchy_variance_per_individual": sigma2 / n,
            "force_spread": float(d["force"].std()),
            "largest_force": float(np.abs(d["force"]).max()), "steps": state.step}


def _hierarchy_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    side = d["side"]
    return {"force": d["force"].copy(), "dominance_index": dominance_index(d["wins"], d["losses"]),
            "wins": d["wins"].copy(), "losses": d["losses"].copy(),
            "row": d["pos"] // side, "column": d["pos"] % side}


# ================================================================= ant system
def grid_towns(side: int, edge: float) -> Arr:
    """Coordinates of the towns of the source's grid problems (Fig. 11):
    ``side`` x ``side`` evenly spaced points, ``edge`` apart."""
    cols, rows = np.meshgrid(np.arange(side, dtype=np.float64), np.arange(side, dtype=np.float64))
    return np.column_stack([cols.ravel(), rows.ravel()]) * edge


def distances(towns: Arr) -> Arr:
    """Euclidean distances between all pairs of towns."""
    diff = towns[:, None, :] - towns[None, :, :]
    return np.asarray(np.sqrt((diff ** 2).sum(axis=2)), np.float64)


def tour_length(dist: Arr, tour: Ints) -> float:
    """Length of the closed tour through the towns in the order given."""
    return float(dist[tour, np.roll(tour, -1)].sum())


def log_weights(tau: Arr, attract_log: Arr, alpha: float) -> Arr:
    """alpha log(tau) + beta log(eta) for every edge (``attract_log`` is the
    second term): the logarithm of the weight of formula 4.  Minus infinity
    where the trail is exactly zero (and alpha is not), and on the diagonal."""
    with np.errstate(divide="ignore"):
        trail = alpha * np.log(tau) if alpha > 0.0 else np.zeros_like(tau)
    return np.asarray(trail + attract_log, np.float64)


@njit(cache=True, nogil=True)
def build_tours(logw: Arr, attract: Arr, starts: Ints, tours: Ints, visited: NDArray[np.bool_],
                rng: NDArray[np.uint64]) -> None:
    """One tour per ant, written to ``tours`` (one row per ant, the towns in
    the order visited).  Ant k starts at ``starts[k]`` and moves from town i to
    a town j not yet on its tour with probability proportional to
    exp(``logw[i, j]``), that is to tau^alpha eta^beta (formula 4).  The
    weights are taken relative to the largest one among the towns left, so
    that trails that differ by hundreds of orders of magnitude are still
    compared as the formula says.  If every town left has a trail of exactly
    zero (evaporated below the smallest number the machine holds) the choice
    is made with ``attract`` = eta^beta alone, which is what formula 4 gives
    for equal trails.
    """
    m, n = tours.shape
    for k in range(m):
        for j in range(n):
            visited[j] = False
        here = starts[k]
        tours[k, 0] = here
        visited[here] = True
        for s in range(1, n):
            top = -np.inf
            for j in range(n):
                if not visited[j] and logw[here, j] > top:
                    top = logw[here, j]
            pick = -1
            total = 0.0
            if top > -np.inf:
                for j in range(n):
                    if not visited[j]:
                        total += math.exp(logw[here, j] - top)
                u = uniform(rng) * total
                acc = 0.0
                for j in range(n):
                    if not visited[j]:
                        w = math.exp(logw[here, j] - top)
                        if w > 0.0:
                            pick = j
                            acc += w
                            if u < acc:
                                break
            else:
                for j in range(n):
                    if not visited[j]:
                        total += attract[here, j]
                u = uniform(rng) * total
                acc = 0.0
                for j in range(n):
                    if not visited[j]:
                        pick = j
                        acc += attract[here, j]
                        if u < acc:
                            break
            here = pick
            tours[k, s] = here
            visited[here] = True


@njit(cache=True, nogil=True)
def lay_trail(tau: Arr, tours: Ints, lengths: Arr, rho: float, q: float, best: Ints, best_length: float,
              elitist: float) -> None:
    """Formulas 1-3, in place: ``tau <- rho tau + sum_k Q / L_k`` over the ants
    k whose tour uses the edge, in both directions (the towns are joined by
    one undirected edge).  With ``elitist`` > 0 every edge of ``best`` gains
    ``elitist * Q / best_length`` as well (Sec. V-C)."""
    m, n = tours.shape
    for i in range(n):
        for j in range(n):
            tau[i, j] *= rho
    for k in range(m):
        amount = q / lengths[k]
        for s in range(n):
            a = tours[k, s]
            b = tours[k, s + 1 if s + 1 < n else 0]
            tau[a, b] += amount
            tau[b, a] += amount
    if elitist > 0.0:
        amount = elitist * q / best_length
        for s in range(n):
            a = best[s]
            b = best[s + 1 if s + 1 < n else 0]
            tau[a, b] += amount
            tau[b, a] += amount


@njit(cache=True, nogil=True)
def same_tour(tours: Ints) -> bool:
    """Whether all ants made the same tour: the same closed path, wherever it
    was started and whichever way round (the source's stagnation)."""
    m, n = tours.shape
    after = np.empty(n, np.int64)
    before = np.empty(n, np.int64)
    for s in range(n):
        a = tours[0, s]
        b = tours[0, s + 1 if s + 1 < n else 0]
        after[a] = b
        before[b] = a
    for k in range(1, m):
        for s in range(n):
            a = tours[k, s]
            b = tours[k, s + 1 if s + 1 < n else 0]
            if after[a] != b and before[a] != b:
                return False
    return True


def _ants_check(spec: ModelSpec, p: Params) -> None:
    side = _whole(spec, p, "grid_side", 2)
    ants = _whole(spec, p, "ants", 0)
    _whole(spec, p, "elitist_ants", 0)
    if side * side > MAX_TOWNS:
        raise ValueError(f"{spec.id}: at most {MAX_TOWNS} towns (grid_side up to "
                         f"{math.isqrt(MAX_TOWNS)})")
    if not float(p["grid_edge"]) > 0.0 or not float(p["Q"]) > 0.0 or not float(p["c"]) > 0.0:
        raise ValueError(f"{spec.id}: grid_edge, Q and the initial trail c must be positive")
    if float(p["alpha"]) < 0.0 or float(p["beta"]) < 0.0:
        raise ValueError(f"{spec.id}: alpha and beta must not be negative")
    if not 0.0 <= float(p["rho"]) < 1.0:
        raise ValueError(f"{spec.id}: the trail persistence rho must be at least 0 and below 1")
    if p["placement"] == "uniform" and ants % (side * side):
        raise ValueError(f"{spec.id}: with uniform placement the number of ants must be a multiple of "
                         f"the number of towns ({side * side}); 0 stands for one ant per town")


def _ants_begin(state: SteppedState, init: InitSpec) -> None:
    p = state.compiled.params
    if init.mode == "values":
        if init.values is None or len(init.values) % 2 or len(init.values) < 6:
            raise ValueError("initial values: the x coordinates of all towns, then their y "
                             "coordinates (two equal parts, at least three towns)")
        towns = np.asarray(init.values, np.float64).reshape(2, -1).T.copy()
        if not np.all(np.isfinite(towns)):
            raise ValueError("town coordinates must be finite numbers")
    else:
        towns = grid_towns(int(p["grid_side"]), float(p["grid_edge"]))
    n = towns.shape[0]
    if n > MAX_TOWNS:
        raise ValueError(f"at most {MAX_TOWNS} towns")
    dist = distances(towns)
    if np.any(dist[~np.eye(n, dtype=bool)] <= 0.0):
        raise ValueError("two towns are at the same place: the visibility 1/d of the edge between "
                         "them is not defined")
    m = int(p["ants"]) or n
    if m * n * n > MAX_CYCLE_WORK:
        raise ValueError(f"ants x towns^2 is {m * n * n}; a cycle may take at most {MAX_CYCLE_WORK}")
    rng = generator(state.seed)
    if p["placement"] == "uniform":
        if m % n:
            raise ValueError(f"with uniform placement the number of ants must be a multiple of the "
                             f"number of towns ({n})")
        starts = np.arange(m, dtype=np.int64) % n
    else:
        starts = rng.integers(0, n, m).astype(np.int64)
    eta = 1.0 / np.where(dist > 0.0, dist, 1.0)  # the visibility; the diagonal is never used
    attract = eta ** float(p["beta"])
    attract_log = float(p["beta"]) * np.log(eta)
    np.fill_diagonal(attract, 0.0)
    np.fill_diagonal(attract_log, -np.inf)
    nan = float("nan")
    state.data.update(
        towns=towns, dist=dist, attract=attract, attract_log=attract_log, tau=np.full((n, n), float(p["c"])), starts=starts,
        tours=np.zeros((m, n), np.int64), visited=np.zeros(n, np.bool_), lengths=np.full(m, nan),
        best=np.arange(n, dtype=np.int64), best_length=nan, best_cycle=0, stagnated=False,
        rng=seed_state(np.uint64(rng.integers(0, 2**63))))


def _ants_step(state: SteppedState) -> str | None:
    d, p = state.data, state.compiled.params
    logw = log_weights(d["tau"], d["attract_log"], float(p["alpha"]))
    build_tours(logw, d["attract"], d["starts"], d["tours"], d["visited"], d["rng"])
    tours, dist = d["tours"], d["dist"]
    d["lengths"] = dist[tours, np.roll(tours, -1, axis=1)].sum(axis=1)
    k = int(np.argmin(d["lengths"]))
    if not d["lengths"][k] >= d["best_length"]:  # also true before the first cycle (no best yet)
        d["best_length"] = float(d["lengths"][k])
        d["best"] = tours[k].copy()
        d["best_cycle"] = state.step + 1
    lay_trail(d["tau"], tours, d["lengths"], float(p["rho"]), float(p["Q"]), d["best"],
              d["best_length"], float(p["elitist_ants"]))
    state.time = float(state.step + 1)
    d["stagnated"] = bool(same_tour(tours))
    return "absorbed" if d["stagnated"] else None


def _ants_row(state: SteppedState) -> list[float]:
    d = state.data
    lengths = d["lengths"]
    if not np.isfinite(d["best_length"]):  # before the first cycle
        nan = float("nan")
        return [nan, nan, nan, nan]
    return [float(d["best_length"]), float(lengths.min()), float(lengths.mean()), float(lengths.std())]


def _ants_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    lengths = d["lengths"]
    tau = d["tau"]
    off = tau[~np.eye(tau.shape[0], dtype=bool)]
    return {"n_towns": int(tau.shape[0]), "n_ants": int(d["tours"].shape[0]), "cycles": state.step,
            "best_tour_length": float(d["best_length"]), "best_found_in_cycle": int(d["best_cycle"]),
            "last_cycle_shortest": float(lengths.min()), "last_cycle_mean": float(lengths.mean()),
            "last_cycle_spread": float(lengths.std()), "stagnated": int(d["stagnated"]),
            "largest_trail": float(off.max()), "smallest_trail": float(off.min()), "steps": state.step}


def _ants_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    n = d["towns"].shape[0]
    place = np.empty(n, np.int64)
    place[d["best"]] = np.arange(n)
    return {"x": d["towns"][:, 0].copy(), "y": d["towns"][:, 1].copy(), "place_in_best_tour": place,
            "next_in_best_tour": d["best"][(place + 1) % n]}


def _ants_events(state: SteppedState) -> dict[str, NDArray[Any]]:
    """The trail on every edge at the end (each pair of towns once)."""
    tau = state.data["tau"]
    a, b = np.triu_indices(tau.shape[0], k=1)
    return {"edge_from": a.astype(np.int64), "edge_to": b.astype(np.int64), "edge_trail": tau[a, b]}


MODELS.update({
    "contest-hierarchy": AgentModel(
        series=("hierarchy variance per individual", "fights per individual per step", "force spread"),
        check=_hierarchy_check, begin=_hierarchy_begin, step=_hierarchy_step, row=_hierarchy_row,
        scalars=_hierarchy_scalars, node=_hierarchy_node, init_modes=()),
    "ant-system": AgentModel(
        series=("best tour length", "shortest tour of the cycle", "mean tour length",
                "tour length spread"),
        check=_ants_check, begin=_ants_begin, step=_ants_step, row=_ants_row,
        scalars=_ants_scalars, node=_ants_node, init_modes=(), events=_ants_events),
})
