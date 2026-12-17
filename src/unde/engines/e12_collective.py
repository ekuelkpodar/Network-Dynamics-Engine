"""Three more agent models of engine E12, registered in
:data:`unde.engines.e12_agent.MODELS` when this module is imported:

* ``minority-game``  an odd number of players choose one of two sides every
  round; those on the side chosen by fewer win.  Each player holds a few fixed
  strategies (tables from the last M outcomes to a side) and plays the one that
  would have won most often so far (Challet, Zhang 1997).
* ``coda``  agents on a network hold a continuous opinion (the log-odds that
  one of two alternatives is the better one) and show only a choice, its sign.
  An agent that observes a neighbour's choice moves its log-odds one fixed
  step towards it (Martins 2008).
* ``kinetic-exchange``  opinions in [-1, 1]; two agents meet and each adds the
  other's opinion times a random factor that is negative with probability p
  (Biswas, Chatterjee, Sen 2012).

One step of the engine is one round of the minority game.  For the other two
it is a block of N elementary interactions (N the number of agents) and the
recorded time is the number of interactions so far; the block length only
sets how often the series is recorded.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e12_agent import MODELS, AgentModel, Params
from .e12_pairwise import _random_pairs
from .stepped import SteppedState, generator

#: memory lengths above this are refused: the strategy tables hold N * S * 2^M entries
MAX_MEMORY = 16


def _whole(spec: ModelSpec, p: Params, name: str, least: int) -> int:
    value = float(p[name])
    if value != int(value) or value < least:
        raise ValueError(f"{spec.id}: {name} must be a whole number of at least {least}")
    return int(value)


def _late(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """The second half of a recorded series (the first half is left out as a transient)."""
    return values[values.shape[0] // 2:]


# =============================================================== minority game
# entries of the integer counters shared with the kernel
_HISTORY, _ATTENDANCE, _WINNERS, _SWITCHES = range(4)


@njit(cache=True, nogil=True)
def _mg_round(strategies: NDArray[np.int8], points: NDArray[np.int64], using: NDArray[np.int64],
              won: NDArray[np.int64], switched: NDArray[np.int64],
              u: NDArray[np.float64], c: NDArray[np.int64]) -> None:
    """One round of the minority game.

    ``strategies[i, s, h]`` is the side (1 for A, 0 for B) strategy s of player
    i prescribes after the history h (the last M outcomes read as a binary
    number, the latest outcome in the lowest bit; an outcome is 1 when A was
    the minority side).  ``points`` are the virtual points of the strategies,
    ``using[i]`` the strategy player i used last.

    A player keeps the strategy in use unless another one has strictly more
    points; it then takes one of those with the most points, each equally
    likely (``u[i]`` decides).  The minority side wins; every strategy that
    prescribed it gains a virtual point and every player on it a real point
    (``won``).
    """
    n, n_strategies = using.size, points.shape[1]
    h = c[_HISTORY]
    attendance = 0
    switches = 0
    for i in range(n):
        best = points[i, 0]
        for s in range(1, n_strategies):
            if points[i, s] > best:
                best = points[i, s]
        if points[i, using[i]] < best:
            ties = 0
            for s in range(n_strategies):
                if points[i, s] == best:
                    ties += 1
            pick = int(u[i] * ties)
            for s in range(n_strategies):
                if points[i, s] == best:
                    if pick == 0:
                        using[i] = s
                        break
                    pick -= 1
            switched[i] += 1
            switches += 1
        attendance += strategies[i, using[i], h]
    outcome = 1 if 2 * attendance < n else 0
    winners = attendance if outcome == 1 else n - attendance
    for i in range(n):
        if strategies[i, using[i], h] == outcome:
            won[i] += 1
        for s in range(n_strategies):
            if strategies[i, s, h] == outcome:
                points[i, s] += 1
    c[_HISTORY] = ((h << 1) | outcome) & (strategies.shape[2] - 1)
    c[_ATTENDANCE] = attendance
    c[_WINNERS] = winners
    c[_SWITCHES] = switches


def _mg_check(spec: ModelSpec, p: Params) -> None:
    memory = _whole(spec, p, "M", 1)
    _whole(spec, p, "S", 1)
    if memory > MAX_MEMORY:
        raise ValueError(f"{spec.id}: the memory M must be at most {MAX_MEMORY} "
                         "(every strategy is a table with 2^M entries)")


def _mg_begin(state: SteppedState, init: InitSpec) -> None:
    if init.mode != "random":
        raise ValueError("this model starts from a number of players with random strategies: "
                         "use init mode 'random' with a count")
    n = int(init.count)
    if n < 3 or n % 2 == 0:
        raise ValueError("the number of players must be odd (so that one side is always the "
                         "minority) and at least 3")
    p = state.compiled.params
    memory, n_strategies = int(float(p["M"])), int(float(p["S"]))
    rng = generator(state.seed)
    strategies = rng.integers(0, 2, size=(n, n_strategies, 2 ** memory), dtype=np.int8)
    using = rng.integers(0, n_strategies, size=n).astype(np.int64)
    counters = np.zeros(4, np.int64)
    counters[_HISTORY] = int(rng.integers(0, 2 ** memory))
    counters[_ATTENDANCE] = -1
    state.data.update(rng=rng, strategies=strategies, points=np.zeros((n, n_strategies), np.int64),
                      using=using, won=np.zeros(n, np.int64), switched=np.zeros(n, np.int64),
                      c=counters)


def _mg_step(state: SteppedState) -> str | None:
    d = state.data
    u = d["rng"].random(d["using"].size)
    _mg_round(d["strategies"], d["points"], d["using"], d["won"], d["switched"], u, d["c"])
    state.time = float(state.step + 1)
    return None


def _mg_row(state: SteppedState) -> list[float]:
    c = state.data["c"]
    n = state.data["using"].size
    if c[_ATTENDANCE] < 0:  # before the first round there is no attendance
        return [float("nan"), float("nan"), float("nan")]
    return [float(c[_ATTENDANCE]), float(c[_WINNERS] / n), float(c[_SWITCHES] / n)]


def _mg_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    n, rounds = d["using"].size, state.step
    out: dict[str, Any] = {"n_players": int(n), "rounds": int(rounds)}
    attendance = np.asarray(state.rows, np.float64)[1:, 0]  # row 0 is the start, before any round
    if rounds == 0:
        nan = float("nan")
        out.update(late_mean_attendance=nan, late_attendance_variance=nan, late_variance_per_player=nan,
                   mean_success_rate=nan, best_success_rate=nan, worst_success_rate=nan,
                   mean_switching_rate=nan)
        return out
    late = _late(attendance)
    rate = d["won"] / rounds
    out.update(late_mean_attendance=float(late.mean()), late_attendance_variance=float(late.var()),
               late_variance_per_player=float(late.var() / n),
               mean_success_rate=float(rate.mean()), best_success_rate=float(rate.max()),
               worst_success_rate=float(rate.min()),
               mean_switching_rate=float(d["switched"].mean() / rounds))
    return out


def _mg_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    rounds = max(state.step, 1)
    return {"success_rate": d["won"] / rounds, "switching_rate": d["switched"] / rounds,
            "points": d["won"].copy(), "strategy_in_use": d["using"].copy()}


# ======================================================================== CODA
#: the source's initial condition: the probability of each agent is drawn from one of these
#: two intervals, each equally likely, uniformly within it (Martins 2008, Sec. 3)
CODA_START = ((0.4, 0.49), (0.51, 0.6))

_DRAWS, _FLIPS = range(2)


@njit(cache=True, nogil=True)
def _coda_voter(logodds: NDArray[np.float64], indptr: NDArray[np.int64], indices: NDArray[np.int32],
                agent: NDArray[np.int64], u: NDArray[np.float64], nu: float,
                c: NDArray[np.int64]) -> None:
    """Agent ``agent[k]`` observes one of its neighbours, each equally likely
    (``u[k]`` decides), and moves its log-odds by ``nu`` towards the choice it
    sees: up if the neighbour's log-odds are zero or more, down otherwise.  An
    agent without neighbours observes nobody."""
    for k in range(agent.size):
        i = agent[k]
        degree = indptr[i + 1] - indptr[i]
        if degree == 0:
            continue
        j = indices[indptr[i] + int(u[k] * degree)]
        before = logodds[i] >= 0.0
        if logodds[j] >= 0.0:
            logodds[i] += nu
        else:
            logodds[i] -= nu
        if (logodds[i] >= 0.0) != before:
            c[_FLIPS] += 1
    c[_DRAWS] += agent.size


@njit(cache=True, nogil=True)
def _coda_sznajd(logodds: NDArray[np.float64], indptr: NDArray[np.int64], indices: NDArray[np.int32],
                 agent: NDArray[np.int64], u: NDArray[np.float64], nu: float,
                 stamp: NDArray[np.int64], c: NDArray[np.int64]) -> None:
    """Agent ``agent[k]`` and one of its neighbours, each equally likely, form a
    pair.  If the two make the same choice, every other neighbour of either
    moves its log-odds by ``nu`` towards that choice (a neighbour of both
    moves once); if they differ nothing happens."""
    for k in range(agent.size):
        i = agent[k]
        degree = indptr[i + 1] - indptr[i]
        if degree == 0:
            continue
        j = np.int64(indices[indptr[i] + int(u[k] * degree)])
        up = logodds[i] >= 0.0
        if up != (logodds[j] >= 0.0) or i == j:
            continue
        shift = nu if up else -nu
        mark = c[_DRAWS] + k + 1
        stamp[i] = mark
        stamp[j] = mark
        for end in (i, j):
            for q in range(indptr[end], indptr[end + 1]):
                m = indices[q]
                if stamp[m] == mark:
                    continue
                stamp[m] = mark
                before = logodds[m] >= 0.0
                logodds[m] += shift
                if (logodds[m] >= 0.0) != before:
                    c[_FLIPS] += 1
    c[_DRAWS] += agent.size


def coda_step(alpha: float) -> float:
    """ν = ln(α/(1 - α)): the change of the log-odds per observation (Martins 2008, Eq. 3)."""
    return math.log(alpha / (1.0 - alpha))


def _coda_check(spec: ModelSpec, p: Params) -> None:
    alpha = float(p["alpha"])
    if not 0.0 < alpha < 1.0 or alpha == 0.5:
        raise ValueError(f"{spec.id}: alpha must lie strictly between 0 and 1 and differ from 0.5 "
                         "(at 0.5 an observation carries no information and nothing changes)")


def _coda_prepare(spec: ModelSpec, graph: Any, p: Params) -> dict[str, Any]:
    if graph.n_edges < 1:
        raise ValueError(f"{spec.id}: the network has no links, so nobody can observe anybody")
    src = np.repeat(np.arange(graph.n_nodes, dtype=np.int64), np.diff(graph.indptr))
    dst = graph.indices.astype(np.int64)
    keep = src < dst  # every undirected link once
    return {"src": src[keep], "dst": dst[keep], "nu": coda_step(float(p["alpha"]))}


def _coda_begin(state: SteppedState, init: InitSpec) -> None:
    n = state.compiled.graph.n_nodes
    rng = generator(state.seed)
    if init.mode == "values":
        logodds = np.asarray(init.values, np.float64)
        if logodds.ndim != 1 or logodds.size != n or not np.all(np.isfinite(logodds)):
            raise ValueError("initial log-odds must be a list of finite numbers, one per node")
    elif init.mode == "random":
        upper = rng.random(n) < 0.5
        lo = np.where(upper, CODA_START[1][0], CODA_START[0][0])
        hi = np.where(upper, CODA_START[1][1], CODA_START[0][1])
        prob = lo + (hi - lo) * rng.random(n)
        logodds = np.log(prob / (1.0 - prob))
    else:
        raise ValueError("this model starts from the source's random opinions (init mode 'random') "
                         "or from a list of log-odds, one per node ('values')")
    state.data.update(rng=rng, l=logodds.copy(), l0=logodds.copy(), c=np.zeros(2, np.int64),
                      stamp=np.zeros(n, np.int64))


def _coda_step(state: SteppedState) -> str | None:
    d, c = state.data, state.compiled.data
    graph = state.compiled.graph
    n = graph.n_nodes
    agent = d["rng"].integers(0, n, size=n)
    u = d["rng"].random(n)
    if state.compiled.params["interaction"] == "voter":
        _coda_voter(d["l"], graph.indptr, graph.indices, agent, u, c["nu"], d["c"])
    else:
        _coda_sznajd(d["l"], graph.indptr, graph.indices, agent, u, c["nu"], d["stamp"], d["c"])
    state.time = float(d["c"][_DRAWS])
    return None


def _coda_disagreeing(state: SteppedState) -> float:
    c = state.compiled.data
    up = state.data["l"] >= 0.0
    return float(np.count_nonzero(up[c["src"]] != up[c["dst"]]) / c["src"].size)


def _coda_row(state: SteppedState) -> list[float]:
    logodds = state.data["l"]
    return [float(np.count_nonzero(logodds >= 0.0) / logodds.size),
            float(np.abs(logodds).mean() / abs(state.compiled.data["nu"])),
            _coda_disagreeing(state)]


def _coda_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    steps = np.abs(d["l"]) / abs(state.compiled.data["nu"])
    return {"n_agents": int(steps.size), "share_choosing_a": float(np.count_nonzero(d["l"] >= 0.0) / steps.size),
            "mean_steps_from_middle": float(steps.mean()), "max_steps_from_middle": float(steps.max()),
            "disagreeing_links": _coda_disagreeing(state),
            "draws": int(d["c"][_DRAWS]), "changes_of_choice": int(d["c"][_FLIPS])}


def _coda_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"initial_log_odds": d["l0"].copy(), "log_odds": d["l"].copy(),
            "steps_from_middle": d["l"] / abs(state.compiled.data["nu"]),
            "choice": np.where(d["l"] >= 0.0, 1, -1).astype(np.int64)}


# ============================================================ kinetic exchange
@njit(cache=True, nogil=True)
def _ke_meetings(x: NDArray[np.float64], a: NDArray[np.int64], b: NDArray[np.int64],
                 u: NDArray[np.float64], size: NDArray[np.float64], p: float, q: float) -> None:
    """The meetings (a[k], b[k]) in order.  The factor of meeting k is 0 with
    probability ``q``, negative with probability ``p`` and positive otherwise
    (``u[k]`` decides), of magnitude ``size[k]``.  Both agents add the factor
    times the other's opinion of before the meeting; a result outside [-1, 1]
    is set to the bound it passed."""
    for k in range(a.size):
        if u[k] < q:
            continue
        mu = -size[k] if u[k] < q + p else size[k]
        i = a[k]
        j = b[k]
        xi = x[i]
        xj = x[j]
        x[i] = min(1.0, max(-1.0, xi + mu * xj))
        x[j] = min(1.0, max(-1.0, xj + mu * xi))


def _ke_check(spec: ModelSpec, p: Params) -> None:
    neg, absent = float(p["p"]), float(p["q"])
    if neg + absent > 1.0:
        raise ValueError(f"{spec.id}: p + q must be at most 1 (they are probabilities of "
                         "exclusive kinds of interaction)")
    if absent > 0 and p["interaction"] == "continuous":
        raise ValueError(f"{spec.id}: absent interactions (q above 0) are defined in the source "
                         "for the discrete factors only")


def _ke_begin(state: SteppedState, init: InitSpec) -> None:
    rng = generator(state.seed)
    if init.mode == "values":
        x = np.asarray(init.values, np.float64)
        if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)) or np.any(np.abs(x) > 1.0):
            raise ValueError("initial opinions must be a non-empty list of numbers between -1 and 1")
    elif init.mode == "random":
        n = int(init.count)
        if state.compiled.params["start"] == "uniform":
            x = 2.0 * rng.random(n) - 1.0
        else:
            x = np.ones(n, np.float64)
    else:
        raise ValueError("this model starts from a number of agents (init mode 'random' with a "
                         "count) or from a list of opinions ('values')")
    if x.size < 2:
        raise ValueError("needs at least two agents")
    state.data.update(rng=rng, x=x.copy(), x0=x.copy(), meetings=0)


def _ke_frozen(x: NDArray[np.float64], p: float) -> bool:
    """Whether no meeting can change anything: everyone neutral, or no negative
    factors and everyone at the same extreme."""
    if not np.any(x):
        return True
    return p == 0.0 and bool(np.all(x == 1.0) or np.all(x == -1.0))


def _ke_step(state: SteppedState) -> str | None:
    d, p = state.data, state.compiled.params
    x = d["x"]
    if _ke_frozen(x, float(p["p"])):
        return "absorbed"
    n = x.size
    a, b = _random_pairs(d["rng"], n, n)
    u = d["rng"].random(n)
    size = d["rng"].random(n) if p["interaction"] == "continuous" else np.ones(n, np.float64)
    _ke_meetings(x, a, b, u, size, float(p["p"]), float(p["q"]))
    d["meetings"] += n
    state.time = float(d["meetings"])
    return "absorbed" if _ke_frozen(x, float(p["p"])) else None


def _ke_row(state: SteppedState) -> list[float]:
    x = state.data["x"]
    return [float(abs(x.mean())), float(x.mean()),
            float(np.count_nonzero(np.abs(x) == 1.0) / x.size),
            float(np.count_nonzero(x == 0.0) / x.size)]


def _ke_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    x = d["x"]
    rows = _late(np.asarray(state.rows, np.float64))
    order = rows[:, 0]
    return {"n_agents": int(x.size), "order_parameter": float(abs(x.mean())),
            "mean_opinion": float(x.mean()),
            "late_mean_order_parameter": float(order.mean()),
            "late_mean_order_parameter_squared": float((order ** 2).mean()),
            "late_mean_order_parameter_fourth": float((order ** 4).mean()),
            "late_mean_extreme_share": float(rows[:, 2].mean()),
            "late_mean_neutral_share": float(rows[:, 3].mean()),
            "meetings": int(d["meetings"])}


def _ke_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"initial_opinion": d["x0"].copy(), "final_opinion": d["x"].copy()}


MODELS.update({
    "minority-game": AgentModel(
        series=("attendance at A", "share of winners", "share switching strategy"),
        check=_mg_check, begin=_mg_begin, step=_mg_step, row=_mg_row,
        scalars=_mg_scalars, node=_mg_node),
    "coda": AgentModel(
        series=("share choosing A", "mean steps from the middle", "disagreeing links"),
        check=_coda_check, begin=_coda_begin, step=_coda_step, row=_coda_row,
        scalars=_coda_scalars, node=_coda_node, substrates=("static",), prepare=_coda_prepare),
    "kinetic-exchange": AgentModel(
        series=("order parameter", "mean opinion", "share at ±1", "share at 0"),
        check=_ke_check, begin=_ke_begin, step=_ke_step, row=_ke_row,
        scalars=_ke_scalars, node=_ke_node),
})
