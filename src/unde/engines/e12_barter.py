"""Agent model of engine E12 in which linked agents barter knowledge.

One rule set, registered in :data:`unde.engines.e12_agent.MODELS` when this
module is imported:

* ``knowledge-barter``  every agent (a node of the network) holds a vector of
  K knowledge levels.  In a meeting one agent is drawn at random and one of
  its links is drawn at random.  The two agents trade only if each is strictly
  ahead of the other in at least one category (a double coincidence of wants).
  They then trade in min(n_ij, n_ji) categories each way, n_ij being the
  number of categories in which i is ahead of j; if the two numbers differ,
  the categories of the larger side are drawn at random.  In a traded
  category the agent behind gains the share alpha of the difference; the
  agent ahead loses nothing (Cowan and Jonard, 'Network structure and the
  diffusion of knowledge').

One step of the engine is a block of N meetings (N the number of agents), or
of a thousandth of all meetings if that is more, so that a run is recorded at
a resolution that does not depend on N and fits in the engine's default number
of steps; the recorded time is the number of meetings so far.  The block
length only sets how often the series is recorded.  The run ends after the
number of meetings given by the parameter ``meetings``, or earlier when no
linked pair can trade any more.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..analytic_organisations import barter_expert_count
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e12_agent import MODELS, AgentModel, Params
from .rng import randint, seed_state
from .stepped import SteppedState, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

#: a run is recorded in at most this many blocks of meetings
BLOCKS = 1000


@njit(cache=True, nogil=True)
def barter(v: Floats, i: int, j: int, alpha: float, rng: NDArray[np.uint64], ahead_i: Ints,
           ahead_j: Ints) -> int:
    """Agents ``i`` and ``j`` meet; ``v[a, k]`` is agent a's knowledge of category k.

    Returns the number of categories traded in each direction (0: no trade,
    because one of the two is ahead in no category).  ``ahead_i`` and
    ``ahead_j`` are work arrays of length K.  All gains are computed from the
    levels before the meeting.
    """
    k_cat = v.shape[1]
    ni = 0
    nj = 0
    for k in range(k_cat):
        if v[i, k] > v[j, k]:
            ahead_i[ni] = k
            ni += 1
        elif v[j, k] > v[i, k]:
            ahead_j[nj] = k
            nj += 1
    m = min(ni, nj)
    if m == 0:
        return 0
    # the side that is ahead in more categories gives in m of them, drawn at random
    # (the first m entries after a partial shuffle)
    if ni > m:
        for q in range(m):
            r = q + randint(rng, ni - q)
            ahead_i[q], ahead_i[r] = ahead_i[r], ahead_i[q]
    if nj > m:
        for q in range(m):
            r = q + randint(rng, nj - q)
            ahead_j[q], ahead_j[r] = ahead_j[r], ahead_j[q]
    for q in range(m):
        k = ahead_i[q]  # i is ahead: j gains
        v[j, k] += alpha * (v[i, k] - v[j, k])
        k = ahead_j[q]  # j is ahead: i gains
        v[i, k] += alpha * (v[j, k] - v[i, k])
    return m


@njit(cache=True, nogil=True)
def meetings(v: Floats, indptr: Ints, indices: Ints, alpha: float, rng: NDArray[np.uint64],
             count: int) -> int:
    """``count`` meetings in a row: a random agent, then a random one of its
    links.  An agent without links meets nobody (the meeting still counts).
    Returns the number of meetings in which a trade took place."""
    n = v.shape[0]
    ahead_i = np.empty(v.shape[1], np.int64)
    ahead_j = np.empty(v.shape[1], np.int64)
    trades = 0
    for _ in range(count):
        i = randint(rng, n)
        deg = indptr[i + 1] - indptr[i]
        if deg == 0:
            continue
        j = indices[indptr[i] + randint(rng, deg)]
        if barter(v, i, j, alpha, rng, ahead_i, ahead_j) > 0:
            trades += 1
    return trades


@njit(cache=True, nogil=True)
def tradable_links(v: Floats, indptr: Ints, indices: Ints) -> int:
    """Number of links whose two agents could trade now (each ahead of the other
    in at least one category)."""
    n, k_cat = v.shape
    out = 0
    for i in range(n):
        for q in range(indptr[i], indptr[i + 1]):
            j = indices[q]
            if j <= i:
                continue
            a = False
            b = False
            for k in range(k_cat):
                if v[i, k] > v[j, k]:
                    a = True
                elif v[j, k] > v[i, k]:
                    b = True
            if a and b:
                out += 1
    return out


@njit(cache=True, nogil=True)
def dissimilarity(v: Floats, indptr: Ints, indices: Ints) -> float:
    """Mean over the agents with links of D(i) = (1/|Γ(i)|) Σ_{j in Γ(i)} (1/K) Σ_k |V_ik − V_jk|."""
    n, k_cat = v.shape
    total = 0.0
    counted = 0
    for i in range(n):
        deg = indptr[i + 1] - indptr[i]
        if deg == 0:
            continue
        s = 0.0
        for q in range(indptr[i], indptr[i + 1]):
            j = indices[q]
            for k in range(k_cat):
                s += abs(v[i, k] - v[j, k])
        total += s / (deg * k_cat)
        counted += 1
    return total / counted if counted else 0.0


def knowledge_moments(v: Floats) -> tuple[float, float]:
    """Mean over agents of an agent's mean knowledge level, and the variance of
    those agent means, (1/N) Σ μ_i² − μ̄² (the source calls it σ)."""
    mu = v.mean(axis=1)
    mean = float(mu.mean())
    return mean, float(np.mean(mu * mu) - mean * mean)


def _check(spec: ModelSpec, p: Params) -> None:
    if not 0.0 < float(p["alpha"]) <= 1.0:
        raise ValueError(f"{spec.id}: the absorbed share alpha must be above 0 and at most 1")
    for name in ("categories", "meetings"):
        value = float(p[name])
        if value != int(value) or value < 1:
            raise ValueError(f"{spec.id}: {name} must be a whole number, at least 1")
    if int(p["categories"]) < 2:
        raise ValueError(f"{spec.id}: a trade needs at least two categories of knowledge")
    if float(p["initial_max"]) <= 0.0:
        raise ValueError(f"{spec.id}: initial_max must be positive")
    if not 0.0 <= float(p["expert_share"]) <= 1.0:
        raise ValueError(f"{spec.id}: expert_share must lie between 0 and 1")
    if float(p["expert_level"]) < 0.0:
        raise ValueError(f"{spec.id}: expert_level must not be negative")


def _prepare(spec: ModelSpec, graph: Any, p: Params) -> dict[str, Any]:
    if graph.n_edges < 1:
        raise ValueError(f"{spec.id}: the network has no links, so no pair can meet")
    return {"indptr": graph.indptr.astype(np.int64), "indices": graph.indices.astype(np.int64)}


def _begin(state: SteppedState, init: InitSpec) -> None:
    if init.mode != "random":
        raise ValueError("this model draws its own start (random knowledge levels and experts): "
                         "use init mode 'random'; the agents are the nodes of the network")
    p, c = state.compiled.params, state.compiled.data
    n, k_cat = int(state.compiled.graph.n_nodes), int(p["categories"])
    rng = generator(state.seed)
    v = rng.random((n, k_cat)) * float(p["initial_max"])
    experts = rng.permutation(n)[:barter_expert_count(float(p["expert_share"]), n)]
    category = np.arange(experts.size) % k_cat  # the same number of experts in every category
    v[experts, category] = float(p["expert_level"])
    expert_of = np.full(n, -1, np.int64)
    expert_of[experts] = category
    mean, var = knowledge_moments(v)
    state.data.update(v=v, mu0=v.mean(axis=1), expert_of=expert_of, mean0=mean, var0=var,
                      rng=seed_state(np.uint64(rng.integers(0, 2**63))), done=0, trades=0,
                      block_trades=0, block=0, open=tradable_links(v, c["indptr"], c["indices"]))


def _step(state: SteppedState) -> str | None:
    d, p, c = state.data, state.compiled.params, state.compiled.data
    total = int(p["meetings"])
    if d["done"] >= total or d["open"] == 0:
        return "absorbed"
    count = min(max(d["v"].shape[0], -(-total // BLOCKS)), total - d["done"])
    made = int(meetings(d["v"], c["indptr"], c["indices"], float(p["alpha"]), d["rng"], count))
    d["done"] += count
    d["trades"] += made
    d["block_trades"], d["block"] = made, count
    d["open"] = int(tradable_links(d["v"], c["indptr"], c["indices"]))
    state.time = float(d["done"])
    return "absorbed" if d["done"] >= total or d["open"] == 0 else None


def _row(state: SteppedState) -> list[float]:
    d, c = state.data, state.compiled.data
    mean, var = knowledge_moments(d["v"])
    return [mean, var, dissimilarity(d["v"], c["indptr"], c["indices"]),
            d["block_trades"] / d["block"] if d["block"] else 0.0]


def _scalars(state: SteppedState) -> dict[str, Any]:
    d, c = state.data, state.compiled.data
    mean, var = knowledge_moments(d["v"])
    return {"n_agents": int(d["v"].shape[0]), "experts": int(np.count_nonzero(d["expert_of"] >= 0)),
            "mean_knowledge": mean, "knowledge_variance": var,
            "coefficient_of_variation": float(np.sqrt(max(var, 0.0)) / mean) if mean > 0 else float("nan"),
            "dissimilarity": float(dissimilarity(d["v"], c["indptr"], c["indices"])),
            "initial_mean_knowledge": float(d["mean0"]), "initial_knowledge_variance": float(d["var0"]),
            "meetings": int(d["done"]), "trades": int(d["trades"]),
            "links_that_can_trade": int(d["open"]), "exhausted": int(d["open"] == 0)}


def _node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"initial_mean_knowledge": d["mu0"].copy(), "mean_knowledge": d["v"].mean(axis=1),
            "best_category_level": d["v"].max(axis=1), "expert_category": d["expert_of"].copy()}


MODELS["knowledge-barter"] = AgentModel(
    series=("mean knowledge", "variance of knowledge among agents", "dis-similarity of linked agents",
            "share of meetings with a trade"),
    check=_check, begin=_begin, step=_step, row=_row, scalars=_scalars, node=_node,
    substrates=("static",), prepare=_prepare)
