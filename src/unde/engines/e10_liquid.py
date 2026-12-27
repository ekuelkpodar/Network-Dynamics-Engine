"""Engine E10, liquid democracy (Kahng, Mackenzie and Procaccia, J. Artif.
Intell. Res. 70 (2021) 1223).

Executes :class:`~unde.spec.LiquidDemocracyRule`.  Voter i approves voter
j if i knows j and p_j >= p_i + alpha, so approval is acyclic.  Three
mechanisms are compared on each network:

* direct voting: nobody delegates;
* random delegation, a local mechanism: every voter with an approved
  neighbour delegates to one of them chosen uniformly at random, and votes
  flow along the chains to a voter who keeps hers;
* GreedyCap (Algorithm 1), non-local: repeatedly take the remaining voter
  approved by the most remaining voters, let up to C - 1 of them (chosen at
  random) delegate to her, and remove them all.

Each voter who keeps her vote votes correctly with her competence, and the
weighted majority decides (a fair coin breaks a tie).  The chance of a
correct decision for a given delegation is estimated from ``draws``
simulated ballots, averaged over the networks of a step.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LiquidDemocracyRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("low", "high", "degree", "alpha", "cap", "min_voters", "max_voters", "steps", "trials")
DRAWS = 400


def build_network(kind: str, n: int, low: float, high: float, degree: float,
                  rng: np.random.Generator) -> tuple[NDArray[np.float64], list[NDArray[np.int64]]]:
    """Competences and, for each voter, the voters she knows."""
    if kind == "star":
        p = np.full(n, 2.0 / 3.0)
        p[0] = 0.8
        return p, [np.array([], np.int64)] + [np.array([0], np.int64)] * (n - 1)
    p = rng.uniform(low, high, n)
    k = min(int(degree), n - 1)
    knows = []
    for i in range(n):
        pick = rng.choice(n - 1, size=k, replace=False)
        knows.append(pick + (pick >= i))
    return p, knows


def approvals(p: NDArray[np.float64], knows: list[NDArray[np.int64]], alpha: float
              ) -> list[NDArray[np.int64]]:
    """A(i): the voters i knows whose competence is at least p_i + alpha."""
    return [nb[p[nb] >= p[i] + alpha - 1e-12] for i, nb in enumerate(knows)]


def random_delegation(approved: list[NDArray[np.int64]], rng: np.random.Generator
                      ) -> NDArray[np.int64]:
    """Each voter's sink under transitive delegation to a random approved neighbour."""
    target = np.array([int(rng.choice(a)) if a.size else i for i, a in enumerate(approved)])
    sink = target.copy()
    while True:  # pointer jumping; approval is acyclic so this ends
        nxt = sink[sink]
        if np.array_equal(nxt, sink):
            return sink
        sink = nxt


def greedy_cap(approved: list[NDArray[np.int64]], cap: int, rng: np.random.Generator
               ) -> NDArray[np.int64]:
    """Each voter's sink under GreedyCap (one hop, at most cap - 1 delegators each)."""
    n = len(approved)
    approvers: list[list[int]] = [[] for _ in range(n)]
    for i, a in enumerate(approved):
        for j in a:
            approvers[int(j)].append(i)
    count = np.array([len(x) for x in approvers])
    alive = np.ones(n, bool)
    sink = np.arange(n)
    heap = [(-int(c), int(rng.integers(1 << 30)), i) for i, c in enumerate(count)]
    heapq.heapify(heap)

    def remove(v: int) -> None:
        alive[v] = False
        for j in approved[v]:
            count[j] -= 1
            if alive[j]:
                heapq.heappush(heap, (-int(count[j]), int(rng.integers(1 << 30)), int(j)))

    while heap:
        c, _, i = heapq.heappop(heap)
        if not alive[i] or -c != count[i]:
            continue
        group = [j for j in approvers[i] if alive[j]]
        if len(group) > cap - 1:
            group = [group[k] for k in rng.choice(len(group), cap - 1, replace=False)]
        remove(i)
        for j in group:
            sink[j] = i
            remove(j)
    return sink


def correct_chance(sink: NDArray[np.int64], p: NDArray[np.float64], rng: np.random.Generator,
                   draws: int = DRAWS) -> float:
    """Monte Carlo chance that the weighted majority is correct."""
    n = sink.size
    weights = np.bincount(sink, minlength=n)
    keep = np.flatnonzero(weights)
    w, q = weights[keep], p[keep]
    votes = rng.random((draws, keep.size)) < q
    right = votes.astype(np.int64) @ w
    tie = 2 * right == n
    return float(np.mean((2 * right > n) + 0.5 * tie))


class LiquidDemocracyEngine(SteppedEngine):
    """Engine E10 for liquid democracy (see the module docstring)."""

    code = "E10"
    default_max_steps = 100_000
    time_label = "Voters"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: LiquidDemocracyRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LiquidDemocracyRule)
        v = self._values(params, rule)
        for name in ("degree", "cap", "min_voters", "max_voters", "steps", "trials"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if not 0.0 <= v["low"] <= v["high"] <= 1.0:
            raise ValueError(f"{spec.id}: competences must satisfy 0 <= low <= high <= 1")
        if v["max_voters"] < v["min_voters"]:
            raise ValueError(f"{spec.id}: the largest electorate is below the smallest")
        if v["alpha"] <= 0.0:
            raise ValueError(f"{spec.id}: alpha must be positive so approval is acyclic")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "network": rule.network}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("correct (direct)", "correct (random delegation)", "correct (GreedyCap)",
                "largest weight (random delegation)", "largest weight (GreedyCap)",
                "share delegating (random delegation)")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        sizes = np.unique(np.round(np.geomspace(c["min_voters"], c["max_voters"],
                                                int(c["steps"]))).astype(int))
        state.data.update(rng=generator(state.seed), sizes=sizes, row=[0.0] * 6, n=0,
                          weights=np.zeros(0))

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = int(d["sizes"][state.step])
        rng = d["rng"]
        acc = np.zeros(6)
        trials = int(c["trials"])
        for _ in range(trials):
            p, knows = build_network(c["network"], n, c["low"], c["high"], c["degree"], rng)
            approved = approvals(p, knows, c["alpha"])
            direct = np.arange(n)
            local = random_delegation(approved, rng)
            greedy = greedy_cap(approved, int(c["cap"]), rng)
            acc += [correct_chance(direct, p, rng), correct_chance(local, p, rng),
                    correct_chance(greedy, p, rng), np.bincount(local).max(),
                    np.bincount(greedy).max(), np.mean(local != direct)]
        d.update(row=(acc / trials).tolist(), n=n, weights=np.bincount(local, minlength=n))
        state.time = float(n)
        return "absorbed" if state.step + 1 >= d["sizes"].size else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        r = d["row"]
        return {"voters": d["n"], "correct_direct": r[0], "correct_random_delegation": r[1],
                "correct_greedy_cap": r[2], "gain_random_delegation": r[1] - r[0],
                "gain_greedy_cap": r[2] - r[0], "largest_weight_random": r[3],
                "largest_weight_greedy": r[4]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"weight_random_delegation": state.data["weights"].astype(np.float64)}
