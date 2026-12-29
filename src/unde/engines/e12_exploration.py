"""Engine E12, parallel problem solving on a network (D. Lazer and A. Friedman,
'The network structure of exploration and exploitation', Administrative
Science Quarterly 52 (2007) 667-694).

Executes :class:`~unde.spec.NetworkExplorationRule`.  Each node of the
substrate is an actor holding a solution, a string of N bits, on an NK
landscape (Appendix A): bit i contributes a uniform draw that depends on bit
i and on K other bits chosen at random for it, and a solution's NK score is
the mean of the N contributions.  The score reported is the NK score as a
share of the landscape's global maximum, raised to the power 8 (the
monotonic transformation r^8 of Appendix A); the global maximum is found by
enumerating all 2^N solutions.

Each round all actors act at once on the solutions of the round before
(Behavioral Rules).  With probability ``velocity`` (the base model: 1) an
actor looks at its contacts; if one has a better solution it copies the
best of them.  With copying error e each bit on which the two differ is
copied with probability 1 - e, and the actor keeps its own solution if the
result is worse (Velocity of Information, error rate).  An actor that does
not copy (no better contact, or it did not look this round) flips one
random bit and keeps the change only if it scores higher.  The paper does
not say whether an actor that does not look this round searches; here it
does.

The run ends ("absorbed") when every actor holds the same solution and no
single-bit change improves it: nothing can change after that.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, NetworkExplorationRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("bits", "epistasis", "velocity", "error", "exponent")
MAX_BITS = 24


def landscape(n: int, k: int, rng: np.random.Generator) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """An NK landscape: ``links[i]`` lists bit i and its K partners (bit i first),
    ``table[i, c]`` the contribution of bit i for the code c of those K + 1 bits."""
    links = np.empty((n, k + 1), np.int64)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        links[i, 0] = i
        links[i, 1:] = rng.choice(others, size=k, replace=False)
    table = rng.random((n, 2 ** (k + 1)))
    return links, table


@numba.njit(cache=True)
def score(x: int, links: NDArray[np.int64], table: NDArray[np.float64]) -> float:
    """The NK score of solution ``x`` (bit i is (x >> i) & 1): the mean contribution."""
    n, kk = links.shape
    s = 0.0
    for i in range(n):
        c = 0
        for j in range(kk):
            c |= ((x >> links[i, j]) & 1) << j
        s += table[i, c]
    return s / n


@numba.njit(cache=True)
def global_max(links: NDArray[np.int64], table: NDArray[np.float64]) -> float:
    """The largest NK score over all 2^N solutions."""
    n = links.shape[0]
    best = 0.0
    for x in range(1 << n):
        s = score(x, links, table)
        if s > best:
            best = s
    return best


@numba.njit(cache=True)
def is_local_max(x: int, links: NDArray[np.int64], table: NDArray[np.float64]) -> bool:
    """Whether no single-bit change of ``x`` scores higher."""
    s = score(x, links, table)
    for b in range(links.shape[0]):
        if score(x ^ (1 << b), links, table) > s:
            return False
    return True


@numba.njit(cache=True)
def _seed(seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002  (numba's generator)


@numba.njit(cache=True)
def round_(sol: NDArray[np.int64], val: NDArray[np.float64], indptr: NDArray[np.int64],
           indices: NDArray[np.int32], links: NDArray[np.int64], table: NDArray[np.float64],
           velocity: float, error: float) -> int:
    """One round, all actors acting on the previous round's solutions.  Returns the
    number of actors that copied."""
    n_agents = sol.size
    n = links.shape[0]
    old = sol.copy()
    old_val = val.copy()
    copied = 0
    for a in range(n_agents):
        mine = old_val[a]
        target = -1
        if np.random.random() < velocity:  # noqa: NPY002  (numba's generator)
            best = mine
            for e in range(indptr[a], indptr[a + 1]):
                b = indices[e]
                if old_val[b] > best:
                    best = old_val[b]
                    target = b
        if target >= 0:
            if error == 0.0:
                cand = old[target]
            else:
                diff = old[a] ^ old[target]
                cand = old[a]
                for bit in range(n):
                    if (diff >> bit) & 1 and np.random.random() >= error:  # noqa: NPY002
                        cand ^= 1 << bit
            cv = score(cand, links, table)
            if cv >= mine:
                sol[a] = cand
                val[a] = cv
            copied += 1
        else:
            cand = old[a] ^ (1 << np.random.randint(0, n))  # noqa: NPY002
            cv = score(cand, links, table)
            if cv > mine:
                sol[a] = cand
                val[a] = cv
    return copied


class NetworkExplorationEngine(SteppedEngine):
    """Engine E12 for Lazer and Friedman's parallel problem solving (see the module
    docstring)."""

    code = "E12"
    default_max_steps = 100_000
    time_label = "Rounds"
    substrate_kinds = ("static",)

    def _values(self, params: dict[str, Any], rule: NetworkExplorationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, NetworkExplorationRule)
        v = self._values(params, rule)
        n, k = v["bits"], v["epistasis"]
        if n != int(n) or not 1 <= n <= MAX_BITS:
            raise ValueError(f"{spec.id}: the number of bits N must be a whole number from 1 "
                             f"to {MAX_BITS}")
        if k != int(k) or not 0 <= k <= n - 1:
            raise ValueError(f"{spec.id}: K must be a whole number from 0 to N - 1")
        for name in ("velocity", "error"):
            if not 0.0 <= v[name] <= 1.0:
                raise ValueError(f"{spec.id}: {name} must lie in [0, 1]")
        if v["exponent"] <= 0:
            raise ValueError(f"{spec.id}: the score exponent must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network needs at least one actor")
        return {**self._values(params, rule), "n": graph.n_nodes,
                "indptr": np.asarray(graph.indptr, np.int64),
                "indices": np.asarray(graph.indices, np.int32)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("average score", "best score", "unique solutions")

    def _scores(self, state: SteppedState) -> NDArray[np.float64]:
        c, d = state.compiled.data, state.data
        return (d["val"] / d["max"]) ** c["exponent"]

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        links, table = landscape(int(c["bits"]), int(c["epistasis"]), rng)
        sol = rng.integers(0, 1 << int(c["bits"]), size=c["n"]).astype(np.int64)
        val = np.array([score(int(x), links, table) for x in sol])
        _seed(int(rng.integers(2 ** 31)))
        state.data.update(links=links, table=table, sol=sol, val=val,
                          max=global_max(links, table), copied=0)

    def _row(self, state: SteppedState) -> list[float]:
        s = self._scores(state)
        return [float(s.mean()), float(s.max()), float(np.unique(state.data["sol"]).size)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["copied"] = round_(d["sol"], d["val"], c["indptr"], c["indices"], d["links"],
                             d["table"], c["velocity"], c["error"])
        state.time = float(state.step + 1)
        x = d["sol"]
        if np.all(x == x[0]) and is_local_max(int(x[0]), d["links"], d["table"]):
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        s = self._scores(state)
        return {"average_score": float(s.mean()), "best_score": float(s.max()),
                "unique_solutions": int(np.unique(d["sol"]).size),
                "average_nk_ratio": float((d["val"] / d["max"]).mean()),
                "found_global_max": float(np.mean(d["val"] >= d["max"] - 1e-12)),
                "copied": int(d["copied"])}
