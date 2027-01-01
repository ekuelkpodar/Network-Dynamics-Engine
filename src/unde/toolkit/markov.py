"""B1 finite Markov chains (extends E3 with discrete transition matrices).

Convention: **row-stochastic**. ``P[i, j]`` is the probability of moving from state i to
state j in one step, so each row sums to 1 and a distribution evolves as the row vector
``pi_{t+1} = pi_t P``. Rows are checked on construction: negative, non-finite or
non-normalised rows are rejected (tolerance ``ROW_TOL``), never renormalised silently.

Absorption quantities are solved only on the transient states that can reach an absorbing
state. A transient state that cannot reach the target set has hitting probability 0 and
expected hitting time ``inf``; it is reported, not hidden, and excluded from the linear solve.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csgraph

ROW_TOL = 1e-9
Arr = NDArray[np.float64]


@dataclass(frozen=True)
class MarkovChain:
    P: Arr
    states: tuple[str, ...]

    @classmethod
    def from_matrix(cls, matrix: Sequence[Sequence[float]] | Arr, states: Sequence[str] | None = None) -> MarkovChain:
        P = np.array(matrix, dtype=np.float64)
        if P.ndim != 2 or P.shape[0] != P.shape[1] or P.shape[0] == 0:
            raise ValueError("transition matrix must be square and non-empty")
        if np.any(~np.isfinite(P)):
            raise ValueError("transition matrix has missing or non-finite entries")
        bad = np.nonzero((P < 0).any(axis=1) | (np.abs(P.sum(axis=1) - 1.0) > ROW_TOL))[0]
        if bad.size:
            raise ValueError(f"rows {bad.tolist()} are not probability vectors (row-stochastic convention)")
        names = tuple(str(s) for s in (states if states is not None else range(len(P))))
        if len(names) != len(P) or len(set(names)) != len(names):
            raise ValueError("states must be unique and match the matrix size")
        P.setflags(write=False)
        return cls(P, names)

    @property
    def n(self) -> int:
        return len(self.P)

    def idx(self, s: str | int) -> int:
        return self.states.index(str(s))

    def absorbing(self) -> list[int]:
        return [i for i in range(self.n) if self.P[i, i] == 1.0]

    def classes(self) -> list[list[int]]:
        """Communicating classes (strong components of the transition graph)."""
        _, lab = csgraph.connected_components(self.P > 0, directed=True, connection="strong")
        out: dict[int, list[int]] = {}
        for i, c in enumerate(lab.tolist()):
            out.setdefault(c, []).append(i)
        return sorted(out.values())

    def closed_classes(self) -> list[list[int]]:
        out = []
        for c in self.classes():
            cs = set(c)
            if all(set(np.nonzero(self.P[i])[0].tolist()) <= cs for i in c):
                out.append(c)
        return out

    def period(self, state: int) -> int:
        """Period of the class of ``state`` (gcd of cycle lengths, by BFS levels)."""
        cls_ = next(c for c in self.classes() if state in c)
        cs = set(cls_)
        level = {state: 0}
        frontier = [state]
        g = 0
        while frontier:
            nxt = []
            for u in frontier:
                for v in np.nonzero(self.P[u])[0].tolist():
                    if v not in cs:
                        continue
                    if v in level:
                        g = gcd(g, level[u] + 1 - level[v])
                    else:
                        level[v] = level[u] + 1
                        nxt.append(v)
            frontier = nxt
        return g if g else 0

    def reaches(self, targets: Sequence[int]) -> NDArray[np.bool_]:
        """Which states can reach the target set (including the targets)."""
        can = np.zeros(self.n, dtype=bool)
        can[list(targets)] = True
        changed = True
        while changed:
            new = can | ((self.P > 0) & can[None, :]).any(axis=1)
            changed = bool((new != can).any())
            can = new
        return can

    def hitting_probability(self, targets: Sequence[int], avoid: Sequence[int] = ()) -> Arr:
        """h_i = P(hit ``targets`` before ``avoid`` | start i); targets give 1, avoid 0."""
        T, A = set(targets), set(avoid)
        if T & A:
            raise ValueError("targets and avoid overlap")
        h = np.zeros(self.n)
        h[list(T)] = 1.0
        stop = T | A
        can = self.reaches(list(T))
        free = [i for i in range(self.n) if i not in stop and can[i]]
        if free:
            Q = self.P[np.ix_(free, free)]
            b = self.P[np.ix_(free, list(T))].sum(axis=1) if T else np.zeros(len(free))
            h[free] = np.linalg.solve(np.eye(len(free)) - Q, b)
        return h

    def expected_hitting_time(self, targets: Sequence[int]) -> Arr:
        """k_i = E[steps to reach ``targets``]; ``inf`` where the target is not reached a.s."""
        T = set(targets)
        h = self.hitting_probability(list(T))
        k = np.full(self.n, np.inf)
        k[list(T)] = 0.0
        sure = [i for i in range(self.n) if i not in T and abs(h[i] - 1.0) < 1e-12]
        if sure:
            Q = self.P[np.ix_(sure, sure)]
            k[sure] = np.linalg.solve(np.eye(len(sure)) - Q, np.ones(len(sure)))
        return k

    def stationary(self) -> Arr:
        """The stationary distribution of an irreducible chain."""
        if len(self.classes()) != 1:
            raise ValueError("stationary() needs an irreducible chain; use closed_classes()")
        A = np.vstack([self.P.T - np.eye(self.n), np.ones(self.n)])
        b = np.zeros(self.n + 1)
        b[-1] = 1.0
        return np.linalg.lstsq(A, b, rcond=None)[0]

    def distribution(self, start: Arr, steps: int) -> Arr:
        pi = np.asarray(start, dtype=np.float64)
        for _ in range(steps):
            pi = pi @ self.P
        return pi

    def simulate(self, start: int, n_steps: int, rng: np.random.Generator) -> NDArray[np.int64]:
        cum = np.cumsum(self.P, axis=1)
        path = np.empty(n_steps + 1, dtype=np.int64)
        path[0] = start
        u = rng.random(n_steps)
        for t in range(n_steps):
            path[t + 1] = min(int(np.searchsorted(cum[path[t]], u[t], side="right")), self.n - 1)
        return path


# ----------------------------------------------------------------- examples
def gamblers_ruin(N: int, p: float) -> MarkovChain:
    """Wealth 0..N, +1 with probability p, -1 with 1 - p; 0 and N absorbing."""
    if N < 2 or not 0 < p < 1:
        raise ValueError("need N >= 2 and 0 < p < 1")
    P = np.zeros((N + 1, N + 1))
    P[0, 0] = P[N, N] = 1.0
    for i in range(1, N):
        P[i, i + 1] = p
        P[i, i - 1] = 1 - p
    return MarkovChain.from_matrix(P, [str(i) for i in range(N + 1)])


def machine_repair(n_machines: int, p_fail: float, p_repair: float) -> MarkovChain:
    """State = machines down. Each working machine fails independently with ``p_fail`` per
    step; one repairer fixes one down machine with ``p_repair`` per step (failures first)."""
    from scipy.stats import binom

    n = n_machines
    P = np.zeros((n + 1, n + 1))
    for d in range(n + 1):
        fails = binom.pmf(np.arange(n - d + 1), n - d, p_fail)
        for f, pf in enumerate(fails):
            down = d + f
            if down > 0:
                P[d, down - 1] += pf * p_repair
                P[d, down] += pf * (1 - p_repair)
            else:
                P[d, 0] += pf
    return MarkovChain.from_matrix(P, [f"{d} down" for d in range(n + 1)])


def taxi_zones(matrix: Sequence[Sequence[float]], zones: Sequence[str]) -> MarkovChain:
    """A taxi's next drop-off zone given the current one (row-stochastic)."""
    return MarkovChain.from_matrix(matrix, zones)
