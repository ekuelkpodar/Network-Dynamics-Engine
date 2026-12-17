"""Engine E1, Luby's parallel algorithms for a maximal independent set (M.
Luby, 'A simple parallel algorithm for the maximal independent set
problem', SIAM J. Comput. 15(4), 1036-1053 (1986)).

Executes :class:`~unde.spec.LubyMISRule` on a static undirected network.
One step is one execution of the body of the while loop (Section 3.1):
select an independent set I' of G' = (V', E'), add it to I, and delete I'
and its neighbours N(I') from G'.  The run stops when G' is empty.

Select steps (Sections 3.2, 3.3 and 4.4):

* A: every vertex draws a random priority; for every edge the endpoint
  with the larger priority leaves I' (so I' holds the local minima).
* B: coin(i) = 1 with probability 1/(2 d(i)) (always if d(i) = 0); X is
  the set of vertices with coin 1; for every edge inside X the endpoint of
  smaller degree leaves (the first one on ties).
* C: vertices of degree 0 join I directly.  Case 1: a vertex of degree at
  least n/16 (n = |V|) forms I' alone.  Case 2: q is a prime in [n, 2n];
  a sample point (x, y) is drawn from q^2 and coin(i) = 1 when
  (x + y i) mod q < floor(q / (2 d(i))), giving pairwise independent coins
  with probability floor(p_i q)/q.  The rest is B.
* D: as C, but Case 2 tries every sample point and keeps the one that
  deletes the most edges (deterministic).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LubyMISRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


def prime_between(n: int) -> int:
    """The smallest prime q with n <= q <= 2n (Bertrand's postulate)."""
    q = max(n, 2)
    while any(q % k == 0 for k in range(2, int(q ** 0.5) + 1)):
        q += 1
    return q


@njit(cache=True)
def _select_b(n: int, eu: NDArray[np.int64], ev: NDArray[np.int64], live_e: NDArray[np.bool_],
              deg: NDArray[np.int64], coin: NDArray[np.bool_]) -> NDArray[np.bool_]:  # pragma: no cover
    sel = coin.copy()
    for k in range(eu.size):
        if live_e[k]:
            i, j = eu[k], ev[k]
            if coin[i] and coin[j]:
                if deg[i] <= deg[j]:
                    sel[i] = False
                else:
                    sel[j] = False
    return sel


@njit(cache=True)
def _eliminated(n: int, eu: NDArray[np.int64], ev: NDArray[np.int64], live_e: NDArray[np.bool_],
                sel: NDArray[np.bool_]) -> int:  # pragma: no cover
    gone = sel.copy()
    for k in range(eu.size):
        if live_e[k]:
            if sel[eu[k]]:
                gone[ev[k]] = True
            if sel[ev[k]]:
                gone[eu[k]] = True
    count = 0
    for k in range(eu.size):
        if live_e[k] and (gone[eu[k]] or gone[ev[k]]):
            count += 1
    return count


@njit(cache=True)
def _coins(q: int, x: int, y: int, alive: NDArray[np.bool_], thresh: NDArray[np.int64]) -> NDArray[np.bool_]:
    n = alive.size  # pragma: no cover
    coin = np.zeros(n, np.bool_)
    for i in range(n):
        if alive[i]:
            coin[i] = (x + y * i) % q < thresh[i]
    return coin


@njit(cache=True)
def _best_point(q: int, eu: NDArray[np.int64], ev: NDArray[np.int64], live_e: NDArray[np.bool_],
                alive: NDArray[np.bool_], deg: NDArray[np.int64],
                thresh: NDArray[np.int64]) -> tuple[int, int, int]:  # pragma: no cover
    n = alive.size
    best, bx, by = -1, 0, 0
    for x in range(q):
        for y in range(q):
            coin = _coins(q, x, y, alive, thresh)
            sel = _select_b(n, eu, ev, live_e, deg, coin)
            c = _eliminated(n, eu, ev, live_e, sel)
            if c > best:
                best, bx, by = c, x, y
    return bx, by, best


class LubyMISEngine(SteppedEngine):
    """Engine E1 for Luby's MIS algorithms (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    substrate_kinds = ("static",)
    time_label = "Phase"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LubyMISRule)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LubyMISRule)
        n = graph.n_nodes
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        pairs = sorted({(min(u, int(v)), max(u, int(v))) for u in range(n) for v in idx[ptr[u]:ptr[u + 1]]
                        if u != int(v)})
        eu = np.asarray([a for a, _ in pairs], np.int64)
        ev = np.asarray([b for _, b in pairs], np.int64)
        if rule.algorithm == "D" and n > 2000:
            raise ValueError(f"{spec.id}: algorithm D is limited to 2000 vertices")
        return {"n": n, "eu": eu, "ev": ev, "alg": rule.algorithm, "q": prime_between(n)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("vertices left", "edges left", "independent set size")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n = c["n"]
        d.update(rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 531]))),
                 alive=np.ones(n, np.bool_), mis=np.zeros(n, np.bool_), edges_before=[], edges_after=[],
                 cases=[], phase_of=np.full(n, -1, np.int64), removed_at=np.full(n, -1, np.int64))

    def _live_edges(self, state: SteppedState) -> NDArray[np.bool_]:
        c, d = state.compiled.data, state.data
        out: NDArray[np.bool_] = d["alive"][c["eu"]] & d["alive"][c["ev"]]
        return out

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["alive"].sum()), float(self._live_edges(state).sum()), float(d["mis"].sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n, eu, ev, alg = c["n"], c["eu"], c["ev"], c["alg"]
        alive, rng = d["alive"], d["rng"]
        live_e = self._live_edges(state)
        deg = (np.bincount(eu[live_e], minlength=n) + np.bincount(ev[live_e], minlength=n)).astype(np.int64)
        case = 0
        if alg == "A":
            r = rng.random(n)
            sel = alive.copy()
            loser = np.where(r[eu] >= r[ev], eu, ev)[live_e]
            sel[loser] = False
        elif alg == "B":
            coin = alive & ((deg == 0) | (rng.random(n) < 1 / (2 * np.maximum(deg, 1))))
            sel = _select_b(n, eu, ev, live_e, deg, coin)
        else:
            sel = alive & (deg == 0)  # degree 0: straight into I
            top = int(np.argmax(np.where(alive, deg, -1)))
            if deg[top] >= n / 16 and deg[top] > 0:
                case = 1
                sel[top] = True
            elif live_e.any():
                case = 2
                q = c["q"]
                thresh = np.where(alive & (deg > 0), q // (2 * np.maximum(deg, 1)), 0).astype(np.int64)
                if alg == "C":
                    x, y = (int(v) for v in rng.integers(0, q, 2))
                else:
                    x, y, _ = _best_point(q, eu, ev, live_e, alive, deg, thresh)
                coin = _coins(q, x, y, alive, thresh)
                sel |= _select_b(n, eu, ev, live_e, deg, coin)
        before = int(live_e.sum())
        gone = sel.copy()
        gone[ev[live_e & sel[eu]]] = True
        gone[eu[live_e & sel[ev]]] = True
        d["mis"] |= sel
        d["phase_of"][sel] = state.step + 1
        d["removed_at"][gone & alive] = state.step + 1
        alive &= ~gone
        d["edges_before"].append(before)
        d["edges_after"].append(int(self._live_edges(state).sum()))
        d["cases"].append(case)
        state.time = float(state.step + 1)
        return "absorbed" if not alive.any() else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        mis, eu, ev = d["mis"], c["eu"], c["ev"]
        covered = mis.copy()
        covered[ev[mis[eu]]] = True
        covered[eu[mis[ev]]] = True
        b, a, cases = (np.asarray(d[k]) for k in ("edges_before", "edges_after", "cases"))
        two = (cases == 2) & (b > 0)
        frac = (b[two] - a[two]) / b[two]
        return {"phases": int(state.step), "mis_size": int(mis.sum()),
                "independent": not bool((mis[eu] & mis[ev]).any()), "maximal": bool(covered.all()),
                "case1_phases": int((cases == 1).sum()),
                "min_fraction_removed": float(frac.min()) if frac.size else float("nan"),
                "mean_fraction_removed": float(((b - a)[b > 0] / b[b > 0]).mean()) if (b > 0).any() else float("nan")}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"edges_before": np.asarray(d["edges_before"], np.int64),
                "edges_after": np.asarray(d["edges_after"], np.int64), "case": np.asarray(d["cases"], np.int64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"in_set": d["mis"].astype(np.int64), "phase": d["phase_of"], "removed_phase": d["removed_at"]}
