"""Engine E11, bargaining in stationary networks (M. Manea, 'Bargaining in
stationary networks', Amer. Econ. Rev. 101 (2011) 2042-2080).

Executes :class:`~unde.spec.NetworkBargainingRule`.  Players sit at the
nodes of an undirected graph.  Each period one link ij is drawn with
probability p_ij; one of its two players, each with probability 1/2,
proposes how to split a unit surplus and the other accepts or rejects.  On
agreement both leave and are replaced by identical players at the same
nodes (the stationarity assumption); on rejection both stay.  Everyone
discounts by delta per period.

All subgame perfect equilibria give each node the same payoff v (Theorem 1),
the unique fixed point of the contraction (Eq. 2, Lemma 6)

    v_i = (1 - sum_j p_ij/2) delta v_i + sum_j (p_ij/2) max(1 - delta v_j, delta v_i),

and in equilibrium link ij reaches agreement exactly when
delta (v_i + v_j) <= 1 (the agreement network).  p_ij is 1/e for each of
the e links (``probabilities`` "uniform"), proportional to the edge
weights ("weights", e.g. pi_i pi_j for Example 4), or the fixed value
``link_probability`` for every link ("fixed"; the source's Example 1 keeps
p = 1/5 on the four links of g2, so the probabilities need not add up to
one, the rest of the time nobody is matched).

One engine step applies the map once; the run stops when no payoff moves
by more than ``tolerance``.  Alongside, the limit payoffs as delta -> 1 are
computed by the algorithm of Definition 1 / Theorem 4: at step s, with
players N_s and network g_s induced on them,

    r_s = min |L_gs(M)| / |M|  over non-empty g_s-independent M in N_s,

stop if r_s >= 1 (everyone left gets 1/2); otherwise the union M_s of all
minimisers gets x_s = r_s / (1 + r_s), their neighbours L_s = L_gs(M_s) get
1 - x_s, and both leave.  Independent sets are enumerated exhaustively, so
this part is done only on graphs of at most ``LIMIT_NODES`` nodes.

The source assumes every player has a link; an isolated node is never
matched and gets 0, both from the map and from the algorithm (r = 0).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, NetworkBargainingRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

#: largest graph on which the limit algorithm (exhaustive over independent sets) runs
LIMIT_NODES = 20


def links(graph: Any) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64] | None]:
    """Each undirected link once (i < j), with its weight if the graph has weights."""
    src = np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr))
    dst = graph.indices.astype(np.int64)
    keep = src < dst
    w = None if graph.weights is None else graph.weights[keep].astype(np.float64)
    return src[keep].astype(np.int64), dst[keep], w


def bargaining_map(v: NDArray[np.float64], i: NDArray[np.int64], j: NDArray[np.int64],
                   p: NDArray[np.float64], delta: float) -> NDArray[np.float64]:
    """The map f_delta of Eq. (2)."""
    n = v.size
    out = np.zeros(n)
    np.add.at(out, i, p / 2 * np.maximum(1 - delta * v[j], delta * v[i]))
    np.add.at(out, j, p / 2 * np.maximum(1 - delta * v[i], delta * v[j]))
    stay = 1 - np.bincount(np.concatenate([i, j]), np.concatenate([p, p]) / 2, minlength=n)
    return out + stay * delta * v


def limit_payoffs(n: int, i: NDArray[np.int64], j: NDArray[np.int64]
                  ) -> tuple[list[Fraction], list[dict[str, Any]]]:
    """Limit payoffs by the algorithm of Definition 1 (Theorem 4), as exact fractions, and the
    record (r_s, M_s, L_s) of each step."""
    nbr = [0] * n
    for a, b in zip(i.tolist(), j.tolist(), strict=True):
        nbr[a] |= 1 << b
        nbr[b] |= 1 << a
    left = (1 << n) - 1
    pay: list[Fraction | None] = [None] * n
    steps: list[dict[str, Any]] = []
    while left:
        best: Fraction | None = None
        union = 0
        players = [u for u in range(n) if left >> u & 1]

        def grow(k: int, chosen: int, forbidden: int, cover: int) -> None:
            nonlocal best, union
            if chosen:
                r = Fraction(bin(cover).count("1"), bin(chosen).count("1"))
                if best is None or r < best:
                    best, union = r, chosen
                elif r == best:
                    union |= chosen
            for t in range(k, len(players)):  # noqa: B023  (grow runs inside this iteration)
                u = players[t]  # noqa: B023
                if not forbidden >> u & 1:
                    grow(t + 1, chosen | 1 << u, forbidden | nbr[u] | 1 << u,
                         cover | (nbr[u] & left))  # noqa: B023

        grow(0, 0, 0, 0)
        assert best is not None
        if best >= 1:
            for u in players:
                pay[u] = Fraction(1, 2)
            steps.append({"r": best, "M": [], "L": [], "rest": players})
            break
        cover = 0
        for u in range(n):
            if union >> u & 1:
                cover |= nbr[u] & left
        x = best / (1 + best)
        m_s = [u for u in range(n) if union >> u & 1]
        l_s = [u for u in range(n) if cover >> u & 1]
        for u in m_s:
            pay[u] = x
        for u in l_s:
            pay[u] = 1 - x
        steps.append({"r": best, "M": m_s, "L": l_s, "rest": []})
        left &= ~(union | cover)
    return [Fraction(1, 2) if x is None else x for x in pay], steps


class NetworkBargainingEngine(SteppedEngine):
    """Engine E11 for bargaining in stationary networks (see the module docstring)."""

    code = "E11"
    default_max_steps = 10_000_000
    time_label = "Iterations"
    substrate_kinds = ("static",)

    NAMES = ("delta", "tolerance", "link_probability")

    def _values(self, params: dict[str, Any], rule: NetworkBargainingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in self.NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, NetworkBargainingRule)
        v = self._values(params, rule)
        if not 0 < v["delta"] < 1:
            raise ValueError(f"{spec.id}: the discount factor must lie strictly between 0 and 1")
        if v["tolerance"] <= 0:
            raise ValueError(f"{spec.id}: the tolerance must be positive")
        if rule.probabilities == "fixed" and not 0 < v["link_probability"] <= 1:
            raise ValueError(f"{spec.id}: the link probability must lie in (0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        i, j, w = links(graph)
        n = graph.n_nodes
        if i.size == 0:
            raise ValueError(f"{spec.id}: the network needs at least one link")
        if rule.probabilities == "uniform":
            p = np.full(i.size, 1.0 / i.size)
        elif rule.probabilities == "weights":
            if w is None or np.any(w <= 0):
                raise ValueError(f"{spec.id}: link probabilities from weights need positive weights")
            p = w / w.sum()
        else:
            p = np.full(i.size, v["link_probability"])
            if p.sum() > 1 + 1e-12:
                raise ValueError(f"{spec.id}: fixed link probabilities add up to more than one")
        return {**v, "n": n, "i": i, "j": j, "p": p}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("largest change", "smallest payoff", "largest payoff", "links in agreement")

    def _agree(self, state: SteppedState) -> NDArray[np.bool_]:
        c, v = state.compiled.data, state.data["v"]
        return c["delta"] * (v[c["i"]] + v[c["j"]]) <= 1 + 1e-12

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        lim = steps = None
        if c["n"] <= LIMIT_NODES:
            lim, steps = limit_payoffs(c["n"], c["i"], c["j"])
        state.data.update(v=np.zeros(c["n"]), change=float("nan"), iters=0, limit=lim,
                          limit_steps=steps)

    def _row(self, state: SteppedState) -> list[float]:
        v = state.data["v"]
        return [state.data["change"], float(v.min()), float(v.max()),
                float(self._agree(state).sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        new = bargaining_map(d["v"], c["i"], c["j"], c["p"], c["delta"])
        d["change"] = float(np.abs(new - d["v"]).max())
        d["v"] = new
        d["iters"] += 1
        state.time = float(d["iters"])
        return "absorbed" if d["change"] < c["tolerance"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        v = d["v"]
        agree = self._agree(state)
        lhs = (1 - c["delta"]) * v
        rhs = np.zeros(c["n"])
        np.add.at(rhs, c["i"], c["p"] / 2 * np.maximum(1 - c["delta"] * (v[c["i"]] + v[c["j"]]), 0))
        np.add.at(rhs, c["j"], c["p"] / 2 * np.maximum(1 - c["delta"] * (v[c["i"]] + v[c["j"]]), 0))
        out: dict[str, Any] = {
            "iterations": d["iters"], "change": d["change"],
            "lemma_2_residual": float(np.abs(lhs - rhs).max()),
            "payoffs": v.tolist(), "agreement_links": int(agree.sum()), "links": int(agree.size),
            "disagreement": [[int(a), int(b)] for a, b, ok in zip(c["i"], c["j"], agree, strict=True)
                             if not ok],
            "probability_total": float(c["p"].sum()),
        }
        if d["limit"] is not None:
            lim = np.array([float(x) for x in d["limit"]])
            out.update(limit_payoffs=lim.tolist(),
                       limit_steps=[{"r": float(s["r"]), "M": s["M"], "L": s["L"]}
                                    for s in d["limit_steps"]],
                       equitable=bool(np.all(lim == 0.5)),
                       gap_to_limit=float(np.abs(v - lim).max()))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        out = {"payoff": d["v"].copy()}
        if d["limit"] is not None:
            out["limit payoff"] = np.array([float(x) for x in d["limit"]])
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c = state.compiled.data
        return {"tail": c["i"].copy(), "head": c["j"].copy(),
                "agreement": self._agree(state).astype(np.float64), "probability": c["p"].copy()}
