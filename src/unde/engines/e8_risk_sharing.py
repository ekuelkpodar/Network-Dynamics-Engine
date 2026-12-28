"""Engine E8, consumption risk-sharing in social networks (A. Ambrus, M.
Mobius and A. Szeidl, 'Consumption risk-sharing in social networks', Amer.
Econ. Rev. 104 (2014) 149-182, read as the working paper of November 2012).

Executes :class:`~unde.spec.RiskSharingRule`.  Agents sit at the nodes of a
social network; each link ij carries a capacity c(i, j) > 0, the value of
the relationship, which works as social collateral: an agent honours a
promised transfer to a neighbour only if it is worth less than the link,
so |t_ij| <= c(i, j) (Section 1).  Capacities are the edge weights, or on an
unweighted graph ``capacity`` divided by the mean degree, so that the
capacity per agent is ``capacity`` on a regular graph (the 'total capacity
per agent' of Figure 5).

Each period endowments e_i are drawn independently (``shocks`` "uniform" on
[-1, 1], or "binary" +-1, the two distributions of the paper's
simulations), everyone sees them, and transfers t_ij = -t_ji along links
give consumption x_i = e_i - sum_j t_ij.  The constrained-efficient
arrangement with equal planner weights and quadratic utility (footnote 23;
Proposition 3) solves

    minimise sum_i x_i^2   subject to   |t_ij| <= c(i, j) on every link,

a convex quadratic programme solved here to high accuracy.  Its optimum
splits the agents into risk-sharing islands (Proposition 5): components of
the links that are not at capacity (or join agents who consume the same), inside which consumption is equal,
while every link between islands is used to the full, from the richer
island to the poorer.

One engine step is one period; the run lasts ``periods`` periods and
reports the dispersion SDISP = sqrt(mean_i (x_i - e_bar)^2) (Eq. 2) of each
period, the number of islands, and the same for autarky.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RiskSharingRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator


def link_list(graph: Any) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64] | None]:
    src = np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr))
    dst = graph.indices.astype(np.int64)
    keep = src < dst
    w = None if graph.weights is None else graph.weights[keep].astype(np.float64)
    return src[keep].astype(np.int64), dst[keep], w


def share(e: NDArray[np.float64], i: NDArray[np.int64], j: NDArray[np.int64],
          cap: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Constrained-efficient transfers t (from i to j on each link) and consumption x for
    endowments e, minimising sum x^2 with |t| <= cap."""
    n = e.size

    def fun(t: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        out = np.bincount(i, t, minlength=n) - np.bincount(j, t, minlength=n)
        x = e - out
        return float(x @ x), -2 * (x[i] - x[j])

    res = minimize(fun, np.zeros(i.size), jac=True, method="L-BFGS-B",
                   bounds=list(zip(-cap, cap, strict=True)),
                   options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 20000, "maxcor": 30})
    t = np.clip(res.x, -cap, cap)
    x = e - (np.bincount(i, t, minlength=n) - np.bincount(j, t, minlength=n))
    return t, x


def islands(n: int, i: NDArray[np.int64], j: NDArray[np.int64], t: NDArray[np.float64],
            cap: NDArray[np.float64], x: NDArray[np.float64], tol: float = 1e-6) -> NDArray[np.int64]:
    """Island label of every agent: components of the links that are not used to capacity
    or whose two ends consume the same (a link can be exactly full with nothing to gain from
    more, as when equal sharing just fits)."""
    free = (np.abs(t) < cap - tol) | (np.abs(x[i] - x[j]) < 1e-5)
    mat = sp.coo_array((np.ones(int(free.sum())), (i[free], j[free])), shape=(n, n))
    return connected_components(mat, directed=False)[1].astype(np.int64)


def sdisp(x: NDArray[np.float64], e: NDArray[np.float64]) -> float:
    """Eq. (2) for one realisation: sqrt(mean_i (x_i - e_bar)^2)."""
    return float(np.sqrt(np.mean((x - e.mean()) ** 2)))


class RiskSharingEngine(SteppedEngine):
    """Engine E8 for risk-sharing with social collateral (see the module docstring)."""

    code = "E8"
    default_max_steps = 1_000_000
    time_label = "Periods"
    substrate_kinds = ("static",)

    def _values(self, params: dict[str, Any], rule: RiskSharingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in ("capacity", "periods")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RiskSharingRule)
        v = self._values(params, rule)
        if v["capacity"] < 0:
            raise ValueError(f"{spec.id}: capacity must be non-negative")
        if v["periods"] < 1 or v["periods"] != int(v["periods"]):
            raise ValueError(f"{spec.id}: the number of periods must be a positive whole number")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        i, j, w = link_list(graph)
        n = graph.n_nodes
        if w is not None:
            cap = w.copy()
        else:
            mean_degree = 2 * i.size / n if n else 0.0
            cap = np.full(i.size, v["capacity"] / mean_degree if mean_degree else 0.0)
        return {"n": n, "i": i, "j": j, "cap": cap, "periods": int(v["periods"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("dispersion", "autarky dispersion", "islands", "links at capacity")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(rng=generator(state.seed), done=0, disp=[], aut=[], isl=[], sat=[],
                          last=None)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        if not d["disp"]:
            return [float("nan")] * 4
        return [d["disp"][-1], d["aut"][-1], float(d["isl"][-1]), float(d["sat"][-1])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, rule, d = state.compiled.data, state.compiled.rule, state.data
        rng: np.random.Generator = d["rng"]
        n = c["n"]
        e = (rng.uniform(-1.0, 1.0, size=n) if rule.shocks == "uniform"
             else rng.choice([-1.0, 1.0], size=n))
        t, x = share(e, c["i"], c["j"], c["cap"])
        lab = islands(n, c["i"], c["j"], t, c["cap"], x)
        d["disp"].append(sdisp(x, e))
        d["aut"].append(sdisp(e, e))
        d["isl"].append(int(lab.max()) + 1 if n else 0)
        d["sat"].append(int(np.sum(np.abs(t) >= c["cap"] - 1e-6)))
        d["last"] = (e, t, x, lab)
        d["done"] += 1
        state.time = float(d["done"])
        return "absorbed" if d["done"] >= c["periods"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        out: dict[str, Any] = {"periods": d["done"]}
        if d["disp"]:
            disp, aut = np.array(d["disp"]), np.array(d["aut"])
            out.update(sdisp=float(np.sqrt(np.mean(disp ** 2))),
                       autarky_sdisp=float(np.sqrt(np.mean(aut ** 2))),
                       mean_islands=float(np.mean(d["isl"])), last_islands=d["isl"][-1],
                       full_sharing_share=float(np.mean(np.array(d["isl"]) == 1)))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        last = state.data["last"]
        if last is None:
            return {}
        e, _, x, lab = last
        return {"endowment": e.copy(), "consumption": x.copy(), "island": lab.astype(np.float64)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, last = state.compiled.data, state.data["last"]
        if last is None:
            return {}
        e, t, x, lab = last
        return {"tail": c["i"].copy(), "head": c["j"].copy(), "capacity": c["cap"].copy(),
                "transfer": t.copy(), "endowment": e.copy(), "consumption": x.copy(),
                "island": lab.copy()}
