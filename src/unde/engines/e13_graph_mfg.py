"""Engine E13, a mean field game on a graph with congestion (O. Guéant,
'Existence and uniqueness result for mean field games with congestion effect
on graphs', Appl. Math. Optim. 72 (2015) 291-303, read as arXiv:1110.3442v4).

Executes :class:`~unde.spec.GraphMfgRule`.  A continuum of players of total
mass 1 sits on the nodes of a graph.  Each player picks jump rates
lambda(i, j) to the out-neighbours j of its node i, paying the running cost

    L(i, lambda, m) = (1 + kappa m_i) / 2 * sum_j lambda_j^2      (congestion at the node left)

and earning the running payoff f(i, m) = -c m_i (crowd aversion) and, at
the horizon T, the terminal payoff g(i, m) = G 1[i = target] - c_T m_i.
The source states the G-MFG equations for any such L, f, g (Definition 2)
and leaves them general; these choices are made here.  With them the
Hamiltonian is

    H(i, p, m) = sum_j (p_j^+)^2 / (2 (1 + kappa m_i)),   dH/dp_j = p_j^+ / (1 + kappa m_i),

and the 2N equations are

    du_i/dt + H(i, (u_j - u_i)_j, m) + f(i, m) = 0,      u_i(T) = g(i, m(T)),
    dm_i/dt = sum_{j -> i} lambda*(j, i) m_j - sum_{i -> j} lambda*(i, j) m_i,  m(0) = m0,

with lambda*(i, j) = (u_j - u_i)^+ / (1 + kappa m_i).  f and g are strictly
monotone and the matrix of the uniqueness theorem (Theorem 2) is positive
for every kappa >= 0, so the equilibrium exists and is unique.

The forward-backward system is solved by damped fixed-point iteration: from a guess of
m(t), solve the Hamilton-Jacobi equations backwards (explicit Euler, with a
time step small enough to keep the scheme monotone), then the transport
equations forwards (implicit Euler, which keeps m non-negative and its sum
1), and blend the new m into the guess with a fixed weight (``damping``),
or with weight 1/(k + 1) at iteration k when the damping is 0 (fictitious
play proper).  One engine step is one such iteration.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.linalg import spsolve

from ..run.config import InitSpec, StopSpec
from ..spec import GraphMfgRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

#: graphs up to this many nodes use dense linear solves in the transport step
DENSE_NODES = 300

NAMES = ("horizon", "kappa", "aversion", "terminal_aversion", "prize", "start", "target",
         "time_steps", "iterations", "tolerance", "damping")


def edge_lists(graph: Any) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Directed edge list (source, target) of the out-adjacency."""
    src = np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr))
    return src.astype(np.int64), graph.indices.astype(np.int64)


def rates(u: NDArray[np.float64], m: NDArray[np.float64], src: NDArray[np.int64],
          dst: NDArray[np.int64], kappa: float) -> NDArray[np.float64]:
    """Optimal jump rates lambda*(i, j) = (u_j - u_i)^+ / (1 + kappa m_i) on every edge."""
    return np.maximum(u[dst] - u[src], 0.0) / (1.0 + kappa * m[src])


def hamiltonian(u: NDArray[np.float64], m: NDArray[np.float64], src: NDArray[np.int64],
                dst: NDArray[np.int64], kappa: float, n: int) -> NDArray[np.float64]:
    """H(i, (u_j - u_i)_j, m) at every node."""
    p = np.maximum(u[dst] - u[src], 0.0)
    return np.bincount(src, p * p / (2.0 * (1.0 + kappa * m[src])), minlength=n)


def solve_hjb(m: NDArray[np.float64], c: dict[str, Any]) -> NDArray[np.float64]:
    """Value function u(t_k, i) on the time grid, backwards from u(T) = g(m(T))."""
    n, k, dt = c["n"], c["steps"], c["dt"]
    src, dst, kappa = c["src"], c["dst"], c["kappa"]
    u = np.empty((k + 1, n))
    u[k] = c["prize_vec"] - c["terminal_aversion"] * m[k]
    for s in range(k, 0, -1):
        h = hamiltonian(u[s], m[s], src, dst, kappa, n)
        u[s - 1] = u[s] + dt * (h - c["aversion"] * m[s])
    return u


def solve_kfp(u: NDArray[np.float64], mbar: NDArray[np.float64], c: dict[str, Any]
              ) -> NDArray[np.float64]:
    """Distribution m(t_k, i) forwards from m0 under the rates set by u (and the guess mbar)."""
    n, k, dt = c["n"], c["steps"], c["dt"]
    src, dst, kappa = c["src"], c["dst"], c["kappa"]
    m = np.empty((k + 1, n))
    m[0] = c["m0"]
    dense = n <= DENSE_NODES
    eye = np.eye(n) if dense else sp.identity(n, format="csc")
    for s in range(k):
        lam = rates(u[s + 1], mbar[s + 1], src, dst, kappa)
        out = np.bincount(src, lam, minlength=n)
        if dense:
            gen = np.zeros((n, n))
            np.add.at(gen, (dst, src), lam)                          # inflow i <- j
            gen[np.diag_indices(n)] -= out
            m[s + 1] = np.linalg.solve(eye - dt * gen, m[s])
        else:
            sgen = sp.csc_matrix((lam, (dst, src)), shape=(n, n)) - sp.diags(out)
            m[s + 1] = spsolve((eye - dt * sgen).tocsc(), m[s])
        m[s + 1] = np.maximum(m[s + 1], 0.0)
        m[s + 1] /= m[s + 1].sum()
    return m


def hjb_residual(u: NDArray[np.float64], m: NDArray[np.float64], c: dict[str, Any]) -> float:
    """Largest |du/dt + H + f| of the discrete Hamilton-Jacobi equations (zero by construction
    for u = solve_hjb(m))."""
    worst = 0.0
    for s in range(c["steps"], 0, -1):
        h = hamiltonian(u[s], m[s], c["src"], c["dst"], c["kappa"], c["n"])
        lhs = (u[s] - u[s - 1]) / c["dt"] + h - c["aversion"] * m[s]
        worst = max(worst, float(np.abs(lhs).max()))
    return worst


class GraphMfgEngine(SteppedEngine):
    """Engine E13 for the mean field game on a graph (see the module docstring)."""

    code = "E13"
    default_max_steps = 100_000
    time_label = "Iterations"
    substrate_kinds = ("static",)
    allow_directed = True

    def _values(self, params: dict[str, Any], rule: GraphMfgRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GraphMfgRule)
        v = self._values(params, rule)
        for name in ("start", "target", "time_steps", "iterations"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["horizon"] <= 0 or v["time_steps"] < 1 or v["iterations"] < 1:
            raise ValueError(f"{spec.id}: the horizon, time steps and iterations must be positive")
        if min(v["kappa"], v["aversion"], v["terminal_aversion"]) < 0:
            raise ValueError(f"{spec.id}: congestion and aversion must be non-negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        n = graph.n_nodes
        start, target = int(v["start"]), int(v["target"])
        target = n - 1 if target < 0 else target
        if not 0 <= start < n or not 0 <= target < n:
            raise ValueError(f"{spec.id}: start and target must be nodes of the graph (0..{n - 1})")
        src, dst = edge_lists(graph)
        # a priori bound of the proof of Theorem 1 (H(i, 0, m) = 0 here); differences of u are at
        # most twice it, so rates are at most 2 bound and the explicit scheme stays monotone
        bound = v["prize"] + v["terminal_aversion"] + v["horizon"] * v["aversion"]
        dmax = int(np.diff(graph.indptr).max()) if n else 0
        steps = max(int(v["time_steps"]), math.ceil(v["horizon"] * max(dmax, 1) * 2 * bound * 1.25))
        m0 = np.zeros(n)
        if rule.start_spread:
            m0[:] = 1.0 / n
        else:
            m0[start] = 1.0
        prize_vec = np.zeros(n)
        prize_vec[target] = v["prize"]
        return {**v, "n": n, "src": src, "dst": dst, "steps": steps, "dt": v["horizon"] / steps,
                "m0": m0, "prize_vec": prize_vec, "target_node": target, "bound": bound}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("change of the distribution", "share at the target at the horizon",
                "value at the start node")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rule = state.compiled.rule
        if rule.initial_guess == "stay":
            mbar = np.repeat(c["m0"][None, :], c["steps"] + 1, axis=0)
        else:  # "at_target": everyone already at the target
            mbar = np.zeros((c["steps"] + 1, c["n"]))
            mbar[:, c["target_node"]] = 1.0
        u = solve_hjb(mbar, c)
        state.data.update(mbar=mbar, u=u, change=float("nan"), iters=0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        start = int(np.argmax(c["m0"]))
        return [d["change"], float(d["mbar"][-1, c["target_node"]]), float(d["u"][0, start])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        u = solve_hjb(d["mbar"], c)
        m_new = solve_kfp(u, d["mbar"], c)
        k = d["iters"] + 1
        d["change"] = float(np.abs(m_new - d["mbar"]).max())
        weight = 1.0 / (k + 1) if c["damping"] <= 0 else c["damping"]
        d["mbar"] = d["mbar"] + (m_new - d["mbar"]) * weight
        d["u"] = solve_hjb(d["mbar"], c)
        d["iters"] = k
        state.time = float(k)
        if d["change"] < c["tolerance"]:
            return "absorbed"
        return "step-limit" if k >= int(c["iterations"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        u, m = d["u"], d["mbar"]
        consistency = float(np.abs(solve_kfp(u, m, c) - m).max())
        return {"iterations": d["iters"], "change": d["change"], "consistency": consistency,
                "hjb_residual": hjb_residual(u, m, c), "a_priori_bound": c["bound"],
                "largest_value": float(np.abs(u).max()), "time_steps": c["steps"],
                "mass": float(m[-1].sum())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"final share": d["mbar"][-1].copy(), "value at start": d["u"][0].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        return {"m": d["mbar"].copy(), "u": d["u"].copy(),
                "t": np.linspace(0.0, c["horizon"], c["steps"] + 1)}
