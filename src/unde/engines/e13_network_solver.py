"""Engine E13: balance equations solved on the whole network.

Executes :class:`~unde.spec.NetworkSolveRule` specs.  The shared kernel is
:func:`solve_potentials`: given a conductance on every edge, a net injection at
every node and some nodes held at fixed values, it finds the node values x with

    sum over neighbours k of  g_ik (x_i - x_k)  =  injection_i      (free nodes i)

by one sparse linear solve.  The flow on an edge is then g_ik (x_i - x_k).

* DC power flow (PM-149) is one such solve: x are the bus angles, g the line
  susceptances, the injections are given (Cetinay et al. 2018, Eq. 4).
* The random fuse network (PM-188) is a cascade built around it: x are the node
  voltages between two bars, and after every burnt fuse the voltages are solved
  again (de Arcangelis, Redner, Herrmann 1985).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numba import njit
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, NetworkSolveRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: two voltage drops (or a node's supply and demand) closer than this, relative
#: to the largest, are treated as equal.  It only absorbs the rounding error of
#: the linear solve, which is many orders of magnitude smaller.
RTOL = 1e-9

#: systems with more unknowns than this are first tried with conjugate gradients
#: (see :func:`solve_potentials`)
DIRECT_LIMIT = 3000


# ---------------------------------------------------------------- kernels
def edge_list(graph: Any) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """The edges of an undirected graph, each once, as ``(u, v, weight)`` with
    ``u < v``, ordered by ``u`` and then ``v``.  Unweighted graphs get weight 1."""
    n = graph.n_nodes
    u = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.indptr))
    v = graph.indices.astype(np.int64)
    w = np.ones(v.size) if graph.weights is None else np.asarray(graph.weights, np.float64)
    keep = u < v
    return u[keep], v[keep], w[keep]


def solve_potentials(
    n: int,
    eu: NDArray[np.int64],
    ev: NDArray[np.int64],
    conductance: NDArray[np.float64],
    injection: NDArray[np.float64],
    fixed: NDArray[np.int64],
    fixed_value: NDArray[np.float64],
    method: str = "auto",
) -> NDArray[np.float64]:
    """Node values x with ``sum_k g_ik (x_i - x_k) = injection_i`` at every node
    that is not fixed, and ``x = fixed_value`` at the fixed nodes.

    Edges with zero conductance are absent.  A connected piece of the network
    without a fixed node has no reference level: its nodes get ``nan``.

    ``method="direct"`` factorises the matrix (sparse LU with a symmetric
    ordering): accurate to rounding and fast on lattice-like networks, but the
    factors of a large random network do not stay sparse.  ``"auto"`` therefore
    uses the factorisation up to :data:`DIRECT_LIMIT` unknowns and above that
    tries conjugate gradients first (the matrix is symmetric positive definite),
    keeping the result only if the equations are met to a relative 1e-9 and
    falling back to the factorisation otherwise.
    """
    live = conductance > 0
    eu, ev, g = eu[live], ev[live], conductance[live]
    adj = sp.coo_array((np.concatenate([g, g]), (np.concatenate([eu, ev]), np.concatenate([ev, eu]))),
                       shape=(n, n)).tocsr()
    lap = (sp.diags_array(np.asarray(adj.sum(axis=1)).ravel()) - adj).tocsr()
    _, label = connected_components(adj, directed=False)
    x = np.full(n, np.nan)
    is_fixed = np.zeros(n, np.bool_)
    is_fixed[fixed] = True
    x[fixed] = fixed_value
    anchored = np.zeros(int(label.max()) + 1 if n else 0, np.bool_)
    anchored[label[fixed]] = True
    free = np.flatnonzero(anchored[label] & ~is_fixed)
    if free.size:
        rhs = injection[free] - lap[free][:, fixed] @ np.asarray(fixed_value, np.float64)
        x[free] = _solve_spd(lap[free][:, free], rhs, method)
    return x


@njit(cache=True)
def _conjugate_gradient(indptr, indices, data, rhs, rtol, max_iter):  # type: ignore[no-untyped-def]
    """Jacobi-preconditioned conjugate gradients for a symmetric positive definite
    CSR matrix.  Returns ``(x, converged)``; converged means the residual norm
    fell below ``rtol`` times the norm of ``rhs``.  Plain loops, so the result
    does not depend on the number of threads."""
    n = rhs.shape[0]
    inv_diag = np.empty(n)
    for i in range(n):
        d = 1.0
        for k in range(indptr[i], indptr[i + 1]):
            if indices[k] == i:
                d = data[k]
        inv_diag[i] = 1.0 / d
    x = np.zeros(n)
    r = rhs.copy()
    z = r * inv_diag
    p = z.copy()
    ap = np.empty(n)
    rz = 0.0
    bb = 0.0
    for i in range(n):
        rz += r[i] * z[i]
        bb += rhs[i] * rhs[i]
    target = rtol * rtol * bb
    for _ in range(max_iter):
        pap = 0.0
        for i in range(n):
            acc = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                acc += data[k] * p[indices[k]]
            ap[i] = acc
            pap += p[i] * acc
        alpha = rz / pap
        rr = 0.0
        rz_new = 0.0
        for i in range(n):
            x[i] += alpha * p[i]
            r[i] -= alpha * ap[i]
            z[i] = r[i] * inv_diag[i]
            rr += r[i] * r[i]
            rz_new += r[i] * z[i]
        if rr <= target:
            return x, True
        beta = rz_new / rz
        rz = rz_new
        for i in range(n):
            p[i] = z[i] + beta * p[i]
    return x, False


def _solve_spd(a: Any, rhs: NDArray[np.float64], method: str) -> NDArray[np.float64]:
    if method not in ("auto", "direct"):
        raise ValueError(f"unknown method {method!r}")
    scale = float(np.abs(rhs).max(initial=0.0))
    if scale == 0.0:
        return np.zeros(rhs.size)
    if method == "auto" and rhs.size > DIRECT_LIMIT:
        m = a.tocsr()
        x, ok = _conjugate_gradient(m.indptr, m.indices, m.data, rhs, 1e-12, 5000)
        if ok and float(np.abs(m @ x - rhs).max()) <= RTOL * scale:
            return np.asarray(x, np.float64)
    return np.asarray(splu(a.tocsc(), permc_spec="MMD_AT_PLUS_A").solve(rhs), np.float64)


def edge_flows(eu: NDArray[np.int64], ev: NDArray[np.int64], conductance: NDArray[np.float64],
               x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Flow from ``u`` to ``v`` on every edge, ``g (x_u - x_v)``; zero where
    the edge is absent or its piece of the network has no reference level."""
    with np.errstate(invalid="ignore"):
        f = conductance * (x[eu] - x[ev])
    return np.where((conductance > 0) & np.isfinite(f), f, 0.0)


def dc_power_flow(graph: Any, injections: Any) -> dict[str, NDArray[Any]]:
    """Angles and line flows of the DC power flow equations.

    ``injections[i]`` is the power fed in at node i (negative: drawn); the
    susceptance of a line is its edge weight.  Supply and demand must balance
    within every connected piece.  Returns ``angle`` (the lowest-numbered node
    of every piece is the reference, angle 0), ``line_from``, ``line_to`` and
    ``line_flow`` (from ``line_from`` to ``line_to``).
    """
    n = graph.n_nodes
    p = np.asarray(injections, np.float64)
    if p.shape != (n,):
        raise ValueError(f"injections must list one value per node ({n}), got {p.size}")
    eu, ev, b = edge_list(graph)
    if np.any(b <= 0):
        raise ValueError("line susceptances (edge weights) must be positive")
    _, label = connected_components(graph.to_scipy(), directed=False)
    n_comp = int(label.max()) + 1 if n else 0
    scale = max(float(np.abs(p).sum()), 1.0)
    surplus = np.bincount(label, weights=p, minlength=n_comp)
    if np.any(np.abs(surplus) > RTOL * scale):
        raise ValueError("supply and demand must balance (injections sum to zero) within every "
                         "connected part of the network")
    slack = np.full(n_comp, n, np.int64)
    np.minimum.at(slack, label, np.arange(n, dtype=np.int64))
    theta = solve_potentials(n, eu, ev, b, p, slack, np.zeros(n_comp))
    return {"angle": theta, "line_from": eu, "line_to": ev, "line_flow": edge_flows(eu, ev, b, theta),
            "component": label}


def node_balance(n: int, eu: NDArray[np.int64], ev: NDArray[np.int64],
                 flow: NDArray[np.float64]) -> NDArray[np.float64]:
    """Net flow leaving every node."""
    out: NDArray[np.float64] = (np.bincount(eu, weights=flow, minlength=n)
                                - np.bincount(ev, weights=flow, minlength=n))
    return out


def _hops_between(graph: Any, a: NDArray[np.int64], b: NDArray[np.int64]) -> int:
    """Fewest edges on a path from a node of ``a`` to a node of ``b``; -1 if none."""
    n = graph.n_nodes
    dist = np.full(n, -1, np.int64)
    dist[a] = 0
    target = np.zeros(n, np.bool_)
    target[b] = True
    frontier = np.asarray(a, np.int64)
    d = 0
    while frontier.size:
        if target[frontier].any():
            return d
        d += 1
        nxt = np.unique(np.concatenate([graph.indices[graph.indptr[u]:graph.indptr[u + 1]]
                                        for u in frontier])).astype(np.int64)
        frontier = nxt[dist[nxt] < 0]
        dist[frontier] = d
    return -1


def _node_list(spec: ModelSpec, name: str, value: Any, n: int) -> NDArray[np.int64]:
    arr = np.asarray(value, np.float64).ravel()
    idx = arr.astype(np.int64)
    if np.any(idx != arr) or np.any(idx < 0) or np.any(idx >= n):
        raise ValueError(f"{spec.id}: {name} must list node numbers between 0 and {n - 1}")
    if np.unique(idx).size != idx.size:
        raise ValueError(f"{spec.id}: {name} lists a node twice")
    return idx


# ---------------------------------------------------------------- engine
class NetworkSolverEngine(SteppedEngine):
    """Engine E13."""

    code = "E13"
    default_max_steps = 10_000_000
    time_label = "Step"
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, NetworkSolveRule)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, NetworkSolveRule)
        n = graph.n_nodes
        if rule.problem == "dc-power-flow":
            return {"solution": dc_power_flow(graph, params["injections"])}
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: the source defines identical fuses (resistance 1, "
                             "burning at voltage 1); a weighted network is not accepted")
        plus = _node_list(spec, "positive", params["positive"], n)
        minus = _node_list(spec, "negative", params["negative"], n)
        if np.intersect1d(plus, minus).size:
            raise ValueError(f"{spec.id}: a node cannot belong to both bars")
        length = _hops_between(graph, plus, minus)
        if length < 0:
            raise ValueError(f"{spec.id}: the two bars are not connected by the network")
        eu, ev, _w = edge_list(graph)
        bar = np.zeros(n, np.int8)
        bar[plus], bar[minus] = 1, 2
        return {"eu": eu, "ev": ev, "plus": plus, "minus": minus, "length": length, "bar": bar,
                "fixed": np.concatenate([plus, minus]),
                "fixed_value": np.concatenate([np.ones(plus.size), np.zeros(minus.size)])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        if rule.problem == "dc-power-flow":
            return ("demand", "neither", "supply")
        return ("positive bar", "negative bar", "carrying current", "no current")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.rule.problem == "dc-power-flow":
            return ("largest line flow",)
        return ("burnt fuses", "conductance", "breaking voltage")

    # ---- DC power flow ---------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        if c.rule.problem == "fuse":
            self._begin_fuse(state)
            return
        p = np.asarray(c.params["injections"], np.float64)
        tol = RTOL * max(float(np.abs(p).max(initial=0.0)), 1.0)
        state.codes = (1 + (p > tol) - (p < -tol)).astype(np.int8)
        state.data.update(solved=False)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled, state.data
        if c.rule.problem == "fuse":
            return [float(len(d["burnt"])), float(d["conductance"]), float(d["voltage"])]
        if not d["solved"]:
            return [0.0]
        return [float(np.abs(c.data["solution"]["line_flow"]).max(initial=0.0))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        state.time = float(state.step + 1)
        if state.compiled.rule.problem == "fuse":
            return self._step_fuse(state)
        state.data["solved"] = True
        return "absorbed"

    # ---- random fuse network -----------------------------------------------
    def _begin_fuse(self, state: SteppedState) -> None:
        c = state.compiled
        m = c.data["eu"].size
        p = float(c.params[c.rule.occupation])
        fuse = generator(state.seed).random(m) < p
        state.data.update(fuse=fuse, n_fuses=int(fuse.sum()), burnt=[], burnt_voltage=[],
                          burnt_conductance=[])
        self._solve_fuse(state)
        state.data.update(conductance_first=state.data["conductance"],
                          voltage_first=state.data["voltage"])

    def _solve_fuse(self, state: SteppedState) -> None:
        """Voltages with the bars at 1 and 0, the hottest fuse, and the bar voltage that burns it."""
        c, d = state.compiled, state.data
        cd = c.data
        n = c.graph.n_nodes
        eu, ev = cd["eu"], cd["ev"]
        g = d["fuse"].astype(np.float64)
        on = d["fuse"]
        adj = sp.coo_array((g[on], (eu[on], ev[on])), shape=(n, n))
        _, label = connected_components(adj, directed=False)
        spanning = bool(np.intersect1d(label[cd["plus"]], label[cd["minus"]]).size)
        codes = np.full(n, 3, np.int8)
        codes[cd["plus"]], codes[cd["minus"]] = 0, 1
        if not spanning:
            state.codes = codes
            d.update(conductance=0.0, voltage=float("nan"), hottest=-1,
                     potential=np.full(n, np.nan), drop=np.zeros(eu.size))
            return
        # always factorise: the hottest fuse is found by comparing drops that are
        # often equal in exact arithmetic, which needs voltages accurate to rounding
        x = solve_potentials(n, eu, ev, g, np.zeros(n), cd["fixed"], cd["fixed_value"], "direct")
        drop = edge_flows(eu, ev, g, x)  # unit resistance: the current equals the voltage drop
        size = np.abs(drop)
        top = float(size.max())
        hottest = int(np.flatnonzero(size >= top * (1.0 - RTOL))[0])
        # current leaving the positive bar per unit of applied voltage
        out = node_balance(n, eu, ev, drop)
        live = size > top * RTOL
        inner = cd["bar"] == 0
        codes[np.unique(np.concatenate([eu[live], ev[live]]))] = 2
        codes[~inner] = cd["bar"][~inner] - 1
        state.codes = codes
        # unit threshold: the bars must be at 1/top for the hottest fuse to reach voltage 1
        d.update(conductance=float(out[cd["plus"]].sum()), voltage=1.0 / top / cd["length"],
                 hottest=hottest, potential=x, drop=drop)

    def _step_fuse(self, state: SteppedState) -> str | None:
        d = state.data
        e = d["hottest"]
        if e < 0:
            return "absorbed"
        d["burnt"].append(e)
        d["burnt_voltage"].append(d["voltage"])
        d["burnt_conductance"].append(d["conductance"])
        d["fuse"][e] = False
        self._solve_fuse(state)
        return "absorbed" if d["hottest"] < 0 else None

    # ---- output --------------------------------------------------------------
    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled, state.data
        if c.rule.problem == "fuse":
            done = bool(d["burnt"]) and d["hottest"] < 0
            return {"n_nodes": c.graph.n_nodes, "n_fuses": d["n_fuses"], "n_burnt": len(d["burnt"]),
                    "length": int(c.data["length"]),
                    "conductance_first": float(d["conductance_first"]),
                    "conductance_last": float(d["burnt_conductance"][-1]) if done else float("nan"),
                    "voltage_first": float(d["voltage_first"]),
                    "voltage_last": float(d["burnt_voltage"][-1]) if done else float("nan")}
        s = c.data["solution"]
        p = np.asarray(c.params["injections"], np.float64)
        flow, theta = s["line_flow"], s["angle"]
        resid = node_balance(c.graph.n_nodes, s["line_from"], s["line_to"], flow) - p
        return {"n_nodes": c.graph.n_nodes, "n_lines": int(flow.size),
                "n_parts": int(s["component"].max()) + 1 if p.size else 0,
                "total_supply": float(p[p > 0].sum()),
                "largest_flow": float(np.abs(flow).max(initial=0.0)),
                "largest_angle_difference": float(np.abs(theta[s["line_from"]] - theta[s["line_to"]]).max(initial=0.0)),
                "balance_error": float(np.abs(resid).max(initial=0.0))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled, state.data
        assert state.codes is not None
        if c.rule.problem == "fuse":
            return {"final_state": state.codes.copy(), "voltage": d["potential"].copy()}
        return {"final_state": state.codes.copy(), "angle": c.data["solution"]["angle"].copy(),
                "injection": np.asarray(c.params["injections"], np.float64)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled, state.data
        if c.rule.problem == "fuse":
            e = np.asarray(d["burnt"], np.int64)
            return {"burnt_from": c.data["eu"][e], "burnt_to": c.data["ev"][e],
                    "breaking_voltage": np.asarray(d["burnt_voltage"], np.float64),
                    "conductance_before": np.asarray(d["burnt_conductance"], np.float64)}
        s = c.data["solution"]
        return {"line_from": s["line_from"], "line_to": s["line_to"], "line_flow": s["line_flow"]}
