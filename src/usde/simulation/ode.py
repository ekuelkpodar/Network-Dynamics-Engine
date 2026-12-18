"""Integrate ordinary differential equations whose right-hand sides are expression trees.

Two forms:

* **ode**: one tree per state, ``d state / dt = f_state(states, parameters, t)``;
* **network-ode**: on a graph, for every node ``i`` and state ``s``

      d s_i / dt = f_s(s_i, ...) + sum_j w_ij g_s(s_i, s_j, ...)

  where ``f`` sees the node's own states under their plain names and ``g`` sees the
  node's states as ``<name>_i`` and the neighbour's as ``<name>_j``. Parameters may be
  scalars or one value per node (``f`` sees the node's value; ``g`` sees it as
  ``<param>_i`` and ``<param>_j`` too). The sum runs over the stored (CSR) neighbours
  of a UNDE :class:`~unde.graphs.StaticGraph` and is computed for all edges at once.
* **hyper-network-ode** (:func:`hyper_network_rhs`): the network-ode plus three-body terms

      ... + sum_{(j, k)} w_ijk h_s(s_i, s_j, s_k, ...)

  over directed triadic terms ``i <- {j, k}`` (``h`` sees ``<name>_i``, ``<name>_j`` and
  ``<name>_k``); edges and triadic terms are given as index arrays.

The right-hand side is only ever evaluated with :func:`usde.expressions.evaluate`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from ..expressions import Expr, ExpressionError, evaluate, variables

FloatArray = NDArray[np.float64]
RESERVED = {"t"}


@dataclass
class Trajectory:
    """A simulated time series: like UNDE's ``RunResult`` it has ``t`` and ``series``.

    ``series[name]`` has shape ``(len(t),)`` for a system without a network and
    ``(len(t), n_nodes)`` for a network system.
    """

    t: FloatArray
    series: dict[str, FloatArray]
    states: tuple[str, ...]
    success: bool = True
    message: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)

    def matrix(self) -> FloatArray:
        """States side by side: shape (len(t), n_states) or (len(t), n_states * n_nodes)."""
        cols = [self.series[s].reshape(len(self.t), -1) for s in self.states]
        return np.concatenate(cols, axis=1)


@dataclass(frozen=True)
class NetworkTerms:
    """Node term ``f`` and coupling term ``g`` of one state of a network-ode."""

    node: Expr | None
    coupling: Expr | None


def _check_names(states: Sequence[str], params: Mapping[str, Any]) -> None:
    for s in states:
        if s in RESERVED or s.endswith(("_i", "_j", "_k")):
            raise ExpressionError(f"state name {s!r} is reserved")
    clash = set(states) & set(params)
    if clash:
        raise ExpressionError(f"names used both as state and parameter: {sorted(clash)}")


def ode_rhs(rhs: Mapping[str, Expr], states: Sequence[str],
            params: Mapping[str, float]) -> Callable[[float, FloatArray], FloatArray]:
    """The function ``f(t, y)`` for an ode system, checking every variable is known."""
    _check_names(states, params)
    known = set(states) | set(params) | RESERVED
    for s in states:
        if s not in rhs:
            raise ExpressionError(f"no equation for state {s!r}")
        unknown = variables(rhs[s]) - known
        if unknown:
            raise ExpressionError(f"equation for {s!r} uses unknown names {sorted(unknown)}")
    order = [rhs[s] for s in states]
    base: dict[str, Any] = {k: float(v) for k, v in params.items()}

    def f(t: float, y: FloatArray) -> FloatArray:
        env = dict(base)
        env["t"] = t
        for k, s in enumerate(states):
            env[s] = y[k]
        return np.array([float(evaluate(e, env)) for e in order], np.float64)

    return f


def network_rhs(terms: Mapping[str, NetworkTerms], states: Sequence[str], params: Mapping[str, Any],
                graph: Any) -> Callable[[float, FloatArray], FloatArray]:
    """The function ``f(t, y)`` of a network-ode on ``graph``; ``y`` is state-major (state, node)."""
    _check_names(states, params)
    n = int(graph.n_nodes)
    pvals: dict[str, Any] = {}
    for k, v in params.items():
        arr = np.asarray(v, np.float64)
        if arr.ndim == 0:
            pvals[k] = float(arr)
        elif arr.shape == (n,):
            pvals[k] = arr
        else:
            raise ExpressionError(f"parameter {k!r} must be a number or one value per node ({n})")
    node_known = set(states) | set(pvals) | RESERVED
    pair_known = ({f"{s}_i" for s in states} | {f"{s}_j" for s in states} | {k for k in pvals}
                  | {f"{k}_i" for k in pvals} | {f"{k}_j" for k in pvals} | RESERVED)
    for s in states:
        if s not in terms:
            raise ExpressionError(f"no equation for state {s!r}")
        tm = terms[s]
        if tm.node is not None and variables(tm.node) - node_known:
            raise ExpressionError(f"node term of {s!r} uses unknown names {sorted(variables(tm.node) - node_known)}")
        if tm.coupling is not None and variables(tm.coupling) - pair_known:
            raise ExpressionError(
                f"coupling term of {s!r} uses unknown names {sorted(variables(tm.coupling) - pair_known)}")
    indptr = np.asarray(graph.indptr, np.int64)
    rows = np.repeat(np.arange(n), np.diff(indptr))
    cols = np.asarray(graph.indices, np.int64)
    w = np.ones(len(cols)) if graph.weights is None else np.asarray(graph.weights, np.float64)
    pair_params: dict[str, Any] = {}
    for k, v in pvals.items():
        pair_params[k] = v if np.ndim(v) == 0 else None
        pair_params[f"{k}_i"] = v if np.ndim(v) == 0 else v[rows]
        pair_params[f"{k}_j"] = v if np.ndim(v) == 0 else v[cols]
    pair_params = {k: v for k, v in pair_params.items() if v is not None}
    m = len(states)

    def f(t: float, y: FloatArray) -> FloatArray:
        x = y.reshape(m, n)
        node_env: dict[str, Any] = dict(pvals)
        node_env["t"] = t
        pair_env: dict[str, Any] = dict(pair_params)
        pair_env["t"] = t
        for k, s in enumerate(states):
            node_env[s] = x[k]
            pair_env[f"{s}_i"] = x[k][rows]
            pair_env[f"{s}_j"] = x[k][cols]
        out = np.zeros((m, n))
        for k, s in enumerate(states):
            tm = terms[s]
            if tm.node is not None:
                out[k] += np.broadcast_to(evaluate(tm.node, node_env), (n,))
            if tm.coupling is not None and len(cols):
                vals = np.broadcast_to(evaluate(tm.coupling, pair_env), (len(cols),)) * w
                out[k] += np.bincount(rows, weights=vals, minlength=n)
        return out.ravel()

    return f


def hyper_network_rhs(terms: Mapping[str, tuple[Expr | None, Expr | None, Expr | None]], states: Sequence[str],
                      params: Mapping[str, Any], n: int, edges: Any, triads: Any
                      ) -> Callable[[float, FloatArray], FloatArray]:
    """``f(t, y)`` of a hyper-network-ode; ``y`` is state-major (state, node).

    ``terms[s] = (node f, pairwise g, triadic h)``; ``edges`` is an ``(m, 3)`` array of
    ``(target i, source j, weight)`` and ``triads`` a ``(q, 4)`` array of ``(target i, j, k,
    weight)`` (an undirected triangle is three rows, one per target). Parameters are numbers
    or one value per node (``f`` sees the node's value, ``g`` and ``h`` see ``<p>_i`` etc.).
    """
    _check_names(states, params)
    pvals: dict[str, Any] = {}
    for key, v in params.items():
        arr = np.asarray(v, np.float64)
        if arr.ndim == 0:
            pvals[key] = float(arr)
        elif arr.shape == (n,):
            pvals[key] = arr
        else:
            raise ExpressionError(f"parameter {key!r} must be a number or one value per node ({n})")
    e = np.asarray(edges, np.float64).reshape(-1, 3)
    q = np.asarray(triads, np.float64).reshape(-1, 4)
    roles = {"i": None, "j": None, "k": None}
    idx_pair = {"i": e[:, 0].astype(np.int64), "j": e[:, 1].astype(np.int64)}
    idx_tri = {"i": q[:, 0].astype(np.int64), "j": q[:, 1].astype(np.int64), "k": q[:, 2].astype(np.int64)}
    for idx in (*idx_pair.values(), *idx_tri.values()):
        if idx.size and (idx.min() < 0 or idx.max() >= n):
            raise ValueError("edge or triad index out of range")
    names = {"node": set(states) | set(pvals) | RESERVED,
             "pair": {f"{s}_{r}" for s in [*states, *pvals] for r in "ij"} | set(pvals) | RESERVED,
             "tri": {f"{s}_{r}" for s in [*states, *pvals] for r in roles} | set(pvals) | RESERVED}
    for s in states:
        if s not in terms:
            raise ExpressionError(f"no equation for state {s!r}")
        for expr, kind in zip(terms[s], ("node", "pair", "tri"), strict=True):
            if expr is not None and variables(expr) - names[kind]:
                raise ExpressionError(f"{kind} term of {s!r} uses unknown names "
                                      f"{sorted(variables(expr) - names[kind])}")
    m = len(states)

    def f(t: float, y: FloatArray) -> FloatArray:
        x = y.reshape(m, n)
        node_env: dict[str, Any] = {**pvals, "t": t}
        pair_env: dict[str, Any] = {k: v for k, v in pvals.items() if np.ndim(v) == 0}
        pair_env["t"] = t
        tri_env = dict(pair_env)
        for b, s in enumerate(states):
            node_env[s] = x[b]
        for env, idx in ((pair_env, idx_pair), (tri_env, idx_tri)):
            for r, ix in idx.items():
                for b, s in enumerate(states):
                    env[f"{s}_{r}"] = x[b][ix]
                for key, v in pvals.items():
                    env[f"{key}_{r}"] = v if np.ndim(v) == 0 else v[ix]
        out = np.zeros((m, n))
        for b, s in enumerate(states):
            fn, g, h = terms[s]
            if fn is not None:
                out[b] += np.broadcast_to(evaluate(fn, node_env), (n,))
            if g is not None and len(e):
                vals = np.broadcast_to(evaluate(g, pair_env), (len(e),)) * e[:, 2]
                out[b] += np.bincount(idx_pair["i"], weights=vals, minlength=n)
            if h is not None and len(q):
                vals = np.broadcast_to(evaluate(h, tri_env), (len(q),)) * q[:, 3]
                out[b] += np.bincount(idx_tri["i"], weights=vals, minlength=n)
        return out.ravel()

    return f


def integrate(f: Callable[[float, FloatArray], FloatArray], y0: FloatArray, t_eval: FloatArray,
              states: Sequence[str], n_nodes: int | None = None, *, method: str = "DOP853",
              rtol: float = 1e-9, atol: float = 1e-11, max_step: float = np.inf,
              provenance: dict[str, Any] | None = None) -> Trajectory:
    """Integrate from ``t_eval[0]`` and record the states at ``t_eval``.

    A failed or non-finite integration is returned with ``success=False`` and the
    values up to the failure (padded with NaN), never raised as an exception.
    """
    t_eval = np.asarray(t_eval, np.float64)
    if t_eval.ndim != 1 or len(t_eval) < 2 or np.any(np.diff(t_eval) <= 0):
        raise ValueError("t_eval must be an increasing sequence of at least two times")
    y0 = np.asarray(y0, np.float64)

    def guarded(t: float, y: FloatArray) -> FloatArray:
        d = f(t, y)
        if not np.all(np.isfinite(d)):
            raise FloatingPointError(f"non-finite derivative at t = {t:g}")
        return d

    msg = ""
    try:
        sol = cast(Any, solve_ivp)(guarded, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval, method=method, rtol=rtol,
                        atol=atol, max_step=max_step)
        ok, msg, ys = bool(sol.success), str(sol.message), sol.y
    except FloatingPointError as e:
        ok, msg, ys = False, str(e), y0[:, None]
    full = np.full((len(y0), len(t_eval)), np.nan)
    full[:, : ys.shape[1]] = ys
    ok = ok and ys.shape[1] == len(t_eval)
    series: dict[str, FloatArray] = {}
    for k, s in enumerate(states):
        if n_nodes is None:
            series[s] = full[k]
        else:
            series[s] = full[k * n_nodes:(k + 1) * n_nodes].T.copy()
    prov = {"method": method, "rtol": rtol, "atol": atol, **(provenance or {})}
    return Trajectory(t=t_eval.copy(), series=series, states=tuple(states), success=ok, message=msg,
                      provenance=prov)
