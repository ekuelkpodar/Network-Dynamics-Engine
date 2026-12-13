"""Engine E3, linear-quadratic game on a network: the equilibrium efforts of
players whose efforts are complements along the links.

Executes :class:`~unde.spec.ComplementsGameRule` specs on a
:class:`~unde.substrates.static.StaticGraph`, directed or not, with
non-negative link weights.  It shares the engine code E3 with the linear
operator engine; :func:`unde.engines.engine_for` picks the implementation from
the kind of rule.

The model.  Player i chooses an effort x_i >= 0 and gets

    u_i = alpha x_i - (beta + gamma) x_i^2 / 2 - gamma x_i sum_{j != i} x_j
          + lambda x_i sum_j g_ij x_j,

G = [g_ij] being the adjacency matrix (g_ij the weight of the link from i to
j).  With a = lambda / beta, M = (I - a G)^-1 = sum_k a^k G^k and b = M 1, the
game has exactly one equilibrium when beta > lambda mu_1(G), mu_1 being the
largest eigenvalue of G:  x = alpha b / (beta + gamma sum(b)).  b_i counts the
walks that leave i, a walk of k links weighted a^k.  The *inter-centrality*
c_i = b_i (sum_j m_ji) / m_ii (b_i^2 / m_ii on an undirected network) is the
fall of sum(b) when player i is taken out; the player with the largest c_i is
the one whose removal lowers total effort most.

What a run does.  The model is an equilibrium and has no time.  A run builds
the sum over walk lengths one term per step, b <- 1 + a G b from b = 1, so
that step k holds the walks of at most k links, and ends (*absorbed*) when the
term added is below 1e-13 of the sum.  Independently of how far the sum was
taken, the scalars and node values are computed once, when the model is
compiled, from a sparse direct solution of (I - a G) b = 1.

The existence condition is checked on that solution: for a non-negative G,
the solution of (I - a G) b = 1 has all entries >= 1 exactly when
a mu_1(G) < 1 (if b >= 1 then a G b = b - 1 < b with b positive, which bounds
the largest eigenvalue of a G below 1; conversely the series converges to a
vector >= 1).  mu_1 itself is estimated by power iteration for the messages.

The diagonal of M, needed for the inter-centrality, is taken from the dense
inverse; above ``INVERSE_LIMIT`` nodes it is not computed and the
inter-centralities are reported as NaN.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ComplementsGameRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

#: the sum over walk lengths ends when one term is below TOL x the sum
TOL = 1e-13
#: largest network for which the dense inverse (inter-centralities) is computed
INVERSE_LIMIT = 3000


def largest_eigenvalue(matrix: sp.csr_array, iterations: int = 3000, tol: float = 1e-12) -> float:
    """The largest eigenvalue (spectral radius) of a non-negative matrix, by
    power iteration on G + I started from the vector of ones.

    For a positive vector x the ratios (G x)_i / x_i bracket the spectral
    radius (Collatz-Wielandt); the iteration stops when the bracket is
    narrower than ``tol`` relative to its upper end, and the result is the
    Rayleigh-type ratio sum(G x) / sum(x) inside it.  Adding I removes the
    oscillation of bipartite networks and keeps x positive.
    """
    n = matrix.shape[0]
    if n == 0 or matrix.nnz == 0:
        return 0.0
    x = np.ones(n)
    estimate = 0.0
    steady = 0
    for _ in range(iterations):
        y = matrix @ x
        ratio = y / x
        last, estimate = estimate, float(y.sum() / x.sum())
        if ratio.max() - ratio.min() <= tol * max(ratio.max(), 1e-300):
            break
        # a network in several parts never closes the bracket; stop when the estimate stands still
        steady = steady + 1 if abs(estimate - last) <= tol * estimate else 0
        if steady >= 50:
            break
        x = y + x
        x /= x.max()
        # entries of nodes that cannot reach the dominant part decay to 0; keep them positive
        np.maximum(x, 1e-300, out=x)
    return estimate


class ComplementsGameEngine(SteppedEngine):
    """Engine E3 for the linear-quadratic network game (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    time_label = "Walk length"
    substrate_kinds = ("static",)
    allow_directed = True
    init_modes = ()

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ComplementsGameRule)
        if not float(params[rule.benefit]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.benefit} must be positive")
        if not float(params[rule.concavity]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.concavity} must be positive")
        if float(params[rule.substitution]) < 0.0 or float(params[rule.complementarity]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.substitution} and {rule.complementarity} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ComplementsGameRule)
        n = int(graph.n_nodes)
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        g = sp.csr_array(graph.to_scipy(), dtype=np.float64)
        if g.nnz and g.data.min() < 0.0:
            raise ValueError(f"{spec.id}: link weights must not be negative (a link is a complementarity)")
        alpha, beta = float(params[rule.benefit]), float(params[rule.concavity])
        gamma, lam = float(params[rule.substitution]), float(params[rule.complementarity])
        a = lam / beta
        ones = np.ones(n)
        system = sp.csc_array(sp.eye_array(n, format="csr") - a * g)
        mu = largest_eigenvalue(g)
        refuse = (f"{spec.id}: the equilibrium needs concavity > complementarity x largest eigenvalue of "
                  f"the network (here about {mu:.6g}): with concavity {beta:g} the complementarity must "
                  f"stay below {beta / mu if mu > 0 else float('inf'):.6g}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # a singular system is reported below, as an error
                b = np.asarray(spla.spsolve(system, ones), np.float64).reshape(n)
        except RuntimeError as err:  # an exactly singular system
            raise ValueError(refuse) from err
        if not np.all(np.isfinite(b)) or b.min() < 1.0 - 1e-9:
            raise ValueError(refuse)
        total = float(b.sum())
        effort = alpha * b / (beta + gamma * total)
        inter = np.full(n, np.nan)
        if n <= INVERSE_LIMIT:
            m = np.linalg.inv(system.toarray())
            inter = b * m.sum(axis=0) / np.diag(m)
        return {"g": g, "a": a, "alpha": alpha, "beta": beta, "gamma": gamma, "lam": lam, "mu": mu,
                "b": b, "effort": effort, "inter": inter, "total": total}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("total effort", "largest effort", "total centrality")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        state.data.update(partial=np.ones(n), term=np.ones(n), settled=False)

    def _efforts(self, state: SteppedState) -> NDArray[np.float64]:
        c, b = state.compiled.data, state.data["partial"]
        out: NDArray[np.float64] = c["alpha"] * b / (c["beta"] + c["gamma"] * float(b.sum()))
        return out

    def _row(self, state: SteppedState) -> list[float]:
        x = self._efforts(state)
        return [float(x.sum()), float(x.max()), float(state.data["partial"].sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["settled"]:
            return "absorbed"
        # the walks one link longer: a^k G^k 1 = a G (a^(k-1) G^(k-1) 1)
        d["term"] = c["a"] * (c["g"] @ d["term"])
        d["partial"] = d["partial"] + d["term"]
        state.time = float(state.step + 1)
        if float(d["term"].sum()) <= TOL * float(d["partial"].sum()):
            d["settled"] = True
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        b, inter, total = c["b"], c["inter"], c["total"]
        known = bool(np.all(np.isfinite(inter)))
        key = int(np.argmax(inter)) if known else -1
        without = float("nan")
        if known:
            rest = total - float(inter[key])
            without = c["alpha"] * rest / (c["beta"] + c["gamma"] * rest)
        return {
            "n_nodes": n, "walk_lengths_summed": int(state.step),
            "total_effort": float(c["effort"].sum()), "largest_effort": float(c["effort"].max()),
            "smallest_effort": float(c["effort"].min()), "total_centrality": total,
            "most_active_node": int(np.argmax(b)), "key_player": key,
            "total_effort_without_key_player": without,
            "largest_eigenvalue": float(c["mu"]),
            "decay": float(c["a"]), "decay_times_largest_eigenvalue": float(c["a"] * c["mu"]),
            "series_gap": abs(float(d["partial"].sum()) - total) / total,
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c = state.compiled.data
        return {"effort": c["effort"].copy(), "centrality": c["b"].copy(),
                "intercentrality": c["inter"].copy(), "centrality_summed": state.data["partial"].copy()}
