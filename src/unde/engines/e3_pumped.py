"""Engine E3, diffusion with a constant inflow at one node and a loss at
every node.

Executes :class:`~unde.spec.PumpedDiffusionRule` on an undirected static
graph:

    df/dt = -(L + g I) f + b,        f(0) = 0,

with L = D - A the Laplacian matrix (D the diagonal of degrees, or of summed
link weights), g > 0 the leak and b = 1 at the source, 0 elsewhere.  The
steady state is f* = (L + g I)^-1 b.  The distance from it, d = f* - f, obeys
dd/dt = -(L + g I) d, so d(t) = exp(-(L + g I) t) f*: the amounts are exact
up to rounding at every time shown; nothing is discretised in time.

Networks of up to DENSE_LIMIT nodes are handled with the eigenvectors of the
(dense) matrix.  Larger ones use sparse methods: conjugate gradients for the
steady state (the matrix is symmetric and positive definite) and the action
of the matrix exponential for each step.  The work of the latter grows with
(largest degree) / leak; a run whose estimated work exceeds WORK_LIMIT is
refused before it starts instead of running for hours.

One step covers the time 1 / (STEPS_PER_UNIT g): the slowest pattern (the
even spread) decays at rate g.  A run ends ("absorbed") when no amount is
further than TOL x the largest steady amount from its steady value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PumpedDiffusionRule
from ..substrates import metrics
from .base import Compiled, check_nodes
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]

#: steps per time 1 / leak
STEPS_PER_UNIT = 4
#: a run ends when (largest distance from the steady state) <= TOL x (largest steady amount)
TOL = 1e-12
#: networks up to this size are handled with dense eigenvectors
DENSE_LIMIT = 1000
#: largest estimated work of a run on a larger network: (matrix-vector products) x (matrix entries)
WORK_LIMIT = 1e10
#: matrix-vector products per unit of |matrix| x time in the action of the exponential (measured: about 4)
_PRODUCTS_PER_UNIT = 4.0


def leaky_laplacian(graph: Any, leak: float) -> sp.csc_array:
    """The matrix L + g I of an undirected graph."""
    n = int(graph.n_nodes)
    return sp.csc_array(metrics.laplacian(graph) + float(leak) * sp.eye_array(n, format="csr"))


def steady_state(matrix: sp.csc_array, source: int) -> Floats:
    """(L + g I)^-1 b for a unit inflow at ``source``: a dense solve for small
    networks, conjugate gradients (preconditioned with the diagonal) for
    large ones.  Raises ``ValueError`` if the iteration does not reach a
    residual of 1e-12."""
    n = matrix.shape[0]
    b = np.zeros(n)
    b[int(source)] = 1.0
    if n <= DENSE_LIMIT:
        dense: Floats = np.linalg.solve(matrix.toarray(), b)
        return dense
    x, _ = spla.cg(matrix, b, rtol=1e-14, atol=0.0, M=sp.diags_array(1.0 / matrix.diagonal()),
                   maxiter=20 * n)
    out: Floats = np.asarray(x, np.float64)
    if float(np.abs(matrix @ out - b).max()) > 1e-12:
        raise ValueError("the steady state could not be computed to rounding: the leak is too small "
                         "for a network of this size")
    return out


class PumpedDiffusionEngine(SteppedEngine):
    """Engine E3 for :class:`~unde.spec.PumpedDiffusionRule` (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")
    single_start = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PumpedDiffusionRule)
        if not float(params[rule.leak]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.leak} must be above 0: without a leak the amounts "
                             "grow without limit")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PumpedDiffusionRule)
        if int(graph.n_nodes) < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None and float(graph.weights.min()) < 0.0:
            raise ValueError(f"{spec.id}: link weights must not be negative")
        leak = float(params[rule.leak])
        n = int(graph.n_nodes)
        matrix = leaky_laplacian(graph, leak)
        data: dict[str, Any] = {"n": n, "leak": leak, "matrix": matrix, "dt": 1.0 / (STEPS_PER_UNIT * leak)}
        if n <= DENSE_LIMIT:
            data["rates"], data["modes"] = np.linalg.eigh(matrix.toarray())
            return data
        # the run lasts ln(1 / TOL) / leak; the largest eigenvalue is at most leak + 2 x (largest degree)
        size = float(matrix.diagonal().max()) * 2.0 - leak
        work = _PRODUCTS_PER_UNIT * size * (-np.log(TOL) / leak) * matrix.nnz
        if work > WORK_LIMIT:
            raise ValueError(
                f"{spec.id}: with this leak the run would need about {work:.1g} operations on this "
                f"network (the limit is {WORK_LIMIT:.0g}): raise {rule.leak}, or use a network of at "
                f"most {DENSE_LIMIT} nodes")
        data["generator"] = sp.csr_array(matrix * (-data["dt"]))
        return data

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("total amount", "amount at the source", "largest distance from the steady state")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        if init.mode == "nodes":
            nodes = check_nodes(init.nodes, c["n"])
        elif init.mode == "random":
            nodes = generator(state.seed).choice(c["n"], size=init.count, replace=False)
        else:
            raise ValueError(f"init mode {init.mode!r} is not available for this model")
        if nodes.size != 1:
            raise ValueError("the inflow enters at exactly one node")
        source = int(nodes[0])
        steady = steady_state(c["matrix"], source)
        state.data.update(source=source, steady=steady, gap=steady.copy(),
                          scale=max(float(np.abs(steady).max()), 1e-300))
        if "modes" in c:
            state.data["weights"] = c["modes"].T @ steady

    @staticmethod
    def _amounts(state: SteppedState) -> Floats:
        out: Floats = state.data["steady"] - state.data["gap"]
        return out

    def _settled(self, state: SteppedState) -> bool:
        return bool(float(np.abs(state.data["gap"]).max()) <= TOL * float(state.data["scale"]))

    def _row(self, state: SteppedState) -> list[float]:
        f = self._amounts(state)
        return [float(f.sum()), float(f[state.data["source"]]), float(np.abs(state.data["gap"]).max())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if self._settled(state):
            return "absorbed"
        state.time = (state.step + 1) * c["dt"]
        if "modes" in c:
            d["gap"] = c["modes"] @ (np.exp(-c["rates"] * state.time) * d["weights"])
        else:
            d["gap"] = np.asarray(spla.expm_multiply(c["generator"], d["gap"]), np.float64)
        return "absorbed" if self._settled(state) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        f = self._amounts(state)
        return {"n_nodes": int(c["n"]), "source": int(d["source"]), "time": float(state.time),
                "total": float(f.sum()), "steady_total": float(d["steady"].sum()),
                "at_source": float(f[d["source"]]), "steady_at_source": float(d["steady"][d["source"]]),
                "largest_gap": float(np.abs(d["gap"]).max()), "settled": int(self._settled(state))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        # steady_state: the influence of the source on every node, in the source paper's words
        return {"amount": self._amounts(state), "steady_state": state.data["steady"].copy()}


__all__ = ["DENSE_LIMIT", "STEPS_PER_UNIT", "TOL", "WORK_LIMIT", "PumpedDiffusionEngine",
           "leaky_laplacian", "steady_state"]
