"""Engine E3, quantum stochastic walk (J. D. Whitfield, C. A.
Rodriguez-Rosario and A. Aspuru-Guzik, Phys. Rev. A 81 (2010)).

Executes :class:`~unde.spec.QuantumStochasticWalkRule`.  The density matrix
starts as |s><s| for the start node s (the given node, else node 0) and is
advanced by fourth-order Runge-Kutta in substeps small against the fastest
rate.  The node values are the populations (the diagonal of rho).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_qsw import qsw_evolve, qsw_generator
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, QuantumStochasticWalkRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

MAX_N = 200


class QuantumStochasticWalkEngine(SteppedEngine):
    """Engine E3 for the quantum stochastic walk (see the module docstring)."""

    code = "E3"
    default_max_steps = 100
    time_label = "Time"

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, QuantumStochasticWalkRule)
        if float(params[rule.rate_param]) <= 0 or float(params[rule.dt_param]) <= 0:
            raise ValueError(f"{spec.id}: {rule.rate_param} and {rule.dt_param} must be positive")
        if not 0.0 <= float(params[rule.mix_param]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.mix_param} must be in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, QuantumStochasticWalkRule)
        n = int(graph.n_nodes)
        if graph.directed:
            raise ValueError(f"{spec.id}: the walk needs an undirected network (H must be Hermitian)")
        if not 1 <= n <= MAX_N:
            raise ValueError(f"{spec.id}: the network needs 1 to {MAX_N} nodes")
        adj = np.asarray(graph.to_scipy().toarray() != 0, np.float64)
        np.fill_diagonal(adj, 0.0)
        gamma = float(params[rule.rate_param])
        m = qsw_generator(adj, gamma)
        fastest = float(np.abs(m).max()) * (1.0 + float(np.abs(m).max()))
        return {"n": n, "M": m, "omega": float(params[rule.mix_param]), "dt": float(params[rule.dt_param]),
                "h": 0.05 / max(fastest, 1e-12), "jumps": rule.jumps}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("spread (standard deviation of the node index)", "purity tr(rho^2)",
                "probability at the start node")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        s = init.nodes[0] if init.mode == "nodes" and init.nodes else 0
        rho = np.zeros((n, n), np.complex128)
        rho[s, s] = 1.0
        state.data.update(rho=rho, start=int(s))

    def _pop(self, state: SteppedState) -> NDArray[np.float64]:
        out: NDArray[np.float64] = np.clip(np.real(np.diag(state.data["rho"])), 0.0, None)
        return out

    def _row(self, state: SteppedState) -> list[float]:
        p = self._pop(state)
        idx = np.arange(len(p), dtype=np.float64)
        mean = float(p @ idx)
        sd = float(np.sqrt(max(float(p @ (idx - mean) ** 2), 0.0)))
        rho = state.data["rho"]
        return [sd, float(np.real(np.trace(rho @ rho))), float(p[state.data["start"]])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["rho"] = qsw_evolve(d["rho"], c["M"], c["omega"], c["jumps"], c["dt"], c["h"])
        state.time = (state.step + 1) * c["dt"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        rho = state.data["rho"]
        return {"trace": float(np.real(np.trace(rho))), "purity": float(np.real(np.trace(rho @ rho))),
                "smallest_eigenvalue": float(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T)).min()),
                "time": float(state.time)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"population": self._pop(state)}
