"""Engine E3, hubs and authorities (J. M. Kleinberg, 'Authoritative sources in
a hyperlinked environment', J. ACM 46 (1999)).

Executes :class:`~unde.spec.HubsAuthoritiesRule`: the Iterate procedure of
Sec. 3 on the given network (links directed from the page that cites to the
page cited; an undirected link counts both ways).  It stops when neither
vector moves by more than 1e-12 in one step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import HubsAuthoritiesRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

TOL = 1e-12


class HubsAuthoritiesEngine(SteppedEngine):
    """Engine E3 for hubs and authorities (see the module docstring)."""

    code = "E3"
    default_max_steps = 10_000
    time_label = "Iteration"
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, HubsAuthoritiesRule)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, HubsAuthoritiesRule)
        a = sp.csr_array(graph.to_scipy(), dtype=np.float64)
        a.data[:] = 1.0  # links count once, whatever their weight
        if a.nnz == 0:
            raise ValueError(f"{spec.id}: the network has no links")
        return {"a": a, "at": sp.csr_array(a.T), "n": int(graph.n_nodes)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("change of the authority weights", "change of the hub weights", "largest authority weight",
                "largest hub weight")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        state.data.update(x=np.ones(n), y=np.ones(n), dx=float("nan"), dy=float("nan"))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["dx"], d["dy"], float(d["x"].max()), float(d["y"].max())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        x = np.asarray(c["at"] @ d["y"], np.float64)  # I operation, with the old hub weights
        y = np.asarray(c["a"] @ x, np.float64)  # O operation, with the new authority weights
        nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
        x = x / nx if nx > 0 else x
        y = y / ny if ny > 0 else y
        d["dx"] = float(np.abs(x - d["x"]).max())
        d["dy"] = float(np.abs(y - d["y"]).max())
        d["x"], d["y"] = x, y
        state.time = float(state.step + 1)
        return "absorbed" if state.step > 0 and max(d["dx"], d["dy"]) <= TOL else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        x, y = d["x"], d["y"]
        return {"top_authority": int(np.argmax(x)), "top_hub": int(np.argmax(y)),
                "iterations": int(state.time), "converged": bool(max(d["dx"], d["dy"]) <= TOL)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"authority": state.data["x"].copy(), "hub": state.data["y"].copy()}
