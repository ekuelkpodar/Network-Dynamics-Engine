"""The engine interface shared by every computational engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec
from ..substrates.static import StaticGraph

STOP_REASONS = ("absorbed", "time-limit", "step-limit", "size-limit")


@dataclass
class Compiled:
    """A model bound to a substrate and parameter values, ready to run."""

    spec: ModelSpec
    graph: Any
    params: dict[str, Any]
    data: dict[str, Any]
    rule: Any = None


@dataclass
class BatchOutput:
    """Raw output of an ensemble: one entry per realisation."""

    scalars: dict[str, NDArray[Any]]
    stop_reason: NDArray[np.int64]
    t: NDArray[np.float64] | None = None
    series: dict[str, NDArray[Any]] | None = None
    node: dict[str, NDArray[Any]] | None = None
    aggregate: dict[str, NDArray[Any]] | None = None


class Engine(Protocol):
    """Common run interface: compile, initialise, advance, observe, finished.

    ``advance`` moves an interactive state forward until a stop condition and
    may be called repeatedly (stepping, pausing).  ``run_batch`` executes whole
    realisations in parallel using the same kernels.
    """

    code: str
    default_max_steps: int

    def compile(
        self, spec: ModelSpec, graph: StaticGraph, params: dict[str, Any], variant: str | None = None
    ) -> Compiled: ...

    def initialise(self, compiled: Compiled, init: InitSpec, seed: int) -> Any: ...

    def advance(self, state: Any, stop: StopSpec) -> str: ...

    def observe(self, state: Any) -> dict[str, Any]: ...

    def finished(self, state: Any) -> bool: ...

    def run_batch(
        self,
        compiled: Compiled,
        init: InitSpec,
        seeds: NDArray[np.uint64],
        stop: StopSpec,
        *,
        n_grid: int = 0,
        keep_series: bool = False,
        keep_node_times: bool = False,
    ) -> BatchOutput: ...


def check_nodes(nodes: list[int], n: int) -> NDArray[np.int64]:
    arr = np.asarray(nodes, dtype=np.int64)
    if arr.size == 0:
        raise ValueError("init mode 'nodes' needs at least one node")
    if arr.min() < 0 or arr.max() >= n:
        raise ValueError("initial node outside the graph")
    if np.unique(arr).size != arr.size:
        raise ValueError("initial nodes must be distinct")
    return arr
