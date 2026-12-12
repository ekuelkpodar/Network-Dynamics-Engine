"""Shared machinery for engines that advance in whole steps.

Engines E4, E5, E6, E7 and E10 all proceed in natural units (an output
interval, an event, a generation, a round of failures, a stage of pruning).
Each implements three small hooks: ``_begin`` (build the state), ``_step``
(do one unit) and the descriptive methods; this base class turns those into
the common engine interface, a recorded time series and ensembles.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec
from .base import STOP_REASONS, BatchOutput, Compiled


@dataclass
class SteppedState:
    """A run in progress."""

    compiled: Compiled
    seed: int
    step: int = 0
    time: float = 0.0
    stop_reason: str | None = None
    #: per-node state code (index into ``states``), when the model has node states
    codes: NDArray[np.int8] | None = None
    #: recorded series: one row per step, starting with the initial condition
    times: list[float] = field(default_factory=list)
    rows: list[list[float]] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)


class SteppedEngine:
    """Base class; see the module docstring."""

    code = ""
    default_max_steps = 100_000
    #: what one step is called in the interface
    time_label = "Step"
    #: run ensembles on a thread pool (kernels must release the GIL to gain from it)
    threaded = False
    #: substrate kinds this engine can run on
    substrate_kinds: tuple[str, ...] = ("static",)
    #: whether the engine's models are defined on directed graphs as well
    allow_directed = False
    #: whether the engine's models are defined on directed graphs only
    needs_directed = False
    #: whether a run starts from exactly one node (an interface then asks for one
    #: node and no count)
    single_start = False

    # ---- hooks -----------------------------------------------------------
    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        """Raise ``ValueError`` for parameter values the model does not allow.

        Cheap (no graph work), so that an interface can call it while the user types.
        """

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        """Precompute; returns ``Compiled.data``.  Runs after :meth:`check_params`."""
        return {}

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        raise NotImplementedError

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        """Do one step.  Return a stop reason if the run has ended, else ``None``."""
        raise NotImplementedError

    def state_names(self, rule: Any) -> tuple[str, ...]:
        """Names of node states (empty when the model has none)."""
        return ()

    def states(self, compiled: Compiled) -> tuple[str, ...]:
        return self.state_names(compiled.rule)

    #: initial-condition modes the engine accepts (empty: the model has no free initial condition)
    init_modes: tuple[str, ...] = ()
    needs_max_time = False

    def requires_max_time(self, rule: Any) -> bool:
        """Whether a run of this rule has no natural end and needs a time limit."""
        return self.needs_max_time

    def init_modes_for(self, rule: Any) -> tuple[str, ...]:
        """Initial-condition modes of one rule (engines whose models differ override this)."""
        return self.init_modes

    def allows_directed(self, rule: Any) -> bool:
        """Whether this rule is defined on directed graphs (engines whose models differ override this)."""
        return self.allow_directed

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        raise NotImplementedError

    def _row(self, state: SteppedState) -> list[float]:
        raise NotImplementedError

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        raise NotImplementedError

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        """Steps per frame of a live run."""
        return 1

    # ---- common interface ------------------------------------------------
    def compile(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
                variant: str | None = None) -> Compiled:
        if graph.kind not in self.substrate_kinds:
            raise ValueError(f"engine {self.code} does not run on {graph.kind} substrates")
        rule = spec.rule_for(variant)
        if graph.directed and not self.allows_directed(rule):
            raise ValueError(f"{spec.id} {spec.name} is defined for undirected graphs")
        if self.needs_directed and not graph.directed:
            raise ValueError(f"{spec.id} {spec.name} is defined for directed graphs")
        self.check_params(spec, params, rule)
        data = self._check(spec, graph, params, rule)
        return Compiled(spec, graph, params, data, rule)

    def initialise(self, compiled: Compiled, init: InitSpec, seed: int) -> SteppedState:
        state = SteppedState(compiled, int(seed))
        self._begin(state, init)
        self._record(state)
        return state

    def _record(self, state: SteppedState) -> None:
        state.times.append(state.time)
        state.rows.append(self._row(state))

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if state.stop_reason in ("step-limit", "time-limit"):
            state.stop_reason = None  # limits can be raised and the run continued
        while state.stop_reason is None:
            if state.step >= limit:
                return "step-limit"
            if stop.max_time is not None and state.time >= stop.max_time:
                return "time-limit"
            why = self._step(state, stop)
            state.step += 1
            self._record(state)
            if why is not None:
                state.stop_reason = why
        return state.stop_reason

    def finished(self, state: SteppedState) -> bool:
        return state.stop_reason is not None

    def observe(self, state: SteppedState) -> dict[str, Any]:
        return {"time": state.time, "step": state.step, "scalars": self.scalars(state),
                "node": self.node(state)}

    def summarise(self, state: SteppedState) -> tuple[NDArray[np.float64], dict[str, NDArray[Any]],
                                                    dict[str, NDArray[Any]], dict[str, NDArray[Any]],
                                                    dict[str, Any]]:
        """Time axis, series, node data, events and scalars of a run."""
        t = np.asarray(state.times, np.float64)
        arr = np.asarray(state.rows, np.float64).reshape(t.size, -1)
        series = {name: arr[:, i] for i, name in enumerate(self.series_names(state.compiled))}
        scalars = dict(self.scalars(state))
        names = self.states(state.compiled)
        if names:
            scalars["states"] = list(names)
        return t, series, self.node(state), self.events(state), scalars

    def _one(self, compiled: Compiled, init: InitSpec, seed: int, stop: StopSpec) -> tuple[dict[str, Any], int]:
        state = self.initialise(compiled, init, seed)
        why = self.advance(state, stop)
        return self.scalars(state), STOP_REASONS.index(why)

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
    ) -> BatchOutput:
        if keep_series or keep_node_times:
            raise ValueError(f"engine {self.code} ensembles return scalars only; "
                             "run single realisations for series and node data")
        if not seeds.size:
            return BatchOutput({}, np.empty(0, np.int64))
        jobs = [int(s) for s in seeds]
        if self.threaded and len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=int(numba.get_num_threads())) as pool:
                outs = list(pool.map(lambda s: self._one(compiled, init, s, stop), jobs))
        else:
            outs = [self._one(compiled, init, s, stop) for s in jobs]
        keys = [k for k, v in outs[0][0].items() if isinstance(v, int | float | np.integer | np.floating)]
        scalars = {k: np.asarray([o[0][k] for o in outs]) for k in keys}
        return BatchOutput(scalars, np.asarray([o[1] for o in outs], np.int64))


def choose_nodes(init: InitSpec, n: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """The nodes an :class:`InitSpec` selects: listed, or ``count`` at random."""
    if init.mode == "nodes":
        from .base import check_nodes

        return check_nodes(init.nodes, n)
    if init.mode != "random":
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    if init.count > n:
        raise ValueError("more initial nodes than nodes in the graph")
    return np.sort(rng.choice(n, size=init.count, replace=False)).astype(np.int64)


def generator(seed: int) -> np.random.Generator:
    """The NumPy generator of a realisation (PCG64 seeded with its 64-bit seed)."""
    return np.random.Generator(np.random.PCG64(int(seed)))
