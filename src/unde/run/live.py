"""Stepped execution for live display.

:class:`LiveRun` advances one realisation in slices and reports what changed
in each slice; :class:`LiveEnsemble` runs an ensemble in batches of
realisations.  Both use the same engines, seeds and stopping rules as
:func:`~unde.run.runner.simulate` and :func:`~unde.run.runner.ensemble`, and
end in the same state (tested), so anything seen live can be reproduced from
its stored configuration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..engines import STOP_REASONS
from ..engines.rng import derive_seeds
from ..engines.stepped import SteppedEngine
from ..spec import ActivationRule, CompartmentalRule, LinearRule, ModelSpec
from .config import RunConfig, StopSpec
from .results import EnsembleResult, RunResult
from .runner import _prepare, _provenance


@dataclass
class Frame:
    """What happened in one slice of a live run.

    ``kind`` says how to read it:

    * ``states``: ``nodes`` changed to state codes ``codes`` (indices into
      ``LiveRun.states``); ``counts`` is the number of nodes in each state.
    * ``values``: ``values`` is the full node vector (linear models).
    * ``walker``: ``nodes`` is the walker's positions during the slice;
      ``counts`` is ``[unvisited, visited]``.
    """

    kind: str
    index: int
    t: float
    counts: NDArray[np.int64] | None = None
    nodes: NDArray[np.int32] | None = None
    codes: NDArray[np.int8] | None = None
    values: NDArray[np.float32] | None = None
    stats: dict[str, float] = field(default_factory=dict)


class LiveRun:
    """One realisation, advanced slice by slice.

    ``n_frames`` is the target number of slices for models whose length is
    known in advance or can be estimated; cascades in rounds always use one
    round per slice.
    """

    def __init__(
        self,
        model: str | ModelSpec,
        graph: Any = None,
        params: dict[str, Any] | None = None,
        *,
        initial: Any = None,
        seed: int = 0,
        realisation: int = 0,
        max_time: float | None = None,
        max_steps: int | None = None,
        variant: str | None = None,
        n_frames: int = 120,
    ) -> None:
        self._started = time.perf_counter()
        self.spec, self.engine, self.compiled, cfg = _prepare(
            model, graph, params, initial, seed, max_time, max_steps, variant, {})
        self.config: RunConfig = cfg.model_copy(update={"realisation": realisation})
        self.graph = self.compiled.graph
        graph = self.graph
        run_seed = int(derive_seeds(seed, realisation + 1)[realisation])
        self._state = self.engine.initialise(self.compiled, self.config.init, run_seed)
        self._stop = self.config.stop
        self.rule = self.compiled.rule
        self.n_frames = max(2, n_frames)
        self.index = 0
        self.stop_reason: str | None = None
        self._cursor = 0  # E1: events already reported
        n = graph.n_nodes
        self.states: tuple[str, ...]
        self.time_label = "Time"
        self._stepped = isinstance(self.engine, SteppedEngine)
        if isinstance(self.engine, SteppedEngine):
            self.states = self.engine.states(self.compiled)
            self.kind = "states" if self.states else "series"
            self.series_labels: tuple[str, ...] = self.engine.series_names(self.compiled)
            self.time_label = self.engine.time_label
            self._chunk = self.engine.live_chunk(self._state, self.n_frames)
            self._shown = None if self._state.codes is None else np.zeros(n, np.int8)
            if self.engine.requires_max_time(self.rule) and self._stop.max_time is None:
                raise ValueError("this model has no natural end: give a max_time")
        elif isinstance(self.rule, CompartmentalRule):
            self.kind = "states"
            self.states = self.rule.states
            self._chunk = max(1, n // 50)
        elif isinstance(self.rule, ActivationRule):
            self.kind = "states"
            self.states = ("inactive", "active")
        else:
            assert isinstance(self.rule, LinearRule)
            if self.rule.mode == "walker":
                self.kind = "walker"
                self.states = ("unvisited", "visited")
                self._chunk = max(1, int(self._stop.max_steps or 0) // self.n_frames)
            else:
                self.kind = "values"
                self.states = ()
                if self.rule.mode == "flow" and self._stop.max_time is None:
                    if self.rule.horizon is None:
                        raise ValueError("continuous-time linear flow has no end state: give a max_time")
                    self._stop = self._stop.model_copy(update={"max_time": self.rule.horizon})
        if not self._stepped:
            self.series_labels = self.states or self.SERIES_OF_VALUES
            if isinstance(self.rule, ActivationRule):
                self.time_label = "Round"
            elif isinstance(self.rule, LinearRule):
                self.time_label = {"walker": "Step", "flow": "Time", "iterate": "Iteration"}[self.rule.mode]

    def _stepped_frame(self) -> Frame:
        """A frame for a stepped engine: the nodes whose state changed since the
        last frame and the engine's series row."""
        st = self._state
        assert isinstance(self.engine, SteppedEngine)
        stats = dict(zip(self.series_labels, (float(v) for v in st.rows[-1]), strict=True))
        if st.codes is None:
            return Frame("series", self.index, float(st.time), stats=stats)
        assert self._shown is not None
        nodes = np.flatnonzero(st.codes != self._shown).astype(np.int32)
        codes = st.codes[nodes].copy()
        self._shown[nodes] = codes
        counts = np.bincount(st.codes, minlength=len(self.states)).astype(np.int64)
        return Frame("states", self.index, float(st.time), counts, nodes, codes, stats=stats)

    # ------------------------------------------------------------ frames
    def first(self) -> Frame:
        """The initial condition, as a full frame."""
        st = self._state
        n = self.graph.n_nodes
        if self._stepped:
            return self._stepped_frame()
        if isinstance(self.rule, CompartmentalRule):
            state = st.arrays["state"]
            nodes = np.flatnonzero(state != 0).astype(np.int32)
            return Frame("states", 0, 0.0, st.arrays["counts"].copy(), nodes, state[nodes].copy())
        if isinstance(self.rule, ActivationRule):
            nodes = np.flatnonzero(st.active_step == 0).astype(np.int32)
            counts = np.array([n - nodes.size, nodes.size], np.int64)
            return Frame("states", 0, 0.0, counts, nodes, np.ones(nodes.size, np.int8))
        if self.kind == "walker":
            start = np.array([st.walker["start"]], np.int32)
            return Frame("walker", 0, 0.0, np.array([n - 1, 1], np.int64), start)
        return self._values_frame(0.0)

    def _values_frame(self, t: float) -> Frame:
        x = self._state.x
        stats = {"sum": float(x.sum()), "min": float(x.min()), "max": float(x.max()),
                 "std": float(x.std())}
        return Frame("values", self.index, t, values=x.astype(np.float32), stats=stats)

    @property
    def finished(self) -> bool:
        return self.stop_reason is not None

    def step(self) -> Frame | None:
        """Advance one slice.  Returns ``None`` once the run has ended."""
        if self.finished:
            return None
        st, stop = self._state, self._stop
        self.index += 1
        limit = int(stop.max_steps) if stop.max_steps is not None else self.engine.default_max_steps
        if self._stepped:
            target = min(limit, st.step + self._chunk)
            why = self.engine.advance(st, StopSpec(max_time=stop.max_time, max_steps=target))
            if why != "step-limit" or target >= limit:
                self.stop_reason = why
            return self._stepped_frame()
        if isinstance(self.rule, CompartmentalRule):
            done = int(st.ic[1])
            target = min(limit, done + self._chunk)
            why = self.engine.advance(st, StopSpec(max_time=stop.max_time, max_steps=target))
            if why != "step-limit" or target >= limit:
                self.stop_reason = why
            a = st.arrays
            k = int(st.ic[3])
            nodes, codes = a["log_node"][self._cursor:k], a["log_to"][self._cursor:k]
            t = float(a["log_t"][k - 1]) if k > self._cursor else float(st.fc[0])
            if why == "time-limit" and stop.max_time is not None:
                t = float(stop.max_time)
            self._cursor = k
            return Frame("states", self.index, t, a["counts"].copy(), nodes.copy(), codes.copy())
        if isinstance(self.rule, ActivationRule):
            target = min(limit, st.step + 1)
            if stop.max_time is not None:
                target = min(target, int(stop.max_time))
            if target <= st.step:
                self.stop_reason = "time-limit" if stop.max_time is not None and int(stop.max_time) <= st.step else "step-limit"
                return None
            why = self.engine.advance(st, StopSpec(max_steps=target))
            nodes = np.flatnonzero(st.active_step == st.step).astype(np.int32)
            if why == "absorbed":
                self.stop_reason = why
            n_active = int(np.count_nonzero(st.active_step >= 0))
            counts = np.array([self.graph.n_nodes - n_active, n_active], np.int64)
            return Frame("states", self.index, float(st.step), counts, nodes,
                         np.ones(nodes.size, np.int8))
        assert isinstance(self.rule, LinearRule)
        if self.rule.mode == "flow":
            assert stop.max_time is not None
            t = float(stop.max_time) * min(1.0, self.index / self.n_frames)
            self.engine.advance(st, StopSpec(max_time=t))
            if self.index >= self.n_frames:
                self.stop_reason = "time-limit"
            return self._values_frame(t)
        if stop.max_time is not None:
            limit = min(limit, int(stop.max_time))
        if self.kind == "walker":
            target = min(limit, st.step + self._chunk)
            before = len(st.walker["path"])
            self.engine.advance(st, StopSpec(max_steps=target))
            if target >= limit:
                self.stop_reason = "time-limit" if stop.max_time is not None and limit == int(stop.max_time) else "step-limit"
            nodes = np.asarray(st.walker["path"][before:], np.int32)
            visited = int(np.count_nonzero(st.walker["first"] >= 0))
            return Frame("walker", self.index, float(st.step),
                         np.array([self.graph.n_nodes - visited, visited], np.int64), nodes)
        target = min(limit, st.step + 1)
        if target <= st.step:
            self.stop_reason = "step-limit"
            return None
        why = self.engine.advance(st, StopSpec(max_steps=target))
        if why == "absorbed":
            self.stop_reason = why
        elif target >= limit:
            self.stop_reason = "time-limit" if stop.max_time is not None and limit == int(stop.max_time) else "step-limit"
        frame = self._values_frame(float(st.step))
        frame.stats["residual"] = float(st.residual)
        return frame

    # ------------------------------------------------------------ summary
    def scalars(self) -> dict[str, Any]:
        """Summary numbers for the run so far, named as in ``simulate``."""
        st = self._state
        if isinstance(self.engine, SteppedEngine):
            return dict(self.engine.scalars(st))
        out: dict[str, Any] = {"n_nodes": self.graph.n_nodes}
        if isinstance(self.rule, CompartmentalRule):
            a = st.arrays
            k = int(st.ic[3])
            for i, s in enumerate(self.rule.states):
                out[f"final_{s}"] = int(a["counts"][i])
            out.update(
                cascade_size=int(np.count_nonzero(~np.isnan(a["first_time"]))),
                duration=float(a["log_t"][k - 1]) if k else 0.0, n_events=int(st.ic[1]),
            )
            out[f"peak_{self.rule.activation_state}"] = int(st.peak[0])
            out[f"peak_time_{self.rule.activation_state}"] = float(st.peak[1])
        elif isinstance(self.rule, ActivationRule):
            out.update(cascade_size=int(np.count_nonzero(st.active_step >= 0)),
                       duration=int(st.last_change))
        elif self.kind == "walker":
            out.update(cascade_size=int(np.count_nonzero(st.walker["first"] >= 0)),
                       duration=float(st.step), final_node=int(st.walker["pos"]))
        else:
            out["duration"] = float(st.time)
            if self.rule.mode == "iterate":
                out.update(n_steps=int(st.step), residual=float(st.residual))
        return out

    SERIES_OF_VALUES = ("min", "max", "std", "sum")

    def series_row(self, frame: Frame) -> list[float]:
        """The numbers a frame adds to the run's time series: the count of
        nodes in each state, or (linear models) min, max, std and sum."""
        if self._stepped:
            return [frame.stats[k] for k in self.series_labels]
        if frame.counts is not None:
            return [float(c) for c in frame.counts]
        return [frame.stats.get(k, float("nan")) for k in self.SERIES_OF_VALUES]

    def result(self, t: Any, rows: Any) -> RunResult:
        """The run so far as a :class:`RunResult`, given the frame times and
        the :meth:`series_row` of every frame.  The series has one point per
        frame; ``simulate`` with the same configuration gives the same final
        state on an even time grid, with the full event record."""
        times = np.asarray(t, np.float64)
        arr = np.asarray(rows, np.float64).reshape(times.size, -1)
        labels = self.series_labels
        series = {name: arr[:, i] for i, name in enumerate(labels)}
        if isinstance(self.engine, SteppedEngine):
            node = self.engine.node(self._state)
        else:
            node = {"final_value" if self.kind == "values" else "final_state": self.node_values()}
        scalars = self.scalars()
        if self.states:
            scalars["states"] = list(self.states)
        return RunResult(self.config, _provenance(self._started), self.stop_reason or "interrupted",
                         times, series, node, {}, scalars)

    def node_values(self) -> NDArray[Any]:
        """Current per-node state codes (``states``/``walker`` kinds) or values."""
        st = self._state
        if self._stepped:
            return np.zeros(0, np.int8) if st.codes is None else np.asarray(st.codes).copy()
        if isinstance(self.rule, CompartmentalRule):
            return np.asarray(st.arrays["state"]).copy()
        if isinstance(self.rule, ActivationRule):
            return np.asarray(st.active_step >= 0, np.int8)
        if self.kind == "walker":
            return np.asarray(st.walker["first"] >= 0, np.int8)
        return np.asarray(st.x).copy()


class LiveEnsemble:
    """An ensemble run in batches, so progress and partial distributions can be shown.

    The realisations are those of ``ensemble(..., seed=seed, n=n)``; the
    final :meth:`result` holds the same scalars.
    """

    def __init__(
        self,
        model: str | ModelSpec,
        graph: Any = None,
        params: dict[str, Any] | None = None,
        *,
        n: int = 100,
        initial: Any = None,
        seed: int = 0,
        max_time: float | None = None,
        max_steps: int | None = None,
        variant: str | None = None,
        batch: int | None = None,
    ) -> None:
        self._started = time.perf_counter()
        self.spec, self.engine, self.compiled, cfg = _prepare(
            model, graph, params, initial, seed, max_time, max_steps, variant, {})
        self.config: RunConfig = cfg.model_copy(update={"n_realisations": n})
        self.n = n
        self.seeds = derive_seeds(seed, n)
        self._adaptive = batch is None
        self.batch = batch or 4
        self.done = 0
        self._scalars: dict[str, list[NDArray[Any]]] = {}
        self._reasons: list[NDArray[np.int64]] = []
        self._aggregate: dict[str, NDArray[Any]] = {}

    @property
    def finished(self) -> bool:
        return self.done >= self.n

    def step(self) -> dict[str, NDArray[Any]] | None:
        """Run the next batch; returns its scalars (one value per realisation)."""
        if self.finished:
            return None
        a, b = self.done, min(self.n, self.done + self.batch)
        began = time.perf_counter()
        out = self.engine.run_batch(self.compiled, self.config.init, self.seeds[a:b],
                                    self.config.stop)
        if self._adaptive:
            # aim for batches of about a quarter of a second, so progress is visible and a
            # caller is never blocked for long; batch size does not affect the results
            per_run = (time.perf_counter() - began) / (b - a)
            self.batch = int(min(4096, max(1, 0.25 / max(per_run, 1e-6))))
        for k, v in out.scalars.items():
            self._scalars.setdefault(k, []).append(np.asarray(v))
        self._reasons.append(np.asarray(out.stop_reason))
        for k, v in (out.aggregate or {}).items():
            self._aggregate[k] = self._aggregate[k] + v if k in self._aggregate else np.asarray(v)
        self.done = b
        return {k: np.asarray(v) for k, v in out.scalars.items()}

    def result(self) -> EnsembleResult:
        """The ensemble so far (complete once :attr:`finished`)."""
        scalars = {k: np.concatenate(v) for k, v in self._scalars.items()}
        reasons = (np.asarray(STOP_REASONS)[np.concatenate(self._reasons)]
                   if self._reasons else np.empty(0, np.str_))
        cfg = self.config.model_copy(update={"n_realisations": self.done})
        return EnsembleResult(cfg, _provenance(self._started), self.seeds[: self.done], reasons,
                              scalars, aggregate=dict(self._aggregate))
