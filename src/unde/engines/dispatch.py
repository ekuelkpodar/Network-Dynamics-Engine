"""One engine code, several implementations.

The registry assigns every model an engine code, and ``ENGINES`` holds one
object per code.  When the rules filed under a code need different machinery
(E4: a single equation integrated adaptively, and equations on a network that
is redrawn every step), :class:`RuleDispatch` stands in ``ENGINES`` and hands
every call to the engine registered for the kind of rule concerned.  The
members must agree on what callers read without a rule in hand (step limit,
time label, whether an end time is needed), which the constructor checks.
"""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec
from .base import BatchOutput, Compiled
from .stepped import SteppedEngine, SteppedState


class RuleDispatch(SteppedEngine):
    """Routes each call to the member engine for the rule's ``kind``."""

    def __init__(self, members: dict[str, SteppedEngine]) -> None:
        if not members:
            raise ValueError("a dispatcher needs at least one engine")
        first = next(iter(members.values()))
        for e in members.values():
            same = (e.code == first.code and e.default_max_steps == first.default_max_steps
                    and e.time_label == first.time_label and e.needs_max_time == first.needs_max_time
                    and e.init_modes == first.init_modes)
            if not same:
                raise ValueError("engines behind one code must share code, step limit, time label, "
                                 "initial-condition modes and whether they need an end time")
        self.members = dict(members)
        self.code = first.code
        self.default_max_steps = first.default_max_steps
        self.time_label = first.time_label
        self.needs_max_time = first.needs_max_time
        self.init_modes = first.init_modes
        self.substrate_kinds = tuple(dict.fromkeys(k for e in members.values() for k in e.substrate_kinds))

    def member(self, rule: Any) -> SteppedEngine:
        kind = getattr(rule, "kind", None)
        if kind not in self.members:
            raise ValueError(f"engine {self.code} has no implementation for {kind!r} rules")
        return self.members[kind]

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        self.member(rule).check_params(spec, params, rule)

    def requires_max_time(self, rule: Any) -> bool:
        return self.member(rule).requires_max_time(rule)

    def init_modes_for(self, rule: Any) -> tuple[str, ...]:
        return self.member(rule).init_modes_for(rule)

    def allows_directed(self, rule: Any) -> bool:
        return self.member(rule).allows_directed(rule)

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return self.member(rule).state_names(rule)

    def states(self, compiled: Compiled) -> tuple[str, ...]:
        return self.member(compiled.rule).states(compiled)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.member(compiled.rule).series_names(compiled)

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        return self.member(state.compiled.rule).scalars(state)

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return self.member(state.compiled.rule).node(state)

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return self.member(state.compiled.rule).events(state)

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return self.member(state.compiled.rule).live_chunk(state, n_frames)

    def compile(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
                variant: str | None = None) -> Compiled:
        return self.member(spec.rule_for(variant)).compile(spec, graph, params, variant)

    def initialise(self, compiled: Compiled, init: InitSpec, seed: int) -> SteppedState:
        return self.member(compiled.rule).initialise(compiled, init, seed)

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        return self.member(state.compiled.rule).advance(state, stop)

    def finished(self, state: SteppedState) -> bool:
        return self.member(state.compiled.rule).finished(state)

    def observe(self, state: SteppedState) -> dict[str, Any]:
        return self.member(state.compiled.rule).observe(state)

    def summarise(self, state: SteppedState) -> Any:
        return self.member(state.compiled.rule).summarise(state)

    def run_batch(self, compiled: Compiled, init: InitSpec, seeds: Any, stop: StopSpec, *,
                  n_grid: int = 0, keep_series: bool = False,
                  keep_node_times: bool = False) -> BatchOutput:
        return self.member(compiled.rule).run_batch(compiled, init, seeds, stop, n_grid=n_grid,
                                                    keep_series=keep_series,
                                                    keep_node_times=keep_node_times)
