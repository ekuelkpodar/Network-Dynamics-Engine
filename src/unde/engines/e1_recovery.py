"""Engine E1, failure and recovery: nodes fail internally at random or
externally when too few neighbours are active, and recover after fixed times.

Executes :class:`~unde.spec.FailureRecoveryRule` specs on an undirected,
unweighted :class:`~unde.substrates.static.StaticGraph`, in discrete time.

Every node carries a clock: the number of time steps since its most recent
internal failure.  A node is internally failed while its clock is below the
recovery time.  In one time step (:func:`step`), all nodes at once:

1. every node whose number of active neighbours *in the previous step* was at
   most the threshold m is externally failed during this step with the
   external failure probability; external failures last one step;
2. every node, failed or not, suffers a new internal failure with the internal
   failure probability, which sets its clock to 0; every other clock advances
   by one;
3. a node is active when it is failed neither internally nor externally.

The node states are coded 0 active, 1 internally failed (whether or not it is
also externally failed), 2 externally failed only.  A run starts with the
chosen nodes internally failed at time 0 (clock 0) and all others active; it
has no end of its own.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FailureRecoveryRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]


def step(clock: Ints, active: Bools, adjacency: Any, internal: float, external: float, threshold: int,
         recovery: int, draws: Floats) -> tuple[Ints, Bools, Bools]:
    """One time step: the new clocks, which nodes are externally failed and
    which are active.

    ``clock`` holds for every node the time steps since its last internal
    failure (``recovery`` or more: not internally failed), ``active`` which
    nodes were active in the previous step, ``adjacency`` the 0/1 adjacency
    matrix, and ``draws`` two uniform numbers per node (shape 2 x N): a node
    with at most ``threshold`` active neighbours is externally failed when its
    first number is below ``external``, and a node suffers a new internal
    failure when its second number is below ``internal``.
    """
    working = np.asarray(adjacency @ active.astype(np.float64))
    outside = (working <= threshold) & (draws[0] < external)
    new_clock = np.where(draws[1] < internal, 0, np.minimum(clock + 1, recovery)).astype(np.int64)
    return new_clock, outside, (new_clock >= recovery) & ~outside


def _whole(spec: ModelSpec, params: dict[str, Any], name: str, least: int) -> int:
    value = float(params[name])
    if value != int(value) or value < least:
        raise ValueError(f"{spec.id}: {name} must be a whole number, {least} or more")
    return int(value)


class FailureRecoveryEngine(SteppedEngine):
    """Engine E1 for failure and recovery (see the module docstring)."""

    code = "E1"
    #: the number of time steps shown in Fig. 2a of the source; a run has no end of its own
    default_max_steps = 6_000
    time_label = "Time step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FailureRecoveryRule)
        for name in (rule.internal, rule.external):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} is a probability and must lie between 0 and 1")
        _whole(spec, params, rule.threshold, 0)
        _whole(spec, params, rule.recovery, 1)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, FailureRecoveryRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights "
                             "(it counts active neighbours)")
        return {"adjacency": graph.to_scipy(), "internal": float(params[rule.internal]),
                "external": float(params[rule.external]),
                "threshold": _whole(spec, params, rule.threshold, 0),
                "recovery": _whole(spec, params, rule.recovery, 1)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, FailureRecoveryRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        gen = generator(state.seed)
        clock = np.full(n, c["recovery"], np.int64)
        clock[choose_nodes(init, n, gen)] = 0
        state.codes = (clock < c["recovery"]).astype(np.int8)
        state.data.update(rng=gen, clock=clock, active=clock >= c["recovery"],
                          active_steps=np.zeros(n, np.int64))

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [float(v) for v in np.bincount(state.codes, minlength=3)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        clock, outside, active = step(d["clock"], d["active"], c["adjacency"], c["internal"], c["external"],
                                      c["threshold"], c["recovery"], d["rng"].random((2, d["clock"].size)))
        d.update(clock=clock, active=active)
        d["active_steps"] += active
        state.codes = np.where(clock < c["recovery"], 1, np.where(outside, 2, 0)).astype(np.int8)
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        assert state.codes is not None
        n = state.codes.size
        rows = np.asarray(state.rows, np.float64).reshape(-1, 3)
        late = rows[rows.shape[0] // 2:] / n  # the second half of the recorded steps
        counts = np.bincount(state.codes, minlength=3)
        out: dict[str, Any] = {"n_nodes": n, "steps": int(state.step)}
        for name, v in zip(self.states(state.compiled), counts, strict=True):
            out[f"final_{name.replace(' ', '_')}"] = int(v)
        out.update(final_active_fraction=float(counts[0] / n),
                   late_mean_active_fraction=float(late[:, 0].mean()),
                   late_lowest_active_fraction=float(late[:, 0].min()),
                   late_highest_active_fraction=float(late[:, 0].max()),
                   late_mean_internally_failed_fraction=float(late[:, 1].mean()),
                   late_share_of_steps_mostly_active=float(np.mean(late[:, 0] > 0.5)))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(),
                "share_of_steps_active": d["active_steps"] / max(int(state.step), 1)}
