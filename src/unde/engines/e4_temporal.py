"""Engine E4 on a changing network: differential equations for node values
whose coupling matrix is redrawn at every time step.

Executes :class:`~unde.spec.TemporalOdeRule` specs on an
:class:`~unde.substrates.adaptive.ActivityDrivenGraph`.  Time advances in steps
of the model's own ``dt``; in each step the contacts are drawn (they may depend
on the current values), the equations are integrated over the step with the
classical fourth-order Runge-Kutta method holding the contacts fixed, and the
contacts are discarded.  This is the algorithm of the source, not a general
integrator: the step ``dt`` is part of the model because it sets how fast the
network changes relative to the node values.

Cost: every active node weighs every other node, so a step costs about
(mean activity) x N^2 operations; the source's network of 1000 nodes takes
about 1-2 ms per step.

A run needs an end time.  As in the plain E4 engine it is reported at (up to)
``OUTPUT_STEPS`` evenly spaced times.  The contacts are kept as events
``(t, src, dst)``: during the step starting at ``t`` node ``dst`` received
input from node ``src``; :func:`contact_history` turns them into a
:class:`~unde.substrates.temporal.TemporalGraph`.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec
from ..substrates.adaptive import ActivityDrivenGraph
from ..substrates.temporal import TemporalGraph
from .base import Compiled
from .e4_ode import OUTPUT_STEPS
from .stepped import SteppedEngine, SteppedState, generator

#: at most this many contacts are kept as events; older steps are dropped first
MAX_KEPT_CONTACTS = 1_000_000


def homophily_weights(x: NDArray[np.float64], active: NDArray[np.int64],
                      beta: float) -> NDArray[np.float64]:
    """|x_i - x_j|^-beta for every active node i (rows) and every node j
    (Baumann et al. 2020, Eq. 2, before normalisation).  Equal values give
    ``inf``: such a peer is chosen before any peer at a finite distance."""
    d = np.abs(x[active][:, None] - x[None, :])
    with np.errstate(divide="ignore", over="ignore"):
        return np.asarray(d ** (-beta), np.float64)


def input_links(n: int, initiator: NDArray[np.int64], target: NDArray[np.int64],
                reciprocated: NDArray[np.bool_]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The non-zero entries (i, j) of the step's matrix A, as ``(receiver, sender)``
    arrays without repeats: every contact gives input from its initiator to its
    target, a reciprocated one also from the target to the initiator."""
    rows = np.concatenate([target, initiator[reciprocated]])
    cols = np.concatenate([initiator, target[reciprocated]])
    key = np.unique(rows * n + cols)
    return key // n, key % n


def rk4_step(x: NDArray[np.float64], rows: NDArray[np.int64], cols: NDArray[np.int64],
             k: float, alpha: float, dt: float) -> NDArray[np.float64]:
    """One classical Runge-Kutta step of dx_i/dt = -x_i + k sum_j A_ij tanh(alpha x_j)."""
    n = x.size

    def f(y: NDArray[np.float64]) -> NDArray[np.float64]:
        return -y + k * np.bincount(rows, weights=np.tanh(alpha * y)[cols], minlength=n)

    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return np.asarray(x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), np.float64)


class TemporalOdeEngine(SteppedEngine):
    """Engine E4 for :class:`~unde.spec.TemporalOdeRule`."""

    code = "E4"
    default_max_steps = OUTPUT_STEPS
    time_label = "Time"
    substrate_kinds = ("adaptive",)
    needs_max_time = True

    def compile(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
                variant: str | None = None) -> Compiled:
        if graph.kind not in self.substrate_kinds or not isinstance(graph, ActivityDrivenGraph):
            raise ValueError(f"{spec.id} {spec.name} runs on an activity-driven network "
                             "(unde.graphs.activity_driven)")
        rule = spec.rule_for(variant)
        self.check_params(spec, params, rule)
        return Compiled(spec, graph, params, self._check(spec, graph, params, rule), rule)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        if float(params["dt"]) <= 0.0:
            raise ValueError(f"{spec.id}: dt must be positive")

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("negative", "neutral", "positive")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "mean opinion", "mean conviction")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        if init.mode == "values":
            if init.values is None or len(init.values) != n:
                raise ValueError("initial opinions: give one value per node")
            x = np.asarray(init.values, np.float64)
            if not np.all(np.isfinite(x)):
                raise ValueError("initial opinions must be finite")
        else:
            # the source's initial condition: uniformly spaced on [-1, 1], in node order
            x = np.linspace(-1.0, 1.0, n)
        state.data.update(x=x, x0=x.copy(), rng=generator(state.seed), done=0, n_total=None,
                          contacts=deque(), kept=0, n_contacts=0, kept_from=0.0)
        state.codes = self._codes(x)

    @staticmethod
    def _codes(x: NDArray[np.float64]) -> NDArray[np.int8]:
        return (np.sign(x) + 1).astype(np.int8)

    def _row(self, state: SteppedState) -> list[float]:
        x = state.data["x"]
        assert state.codes is not None
        return [*(float(c) for c in np.bincount(state.codes, minlength=3)),
                float(x.mean()), float(np.abs(x).mean())]

    def _substep(self, state: SteppedState) -> None:
        c, d = state.compiled, state.data
        g: ActivityDrivenGraph = c.graph
        p = c.params
        x, rng, dt = d["x"], d["rng"], float(p["dt"])
        beta = float(p["beta"])
        pref = None if beta == 0.0 else (lambda active: homophily_weights(x, active, beta))
        initiator, target = g.draw(rng, pref)
        reciprocated = rng.random(initiator.size) < float(p["r"])
        rows, cols = input_links(g.n_nodes, initiator, target, reciprocated)
        d["x"] = rk4_step(x, rows, cols, float(p["K"]), float(p["alpha"]), dt)
        t = d["done"] * dt
        d["contacts"].append((t, cols.astype(np.int32), rows.astype(np.int32)))
        d["kept"] += rows.size
        d["n_contacts"] += rows.size
        while d["kept"] > MAX_KEPT_CONTACTS and len(d["contacts"]) > 1:
            d["kept"] -= d["contacts"].popleft()[1].size
            d["kept_from"] = d["contacts"][0][0]
        d["done"] += 1

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        dt = float(state.compiled.params["dt"])
        if d["n_total"] is None:
            if stop.max_time is None:
                raise ValueError("a differential-equation model has no natural end: give a max_time")
            # whole steps of dt; the last one may pass max_time by less than dt
            d["n_total"] = max(1, math.ceil(float(stop.max_time) / dt - 1e-9))
        n_total = d["n_total"]
        n_out = min(OUTPUT_STEPS, n_total)
        target = min(n_total, ((state.step + 1) * n_total) // n_out)
        while d["done"] < target:
            self._substep(state)
        state.time = d["done"] * dt
        state.codes = self._codes(d["x"])
        return "time-limit" if d["done"] >= n_total else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        x = d["x"]
        return {"n_nodes": int(x.size), "duration": float(state.time),
                "final_mean_opinion": float(x.mean()),
                "final_mean_conviction": float(np.abs(x).mean()),
                "final_positive_share": float(np.count_nonzero(x > 0) / x.size),
                "final_negative_share": float(np.count_nonzero(x < 0) / x.size),
                "n_time_steps": int(d["done"]), "n_contacts": int(d["n_contacts"]),
                "contacts_kept_from": float(d["kept_from"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "final_opinion": d["x"].copy(),
                "initial_opinion": d["x0"].copy(),
                "activity": state.compiled.graph.activity.copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        parts = list(state.data["contacts"])
        if not parts:
            return {"t": np.empty(0), "src": np.empty(0, np.int32), "dst": np.empty(0, np.int32)}
        return {"t": np.concatenate([np.full(s.size, t) for t, s, _ in parts]),
                "src": np.concatenate([s for _, s, _ in parts]),
                "dst": np.concatenate([r for _, _, r in parts])}


def contact_history(result: Any) -> TemporalGraph:
    """The network a run produced, as a directed temporal graph: a contact
    ``(u, v, t)`` means node ``v`` received input from node ``u`` during the
    time step that started at ``t``.  ``result`` is the :class:`RunResult` of a
    single realisation; if the run was long only its most recent contacts were
    kept (``scalars['contacts_kept_from']`` says from when)."""
    ev = result.events
    if not {"t", "src", "dst"} <= set(ev):
        raise ValueError("this result has no recorded contacts")
    return TemporalGraph.from_contacts(int(result.scalars["n_nodes"]), ev["src"], ev["dst"], ev["t"],
                                       directed=True)
