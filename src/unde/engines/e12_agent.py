"""Engine E12: agent simulation.

Executes :class:`~unde.spec.AgentRule` specs.  Unlike the other engines this
one is not declarative: its models share the scheduler (this class, on top of
:class:`~unde.engines.stepped.SteppedEngine`) and, where they interact within
a distance, the neighbour search of :mod:`unde.engines.neighbours`, but each
model has its own rule function.  A model is an :class:`AgentModel` registered
in :data:`MODELS` under the name the spec's rule refers to.

The agents are not nodes of a network (substrate ``none``).  Their number is
``InitSpec.count``; a model may also accept an explicit initial vector
(``InitSpec.values``).  A model that says so (``AgentModel.substrates``) also
runs on a static network; its agents are then the nodes, and the model decides
what the links mean.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import AgentRule, ModelSpec
from . import neighbours as nb
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Params = dict[str, Any]


@dataclass(frozen=True)
class AgentModel:
    """The rule functions of one agent model.

    ``begin`` builds the initial state in ``state.data``; ``step`` advances it
    by one time step and returns a stop reason or ``None``; ``row`` gives the
    values of ``series`` for the current state.
    """

    series: tuple[str, ...]
    check: Callable[[ModelSpec, Params], None]
    begin: Callable[[SteppedState, InitSpec], None]
    step: Callable[[SteppedState], str | None]
    row: Callable[[SteppedState], list[float]]
    scalars: Callable[[SteppedState], dict[str, Any]]
    node: Callable[[SteppedState], dict[str, NDArray[Any]]]
    #: substrate kinds the model is defined on
    substrates: tuple[str, ...] = ("none",)
    #: precomputation on the substrate (the result becomes ``Compiled.data``), if any
    prepare: Callable[[ModelSpec, Any, Params], dict[str, Any]] | None = None
    #: whether the model is defined on directed networks as well (a link then has a meaning
    #: that depends on its direction, which the model states)
    directed: bool = False
    #: initial-condition modes of the model when they differ from the engine's
    #: (empty: the model has no free initial condition, not even a number of agents)
    init_modes: tuple[str, ...] | None = None
    #: results of a single run that are not per agent (for a model that changes
    #: its network: the links at the end), if any
    events: Callable[[SteppedState], dict[str, NDArray[Any]]] | None = None


def _count(init: InitSpec, what: str) -> int:
    if init.mode != "random":
        raise ValueError(f"this model starts from a number of {what} placed at random: "
                         "use init mode 'random' with a count")
    return int(init.count)


# ====================================================================== Vicsek
@njit(cache=True, nogil=True)
def _vicsek_headings(sin: NDArray[np.float64], cos: NDArray[np.float64], indptr: NDArray[np.int64],
                     indices: NDArray[np.int64], noise: NDArray[np.float64],
                     out: NDArray[np.float64]) -> None:
    """Heading of every agent after one update: the direction of the summed unit
    vectors (``cos``, ``sin``) of its neighbours, itself included, plus its noise term."""
    for i in range(out.size):
        s = 0.0
        c = 0.0
        for q in range(indptr[i], indptr[i + 1]):
            s += sin[indices[q]]
            c += cos[indices[q]]
        out[i] = np.arctan2(s, c) + noise[i]


def order_parameter(theta: NDArray[np.float64]) -> float:
    """|sum of the unit heading vectors| / N: 1 when all agents move the same way."""
    return float(np.hypot(np.cos(theta).sum(), np.sin(theta).sum()) / theta.size)


def _vicsek_check(spec: ModelSpec, p: Params) -> None:
    if float(p["L"]) <= 0 or float(p["r"]) <= 0:
        raise ValueError(f"{spec.id}: the box size L and the radius r must be positive")
    if not 0.0 <= float(p["eta"]) <= 2 * np.pi:
        raise ValueError(f"{spec.id}: the noise eta must lie between 0 and 2π "
                         "(at 2π the new heading is uniformly random)")


def _vicsek_begin(state: SteppedState, init: InitSpec) -> None:
    n = _count(init, "particles")
    p = state.compiled.params
    rng = generator(state.seed)
    pos = rng.random((n, 2)) * float(p["L"])
    nb.wrap(pos, float(p["L"]))  # a product can round up to L itself
    theta = (rng.random(n) - 0.5) * (2 * np.pi)
    state.data.update(rng=rng, pos=pos, theta=theta)


def _vicsek_step(state: SteppedState) -> str | None:
    d, p = state.data, state.compiled.params
    box, radius, speed, eta = float(p["L"]), float(p["r"]), float(p["v"]), float(p["eta"])
    pos, theta = d["pos"], d["theta"]
    indptr, indices = nb.neighbours_cells(pos, box, radius)
    noise = eta * (d["rng"].random(theta.size) - 0.5)
    new = np.empty_like(theta)
    sin, cos = np.sin(theta), np.cos(theta)
    _vicsek_headings(sin, cos, indptr, indices, noise, new)
    # positions move with the velocities of time t, the headings that were just used
    pos[:, 0] += speed * cos
    pos[:, 1] += speed * sin
    nb.wrap(pos, box)
    d["theta"] = new
    state.time = float(state.step + 1)
    return None


def _vicsek_row(state: SteppedState) -> list[float]:
    return [order_parameter(state.data["theta"])]


def _vicsek_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    hist = np.asarray(state.rows, np.float64)[:, 0]  # one value per step, the start included
    late = hist[hist.size // 2:]
    return {"n_particles": int(d["theta"].size), "order_parameter": float(hist[-1]),
            "late_mean_order_parameter": float(late.mean()), "steps": state.step}


def _vicsek_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    heading = np.arctan2(np.sin(d["theta"]), np.cos(d["theta"]))  # brought into (-pi, pi]
    return {"x": d["pos"][:, 0].copy(), "y": d["pos"][:, 1].copy(), "heading": heading}


# ========================================================== Hegselmann-Krause
@njit(cache=True, nogil=True)
def _hk_update(x: NDArray[np.float64], eps: float, out: NDArray[np.float64]) -> None:
    """One synchronous update of opinions sorted in ascending order.

    Agent i's new opinion is the mean of all opinions j with |x_i - x_j| <= eps.
    In sorted order those form a window [lo, hi) that only moves right as i
    grows, so one sweep with running sums finds them all.  When every opinion
    in the window is identical the agent keeps its value exactly (the mean of
    equal numbers), which makes a settled profile an exact fixed point.
    """
    n = x.size
    prefix = np.zeros(n + 1, np.float64)
    for i in range(n):
        prefix[i + 1] = prefix[i] + x[i]
    lo = 0
    hi = 0
    for i in range(n):
        while x[i] - x[lo] > eps:
            lo += 1
        if hi < i + 1:
            hi = i + 1
        while hi < n and x[hi] - x[i] <= eps:
            hi += 1
        if x[lo] == x[hi - 1]:
            out[i] = x[i]
        else:
            out[i] = (prefix[hi] - prefix[lo]) / (hi - lo)


def opinion_groups(x: NDArray[np.float64], eps: float) -> int:
    """Number of groups of opinions separated from each other by more than ``eps``."""
    xs = np.sort(x)
    return int(1 + np.count_nonzero(np.diff(xs) > eps))


def _hk_check(spec: ModelSpec, p: Params) -> None:
    if float(p["epsilon"]) <= 0:
        raise ValueError(f"{spec.id}: the confidence bound epsilon must be positive")


def _hk_begin(state: SteppedState, init: InitSpec) -> None:
    if init.mode == "values":
        x = np.asarray(init.values, np.float64)
        if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
            raise ValueError("initial opinions must be a non-empty list of finite numbers")
    elif init.mode == "random":
        x = generator(state.seed).random(int(init.count))
    else:
        raise ValueError("this model starts from opinions drawn at random (init mode 'random' "
                         "with the number of agents) or from a list of opinions ('values')")
    state.data.update(x=x.copy(), x0=x.copy(), changed=True)


def _hk_step(state: SteppedState) -> str | None:
    d = state.data
    x = d["x"]
    order = np.argsort(x, kind="stable")
    new_sorted = np.empty_like(x)
    _hk_update(x[order], float(state.compiled.params["epsilon"]), new_sorted)
    new = np.empty_like(x)
    new[order] = new_sorted
    d["changed"] = not np.array_equal(new, x)
    d["x"] = new
    state.time = float(state.step + 1)
    return None if d["changed"] else "absorbed"


def _hk_row(state: SteppedState) -> list[float]:
    x = state.data["x"]
    return [float(opinion_groups(x, float(state.compiled.params["epsilon"]))),
            float(x.max() - x.min()), float(x.mean())]


def _hk_scalars(state: SteppedState) -> dict[str, Any]:
    d = state.data
    x = d["x"]
    distinct = int(np.unique(x).size)
    # the update that found nothing left to change is not a period of opinion change
    periods = state.step - (0 if d["changed"] else 1)
    return {"n_agents": int(x.size), "n_opinions": distinct, "consensus": int(distinct == 1),
            "n_groups": opinion_groups(x, float(state.compiled.params["epsilon"])),
            "mean_opinion": float(x.mean()), "periods": int(periods)}


def _hk_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"initial_opinion": d["x0"].copy(), "final_opinion": d["x"].copy()}


#: rule functions by the name used in ``AgentRule.model``
MODELS: dict[str, AgentModel] = {
    "vicsek": AgentModel(
        series=("order parameter",),
        check=_vicsek_check, begin=_vicsek_begin, step=_vicsek_step, row=_vicsek_row,
        scalars=_vicsek_scalars, node=_vicsek_node),
    "hegselmann-krause": AgentModel(
        series=("opinion groups", "opinion range", "mean opinion"),
        check=_hk_check, begin=_hk_begin, step=_hk_step, row=_hk_row,
        scalars=_hk_scalars, node=_hk_node),
}


class AgentEngine(SteppedEngine):
    """Engine E12.  ``InitSpec.count`` is the number of agents."""

    code = "E12"
    #: models without an end state (Vicsek) stop here unless the caller sets ``max_steps``
    default_max_steps = 1_000
    time_label = "Step"
    threaded = True  # the kernels release the GIL
    substrate_kinds = ("none", "static")
    #: what the interface offers; from Python, models that say so also accept ``values``
    init_modes = ("random",)

    @staticmethod
    def _model(rule: Any) -> AgentModel:
        assert isinstance(rule, AgentRule)
        return MODELS[rule.model]

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        self._model(rule).check(spec, params)

    def allows_directed(self, rule: Any) -> bool:
        return self._model(rule).directed

    def init_modes_for(self, rule: Any) -> tuple[str, ...]:
        modes = self._model(rule).init_modes
        return self.init_modes if modes is None else modes

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        model = self._model(rule)
        if graph.kind not in model.substrates:
            raise ValueError(f"{spec.id}: this model does not run on {graph.kind} substrates")
        return {} if model.prepare is None else model.prepare(spec, graph, params)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self._model(compiled.rule).series

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        self._model(state.compiled.rule).begin(state, init)

    def _row(self, state: SteppedState) -> list[float]:
        return self._model(state.compiled.rule).row(state)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        return self._model(state.compiled.rule).step(state)

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        return self._model(state.compiled.rule).scalars(state)

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return self._model(state.compiled.rule).node(state)

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        listed = self._model(state.compiled.rule).events
        return {} if listed is None else listed(state)
