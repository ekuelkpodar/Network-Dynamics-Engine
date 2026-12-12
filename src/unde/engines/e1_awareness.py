"""Engine E1, awareness and epidemic on a two-layer multiplex network.

Executes :class:`~unde.spec.AwarenessEpidemicRule` specs on a
:class:`~unde.substrates.multilayer.MultilayerGraph` with exactly two
undirected, unweighted layers on the same nodes.  Awareness passes along the
links of the first layer, infection along the links of the second.

A node is in one of three states, coded 0, 1, 2: unaware and susceptible,
aware and susceptible, aware and infected.  Time is discrete and every node is
updated at the same moment from the states before the step; the three stages
of a step (awareness, infection, recovery) are in :func:`step`, a pure
function of the old states and of three uniform numbers per node, so that the
verification tests can drive it with prescribed numbers.

A run starts with the chosen nodes infected (and so aware) and every other
node unaware and susceptible.  It ends by itself only when every node is
unaware and susceptible, the one state nothing can leave.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import AwarenessEpidemicRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

Floats = NDArray[np.float64]
Codes = NDArray[np.int8]

UNAWARE, AWARE, INFECTED = 0, 1, 2


def step(codes: Codes, information: Any, contact: Any, inform: float, forget: float, infect: float,
         recover: float, attenuation: float, draws: Floats) -> Codes:
    """The states after one time step.

    ``information`` and ``contact`` are the 0/1 adjacency matrices of the two
    layers and ``draws`` holds three uniform numbers per node (shape 3 x N),
    one for each stage:

    1. an aware node becomes unaware when its first number is below
       ``forget``; an unaware node with a aware neighbours becomes aware when
       it is below 1 - (1 - inform)^a;
    2. a susceptible node with k infected neighbours is infected when its
       second number is below 1 - (1 - b)^k, b being ``infect`` if the node is
       unaware after stage 1 and ``attenuation * infect`` if it is aware;
    3. a node infected before the step stays infected when its third number is
       at least ``recover``.

    A node infected after the step is aware; any other node keeps the
    awareness it has after stage 1.
    """
    aware = codes != UNAWARE
    infected = codes == INFECTED
    told_by = np.asarray(information @ aware.astype(np.float64))
    exposed_to = np.asarray(contact @ infected.astype(np.float64))
    aware_now = np.where(aware, draws[0] >= forget, draws[0] < 1.0 - (1.0 - inform) ** told_by)
    chance = np.where(aware_now, attenuation * infect, infect)
    caught = ~infected & (draws[1] < 1.0 - (1.0 - chance) ** exposed_to)
    still = infected & (draws[2] >= recover)
    out = np.where(caught | still, INFECTED, np.where(aware_now, AWARE, UNAWARE))
    return out.astype(np.int8)


def _probability(spec: ModelSpec, params: dict[str, Any], name: str) -> float:
    value = float(params[name])
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{spec.id}: {name} is a probability and must lie between 0 and 1")
    return value


class AwarenessEpidemicEngine(SteppedEngine):
    """Engine E1 for awareness and epidemic on two layers (see the module docstring)."""

    code = "E1"
    #: chosen: the model has no end state while anybody is aware; 1000 steps is long against the
    #: few tens of steps the process needs to settle at the source's recovery probabilities
    default_max_steps = 1_000
    time_label = "Time step"
    substrate_kinds = ("multilayer",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, AwarenessEpidemicRule)
        for name in (rule.inform, rule.forget, rule.infect, rule.recover, rule.attenuation):
            _probability(spec, params, name)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, AwarenessEpidemicRule)
        if len(graph.layers) != 2:
            raise ValueError(f"{spec.id}: {spec.name} needs exactly two layers: the first carries "
                             "awareness, the second the infection")
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if any(layer.weights is not None for layer in graph.layers):
            raise ValueError(f"{spec.id}: {spec.name} is defined for layers without link weights")
        return {"information": graph.layers[0].to_scipy(), "contact": graph.layers[1].to_scipy(),
                **{key: float(params[name]) for key, name in (
                    ("inform", rule.inform), ("forget", rule.forget), ("infect", rule.infect),
                    ("recover", rule.recover), ("attenuation", rule.attenuation))}}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, AwarenessEpidemicRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        gen = generator(state.seed)
        codes = np.zeros(n, np.int8)
        codes[choose_nodes(init, n, gen)] = INFECTED
        state.codes = codes
        state.data.update(rng=gen, initial=codes.copy(), aware_steps=np.zeros(n, np.int64),
                          infected_steps=np.zeros(n, np.int64))

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [float(v) for v in np.bincount(state.codes, minlength=3)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        if not state.codes.any():
            return "absorbed"
        codes = step(state.codes, c["information"], c["contact"], c["inform"], c["forget"], c["infect"],
                     c["recover"], c["attenuation"], d["rng"].random((3, state.codes.size)))
        state.codes = codes
        d["aware_steps"] += codes != UNAWARE
        d["infected_steps"] += codes == INFECTED
        state.time = float(state.step + 1)
        return None if codes.any() else "absorbed"

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        assert state.codes is not None
        n = state.codes.size
        rows = np.asarray(state.rows, np.float64).reshape(-1, 3)
        late = rows[rows.shape[0] // 2:]  # the second half of the recorded steps
        counts = np.bincount(state.codes, minlength=3)
        out: dict[str, Any] = {"n_nodes": n, "steps": int(state.step)}
        for name, v in zip(self.states(state.compiled), counts, strict=True):
            out[f"final_{name.replace(' ', '_')}"] = int(v)
        out.update(final_infected_fraction=float(counts[INFECTED] / n),
                   final_aware_fraction=float((counts[AWARE] + counts[INFECTED]) / n),
                   late_mean_infected_fraction=float(late[:, INFECTED].mean() / n),
                   late_mean_aware_fraction=float((late[:, AWARE] + late[:, INFECTED]).mean() / n))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        steps = max(int(state.step), 1)
        return {"final_state": state.codes.copy(), "initial_state": d["initial"],
                "share_of_steps_aware": d["aware_steps"] / steps,
                "share_of_steps_infected": d["infected_steps"] / steps}
