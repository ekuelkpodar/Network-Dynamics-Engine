"""Engine E4, reaction-diffusion of particles: particles that react inside the
nodes of a network and hop between them (a metapopulation).

Executes :class:`~unde.spec.ReactionDiffusionRule` specs on an undirected,
unweighted :class:`~unde.substrates.static.StaticGraph`, in discrete time.
The process is stochastic and its state is a whole number of particles per
node, so nothing here is a differential equation; the registry files the model
under engine code E4, and this is that code's implementation for this kind of
rule.

Every particle is followed individually (its node and its kind), as in the
source (Colizza, Pastor-Satorras, Vespignani 2007, Methods, "Monte-Carlo
simulations").  One time step:

1. *Reaction*, in all nodes at once, from the numbers at the start of the
   step.  Each active particle (B) becomes passive (A) with probability mu.
   Each passive particle in a node holding b active particles becomes active
   with probability 1 - (1 - beta)^b (type I) or 1 - (1 - beta / rho_i)^b
   (type II), rho_i being the number of particles in the node.
2. *Diffusion*.  Every active particle (those just made included) moves to a
   neighbour of its node, each neighbour equally likely.  Passive particles
   do the same, or stay, as the model's parameter says.

The step is one function, :func:`react_and_move`, so that tests can use it
directly.  The work per step is proportional to the number of particles,
which is fixed for a run and limited to ``MOST_PARTICLES``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ReactionDiffusionRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]

#: the most particles a run may hold (memory and time per step grow with it)
MOST_PARTICLES = 20_000_000


def conversion_probability(active: Ints, total: Ints, beta: float, per_contact: bool) -> NDArray[np.float64]:
    """Probability that a passive particle becomes active, for every node.

    ``active`` and ``total`` are the numbers of active and of all particles in
    each node.  1 - (1 - beta)^b, or with ``per_contact`` 1 - (1 - beta / rho)^b
    (0 in an empty node).
    """
    if per_contact:
        rate = beta / np.maximum(total, 1)
    else:
        rate = np.full(active.shape, beta)
    return np.asarray(1.0 - (1.0 - rate) ** active, np.float64)


def react_and_move(position: Ints, is_active: Bools, indptr: Ints, indices: NDArray[np.int32],
                   degree: Ints, mu: float, beta: float, per_contact: bool, passive_moves: bool,
                   rng: np.random.Generator) -> tuple[Ints, Bools]:
    """One time step for all particles; returns the new positions and kinds."""
    n = degree.size
    active = np.bincount(position[is_active], minlength=n).astype(np.int64)
    total = np.bincount(position, minlength=n).astype(np.int64)
    become_active = conversion_probability(active, total, beta, per_contact)
    u = rng.random(position.size)
    # both reactions use the numbers before the step: they happen at the same time
    now_active = np.where(is_active, u >= mu, u < become_active[position])
    movers = np.arange(position.size) if passive_moves else np.flatnonzero(now_active)
    at = position[movers]
    k = degree[at]
    free = k > 0  # a particle on a node without links has nowhere to go
    movers, at, k = movers[free], at[free], k[free]
    pick = (rng.random(movers.size) * k).astype(np.int64)
    np.minimum(pick, k - 1, out=pick)
    new_position = position.copy()
    new_position[movers] = indices[indptr[at] + pick]
    return new_position, np.asarray(now_active, np.bool_)


def n_particles(density: float, n_nodes: int, active_share: float) -> tuple[int, int]:
    """(particles, active particles at the start): density times the number of
    nodes, and the active share of that, each rounded to a whole number."""
    total = round(density * n_nodes)
    return total, round(active_share * total)


class ReactionDiffusionEngine(SteppedEngine):
    """Engine E4 for reacting, hopping particles (see the module docstring)."""

    code = "E4"
    #: an active state has no end of its own; the source does not state the length of its runs
    default_max_steps = 1_000
    time_label = "Step"
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ReactionDiffusionRule)
        if float(params[rule.density]) <= 0:
            raise ValueError(f"{spec.id}: the number of particles per node must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ReactionDiffusionRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights "
                             "(a particle moves to each neighbour with equal probability)")
        n = graph.n_nodes
        if graph.to_scipy().diagonal().any():
            raise ValueError(f"{spec.id}: the network must not have links from a node to itself")
        total, active = n_particles(float(params[rule.density]), n, float(params[rule.active_share]))
        if total < 1:
            raise ValueError(f"{spec.id}: there must be at least one particle")
        if total > MOST_PARTICLES:
            raise ValueError(f"{spec.id}: {total:,} particles; at most {MOST_PARTICLES:,} can be followed")
        return {"degree": np.asarray(graph.out_degree, np.int64), "particles": total, "active": active,
                "mu": float(params[rule.decay]), "beta": float(params[rule.contact]),
                "per_contact": params[rule.reaction] == "type-II",
                "passive_moves": params[rule.passive_moves] == "yes",
                "indptr": np.asarray(graph.indptr, np.int64), "indices": graph.indices}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        rule = compiled.rule
        assert isinstance(rule, ReactionDiffusionRule)
        passive, active = rule.states
        return (f"{passive} particles per node", f"{active} particles per node",
                f"share of particles that are {active}")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        position = rng.integers(0, c["degree"].size, size=c["particles"]).astype(np.int64)
        is_active = np.zeros(c["particles"], np.bool_)
        # the particles are placed independently, so which of them start active does not matter
        is_active[:c["active"]] = True
        state.data.update(rng=rng, position=position, is_active=is_active)
        if c["active"] == 0:
            state.stop_reason = "absorbed"

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        n = c["degree"].size
        active = int(np.count_nonzero(d["is_active"]))
        return [(c["particles"] - active) / n, active / n, active / c["particles"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["position"], d["is_active"] = react_and_move(
            d["position"], d["is_active"], c["indptr"], c["indices"], c["degree"], c["mu"], c["beta"],
            c["per_contact"], c["passive_moves"], d["rng"])
        state.time = float(state.step + 1)
        return None if d["is_active"].any() else "absorbed"

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        share = np.asarray([row[2] for row in state.rows], np.float64)
        return {"n_nodes": int(c["degree"].size), "particles": int(c["particles"]),
                "steps": int(state.step), "final_active_share": float(share[-1]),
                # average over the second half of what has been recorded so far
                "late_mean_active_share": float(share[share.size // 2:].mean()),
                "extinct": int(share[-1] == 0.0)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        n = c["degree"].size
        active = np.bincount(d["position"][d["is_active"]], minlength=n).astype(np.int64)
        total = np.bincount(d["position"], minlength=n).astype(np.int64)
        return {"passive_particles": total - active, "active_particles": active}
