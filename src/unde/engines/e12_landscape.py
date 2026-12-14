"""Engine E12, adaptive walks on an uncorrelated fitness landscape (Kauffman
and Levin 1987, section 'Adaptation on an uncorrelated landscape').

Executes :class:`~unde.spec.AdaptiveWalkRule`.  The model has no network of
its own: the space walked on is the set of all sequences of N positions with
B letters each (for B = 2 the corners of the N-dimensional cube), two
sequences being neighbours when they differ at exactly one position.  Every
sequence has D = (B - 1) N neighbours.

*Landscape.*  Every one of the B^N sequences gets a fitness drawn
independently and uniformly between 0 and 1 (the source's explicit
assumption; only the order of the values matters to a walk).  The landscape
is drawn anew for every run from the run's seed.

*Walk.*  From the present sequence the walk moves to a fitter neighbour:
with ``move`` 'random' to one picked with equal probability among all fitter
neighbours (the source's rule), with 'fittest' to the fittest neighbour (the
source's 'greedy' walk).  It ends ('absorbed') at a sequence without a
fitter neighbour, a local optimum.  It starts at a sequence picked at random
(``start`` 'random') or at the least fit sequence of the landscape
('lowest', the start of the source's estimates).

The whole landscape is held in memory, which limits B^N to
``MAX_SEQUENCES``.  Work per step is proportional to D, plus one pass over
the landscape for the rank of the present sequence.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_supply import uncorrelated_local_optima
from ..run.config import InitSpec, StopSpec
from ..spec import AdaptiveWalkRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: most sequences of a landscape (their fitness values are all drawn and kept: 8 bytes each)
MAX_SEQUENCES = 2 ** 20
MOVES = ("random", "fittest")
STARTS = ("random", "lowest")


def neighbours_of(sequence: int, weights: NDArray[np.int64], letters: int) -> NDArray[np.int64]:
    """The (B - 1) N sequences that differ from ``sequence`` at exactly one position.

    A sequence is the whole number whose digits in base ``letters`` are its
    letters; ``weights`` holds the place values B^0, B^1, ...
    """
    digits = (sequence // weights) % letters
    shifts = np.arange(1, letters, dtype=np.int64)
    other = (digits[:, None] + shifts[None, :]) % letters
    out: NDArray[np.int64] = (sequence + (other - digits[:, None]) * weights[:, None]).ravel()
    return out


def count_local_optima(fitness: NDArray[np.float64], sites: int, letters: int) -> int:
    """Number of sequences that are fitter than all their one-mutant neighbours."""
    index = np.arange(fitness.size, dtype=np.int64)
    best = np.ones(fitness.size, dtype=np.bool_)
    for site in range(sites):
        weight = letters ** site
        digit = (index // weight) % letters
        for shift in range(1, letters):
            best &= fitness > fitness[index + (((digit + shift) % letters) - digit) * weight]
    return int(best.sum())


class AdaptiveWalkEngine(SteppedEngine):
    """Engine E12 for :class:`~unde.spec.AdaptiveWalkRule` (see the module docstring)."""

    code = "E12"
    #: a walk visits every sequence at most once
    default_max_steps = MAX_SEQUENCES
    time_label = "Step"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, AdaptiveWalkRule)
        n, b = float(params[rule.sites]), float(params[rule.letters])
        if n != int(n) or n < 1:
            raise ValueError(f"{spec.id}: {rule.sites} must be a whole number, 1 or more")
        if b != int(b) or b < 2:
            raise ValueError(f"{spec.id}: {rule.letters} must be a whole number, 2 or more")
        if n * math.log(b) > math.log(MAX_SEQUENCES) + 1e-9:
            raise ValueError(f"{spec.id}: {rule.letters}^{rule.sites} sequences are more than the "
                             f"{MAX_SEQUENCES} the landscape can hold; use fewer sites or letters")
        if params[rule.move] not in MOVES:
            raise ValueError(f"{spec.id}: {rule.move} must be one of {MOVES}")
        if params[rule.start] not in STARTS:
            raise ValueError(f"{spec.id}: {rule.start} must be one of {STARTS}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, AdaptiveWalkRule)
        n, b = int(params[rule.sites]), int(params[rule.letters])
        return {"sites": n, "letters": b, "total": b ** n, "neighbours": (b - 1) * n,
                "weights": b ** np.arange(n, dtype=np.int64),
                "greedy": params[rule.move] == "fittest", "lowest": params[rule.start] == "lowest"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("fitness", "relative rank", "fitter neighbours")

    def _look(self, state: SteppedState) -> None:
        """Find the fitter neighbours of the present sequence and its rank."""
        c, s = state.compiled.data, state.data
        fitness = s["fitness"]
        around = neighbours_of(int(s["at"]), c["weights"], c["letters"])
        here = fitness[s["at"]]
        s["fitter"] = around[fitness[around] > here]
        s["rank"] = int(np.count_nonzero(fitness < here)) + 1

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        fitness = rng.random(c["total"])
        at = int(np.argmin(fitness)) if c["lowest"] else int(rng.integers(c["total"]))
        state.data.update(rng=rng, fitness=fitness, at=at, start=at, moves=0, optima=None)
        self._look(state)
        state.data["start_rank"] = state.data["rank"]
        if state.data["fitter"].size == 0:
            state.stop_reason = "absorbed"  # the start is a local optimum: a walk of length 0

    def _row(self, state: SteppedState) -> list[float]:
        c, s = state.compiled.data, state.data
        return [float(s["fitness"][s["at"]]), s["rank"] / c["total"], float(s["fitter"].size)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, s = state.compiled.data, state.data
        fitter = s["fitter"]
        if fitter.size == 0:
            return "absorbed"
        if c["greedy"]:
            s["at"] = int(fitter[np.argmax(s["fitness"][fitter])])
        else:
            s["at"] = int(fitter[s["rng"].integers(fitter.size)])
        s["moves"] += 1
        state.time = float(s["moves"])
        self._look(state)
        return "absorbed" if s["fitter"].size == 0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, s = state.compiled.data, state.data
        if s["optima"] is None:  # one pass over the landscape per neighbour; done once per run
            s["optima"] = count_local_optima(s["fitness"], c["sites"], c["letters"])
        fitness = s["fitness"]
        return {"walk_length": int(s["moves"]), "sequences": int(c["total"]),
                "neighbours": int(c["neighbours"]),
                "start_fitness": float(fitness[s["start"]]), "start_rank": int(s["start_rank"]),
                "fitness": float(fitness[s["at"]]), "rank": int(s["rank"]),
                "relative_rank": s["rank"] / c["total"],
                "fitter_neighbours": int(s["fitter"].size),
                "at_global_optimum": int(s["rank"] == c["total"]),
                "local_optima": int(s["optima"]),
                "local_optima_expected": uncorrelated_local_optima(c["sites"], c["letters"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        # one entry per position of the present sequence
        c = state.compiled.data
        return {"letter": ((int(state.data["at"]) // c["weights"]) % c["letters"]).astype(np.int64)}


__all__ = ["MAX_SEQUENCES", "MOVES", "STARTS", "AdaptiveWalkEngine", "count_local_optima", "neighbours_of"]
