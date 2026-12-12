"""Multilevel splitting: estimating the probability of a rare event.

Brute force needs of the order of ``100 / p`` runs to estimate a probability
``p`` to 10 %.  Splitting breaks the rare event into a chain of less rare
steps.  Choose levels ``L1 < L2 < ... < Lm`` of a score (for example the
number of infected nodes) where reaching ``Lm`` is the rare event.  Stage 1
runs ``n`` trajectories from the initial condition and records the state of
each at the moment it first reaches ``L1``.  Stage ``i`` restarts ``n``
trajectories from states drawn (with replacement) from the entrance states of
stage ``i - 1`` and records which reach ``Li``.  The estimate is the product
of the stage success fractions.

This is fixed-effort splitting with multinomial resampling; see Garvels,
"The splitting method in rare event simulation" (PhD thesis, University of
Twente, 2000), ch. 2, and L'Ecuyer, Demers and Tuffin, "Rare events,
splitting, and quasi-Monte Carlo", ACM TOMACS 17 (2007) art. 9.  The estimator
is unbiased for a Markov process when a trajectory is restarted from the exact
state in which it crossed a level.

Uncertainty: the stages are not independent, so no formula for the variance is
used.  The whole procedure is repeated ``repeats`` times with independent
random numbers; the reported estimate is the mean and its standard error is
the standard deviation of the repeats over ``sqrt(repeats)``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ..spec import ModelSpec
    from ..substrates.static import StaticGraph


@dataclass(frozen=True)
class SplittingResult:
    """Estimated probability of reaching the last level."""

    probability: float
    standard_error: float
    repeats: NDArray[np.float64]
    """The estimate from each independent repeat."""
    stage_probabilities: NDArray[np.float64]
    """Mean success fraction of each stage over the repeats that reached it."""
    levels: tuple[float, ...]
    n_per_stage: int
    n_trajectories: int
    """Trajectory segments simulated in total."""
    description: str = ""

    @property
    def stalled_at(self) -> float | None:
        """The first level that no trajectory reached in any repeat, if the
        estimate is zero.  The remedy is more levels (closer together) or more
        trajectories per stage; a zero estimate here is not evidence that the
        event is impossible."""
        if self.probability > 0:
            return None
        for level, p in zip(self.levels, self.stage_probabilities, strict=True):
            if not p > 0:
                return level
        return None

    @property
    def relative_error(self) -> float:
        return self.standard_error / self.probability if self.probability > 0 else math.inf

    def to_dict(self) -> dict[str, Any]:
        return {"probability": self.probability, "standard_error": self.standard_error,
                "relative_error": self.relative_error, "repeats": self.repeats.tolist(),
                "stage_probabilities": self.stage_probabilities.tolist(),
                "levels": list(self.levels), "n_per_stage": self.n_per_stage,
                "n_trajectories": self.n_trajectories, "description": self.description,
                "stalled_at": self.stalled_at}


def multilevel_splitting(
    start: Callable[[int], Any],
    run_to: Callable[[Any, float], bool],
    clone: Callable[[Any, int], Any],
    levels: Sequence[float],
    *,
    n: int = 1000,
    repeats: int = 10,
    seed: int = 0,
    description: str = "",
) -> SplittingResult:
    """Fixed-effort multilevel splitting for any Markov simulator.

    * ``start(seed)`` returns a fresh trajectory state;
    * ``run_to(state, level)`` advances it in place until its score first
      reaches ``level`` (return ``True``) or it can no longer do so, e.g. it
      was absorbed or ran out of time (return ``False``);
    * ``clone(state, seed)`` returns an independent copy of a state that will
      use new random numbers from then on;
    * ``levels`` are increasing; the last is the rare event.
    """
    lv = tuple(float(x) for x in levels)
    if not lv or any(b <= a for a, b in itertools.pairwise(lv)):
        raise ValueError("levels must be a non-empty increasing sequence")
    if n < 2 or repeats < 2:
        raise ValueError("need n >= 2 trajectories per stage and at least 2 repeats")
    root = np.random.SeedSequence(seed)
    estimates = np.zeros(repeats)
    stage_sum = np.zeros(len(lv))
    stage_n = np.zeros(len(lv))
    total = 0
    for r, child in enumerate(root.spawn(repeats)):
        rng = np.random.default_rng(child)

        def new_seed(rng: np.random.Generator = rng) -> int:
            return int(rng.integers(0, 2**63 - 1))

        pool: list[Any] = []
        p = 1.0
        for i, level in enumerate(lv):
            hits: list[Any] = []
            for _ in range(n):
                s = start(new_seed()) if i == 0 else clone(pool[int(rng.integers(len(pool)))],
                                                           new_seed())
                total += 1
                if run_to(s, level):
                    hits.append(s)
            frac = len(hits) / n
            stage_sum[i] += frac
            stage_n[i] += 1
            p *= frac
            if not hits:
                break
            pool = hits
        estimates[r] = p
    with np.errstate(invalid="ignore"):
        stages = np.where(stage_n > 0, stage_sum / np.maximum(stage_n, 1), np.nan)
    return SplittingResult(
        float(estimates.mean()), float(estimates.std(ddof=1) / math.sqrt(repeats)), estimates,
        stages, lv, n, total, description,
    )


def model_rare_event(
    model: str | ModelSpec,
    graph: StaticGraph,
    params: dict[str, Any] | None = None,
    *,
    target: int,
    state: str | None = None,
    levels: Sequence[int] | None = None,
    n_levels: int = 8,
    initial: Any = None,
    n: int = 1000,
    repeats: int = 10,
    seed: int = 0,
    max_time: float | None = None,
    variant: str | None = None,
) -> SplittingResult:
    """Probability that the number of nodes in ``state`` (default: the model's
    activation state, e.g. Infected) ever reaches ``target``, before the
    process dies out or ``max_time`` passes.

    Available for compartmental models (engine E1), whose state can be
    restarted exactly.  ``levels`` default to ``n_levels`` evenly spaced counts
    between the initial count and ``target``.  With an initial condition of
    random nodes, the probability is averaged over that choice too.
    """
    from ..engines import ENGINES
    from ..engines.e1_discrete import DiscreteStateEngine
    from ..run.config import StopSpec
    from ..run.runner import _prepare
    from ..spec import CompartmentalRule

    spec, engine, compiled, cfg = _prepare(model, graph, params, initial, seed, max_time, None,
                                           variant, {})
    if not isinstance(compiled.rule, CompartmentalRule) or not isinstance(engine, DiscreteStateEngine):
        raise ValueError(f"{spec.id} {spec.name} runs on engine {spec.engine}; splitting is "
                         "available for compartmental models (engine E1) only")
    assert engine is ENGINES["E1"]
    name = state or compiled.rule.activation_state
    if name not in compiled.rule.states:
        raise ValueError(f"no state {name!r}; states are {list(compiled.rule.states)}")
    code = compiled.rule.states.index(name)
    probe = engine.initialise(compiled, cfg.init, 0)
    first = int(probe.arrays["counts"][code])
    if target <= first:
        raise ValueError(f"the run starts with {first} nodes in {name}; the target must be larger")
    if target > graph.n_nodes:
        raise ValueError("the target exceeds the number of nodes")
    if levels is None:
        k = min(n_levels, target - first)
        lv = sorted({round(float(x)) for x in np.linspace(first, target, k + 1)[1:]})
    else:
        lv = [int(x) for x in levels]
        if lv[-1] != target:
            raise ValueError("the last level must equal the target")
        if lv[0] <= first:
            raise ValueError("levels must exceed the initial count")
    stop = StopSpec(max_time=max_time, max_steps=engine.default_max_steps)

    def run_to(s: Any, level: float) -> bool:
        return engine.advance(s, stop, level=(name, int(level))) == "level"

    return multilevel_splitting(
        lambda sd: engine.initialise(compiled, cfg.init, sd), run_to, engine.clone, lv,
        n=n, repeats=repeats, seed=seed,
        description=f"{spec.name}: number of nodes in {name} reaches {target}"
        + (f" before time {max_time:g}" if max_time is not None else " before the process dies out"),
    )
