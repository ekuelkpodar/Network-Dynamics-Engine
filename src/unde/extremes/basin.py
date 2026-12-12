"""Basin stability: how likely is a random disturbance to end in a given
outcome?

Menck, Heitzig, Marwan and Kurths, "How basin stability complements the
linear-stability paradigm", Nature Physics 9 (2013) 89-92: draw initial
conditions from a stated distribution, run each to its end state, and report
the fraction that end in the outcome of interest.  The estimate is a
proportion from independent trials, so its standard error is
``sqrt(S (1 - S) / T)`` (their Methods).  The Wilson score interval is also
given because the normal interval is poor near 0 and 1.

The result depends on the distribution of initial conditions; that
distribution is part of the answer and is always reported.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

if TYPE_CHECKING:
    from ..spec import ModelSpec
    from ..substrates.static import StaticGraph


def wilson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion ``k / n``."""
    if n <= 0:
        raise ValueError("n must be positive")
    z = float(stats.norm.ppf(0.5 + level / 2))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class BasinStability:
    """Fraction of sampled initial conditions that reached the outcome."""

    estimate: float
    n_hits: int
    n: int
    standard_error: float
    interval: tuple[float, float]
    level: float
    description: str = ""
    """What was sampled and what counted as a hit."""

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def proportion(hits: ArrayLike, level: float = 0.95, description: str = "") -> BasinStability:
    """Basin stability from a boolean outcome per trial."""
    h = np.asarray(hits, bool).ravel()
    if h.size == 0:
        raise ValueError("no trials")
    k = int(h.sum())
    p = k / h.size
    return BasinStability(p, k, int(h.size), math.sqrt(p * (1 - p) / h.size),
                          wilson_interval(k, int(h.size), level), level, description)


def basin_stability(
    run: Callable[[Any], Any],
    sample: Callable[[np.random.Generator], Any],
    reached: Callable[[Any], bool],
    *,
    n: int = 500,
    seed: int = 0,
    level: float = 0.95,
    description: str = "",
) -> BasinStability:
    """General form: ``sample(rng)`` draws an initial condition, ``run`` maps it
    to an end state and ``reached`` says whether that is the outcome of
    interest."""
    rng = np.random.default_rng(seed)
    return proportion([bool(reached(run(sample(rng)))) for _ in range(n)], level, description)


def model_basin_stability(
    model: str | ModelSpec,
    graph: StaticGraph,
    params: dict[str, Any] | None = None,
    *,
    initial_count: int | tuple[int, int] = 1,
    scalar: str = "cascade_size",
    threshold: float,
    relative: bool = True,
    n: int = 500,
    seed: int = 0,
    max_time: float | None = None,
    max_steps: int | None = None,
    variant: str | None = None,
    level: float = 0.95,
) -> BasinStability:
    """Basin stability of a model on a network.

    Each trial seeds a random set of nodes and runs to the end.  With
    ``initial_count=(lo, hi)`` the size of the set is uniform on ``lo..hi``
    in each trial; the nodes are always uniform without replacement.  A trial
    is a hit when ``scalar`` (by default the number of nodes ever reached)
    is at least ``threshold`` (a fraction of the nodes when ``relative``).
    """
    from ..run.runner import ensemble

    cut = threshold * graph.n_nodes if relative else threshold
    rng = np.random.default_rng(seed)
    if isinstance(initial_count, tuple):
        lo, hi = initial_count
        if not 1 <= lo <= hi <= graph.n_nodes:
            raise ValueError("initial_count range must satisfy 1 <= lo <= hi <= number of nodes")
        sizes = rng.integers(lo, hi + 1, n)
        what = f"a uniform random number between {lo} and {hi} of random nodes"
    else:
        sizes = np.full(n, int(initial_count))
        what = f"{int(initial_count)} random node(s)"
    hits: list[NDArray[np.bool_]] = []
    values, counts = np.unique(sizes, return_counts=True)
    sub = np.random.SeedSequence(seed).generate_state(values.size, dtype=np.uint64)
    for size, count, s in zip(values.tolist(), counts.tolist(), sub.tolist(), strict=True):
        ens = ensemble(model, graph, params, n=count, initial=int(size), seed=int(s >> 1),
                       max_time=max_time, max_steps=max_steps, variant=variant)
        if scalar not in ens.scalars:
            raise ValueError(f"no scalar {scalar!r}; available: {sorted(ens.scalars)}")
        hits.append(np.asarray(ens.scalars[scalar], np.float64) >= cut)
    unit = f"{threshold:g} of the nodes" if relative else f"{threshold:g}"
    return proportion(np.concatenate(hits), level,
                      f"initial condition: {what}; hit: {scalar} >= {unit}")
