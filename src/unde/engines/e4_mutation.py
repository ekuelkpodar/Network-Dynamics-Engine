"""A system of engine E4: selection with mutation between types, in the form
of the grammar-learning equation of Nowak, Komarova and Niyogi (2001, Eq. 1).

n types (in the source: candidate grammars) have shares x_i that add up to 1.
Type i earns f_i = sum_j x_j F_ij with F_ij = (a_ij + a_ji)/2, reproduces in
proportion to it, and an offspring of type j is of type i with probability
Q_ji:

    dx_i/dt = sum_j x_j f_j Q_ji - phi x_i,   phi = sum_i x_i f_i.

No network and no randomness beyond the initial shares.  The matrix Q comes
from one of the source's descriptions of learning (see
:class:`~unde.spec.OdeRule`, system ``replicator-mutator``).

The system is registered in :data:`unde.engines.e4_ode.SYSTEMS`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_evolution2 import (
    batch_learner_accuracy,
    memoryless_learning_matrix,
    uniform_learning_matrix,
)
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec
from .stepped import generator

Arr = NDArray[np.float64]

#: most types (the matrices have n x n entries and a run records n series)
MOST_TYPES = 100


def _matrix(spec: ModelSpec, name: str, value: Any, n: int) -> Arr | None:
    """An n x n matrix given row by row, or ``None`` when one number was given."""
    flat = np.atleast_1d(np.asarray(value, np.float64))
    if flat.size == 1:
        return None
    if flat.size != n * n:
        raise ValueError(f"{spec.id}: {name} must be one number or the {n} x {n} entries of a "
                         f"matrix row by row; got {flat.size} numbers")
    return flat.reshape(n, n)


def prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    """Check the parameters and build the matrices a, F and Q."""
    n_given = float(p["n"])
    if n_given != int(n_given) or not 2 <= n_given <= MOST_TYPES:
        raise ValueError(f"{spec.id}: n must be a whole number from 2 to {MOST_TYPES}")
    n = int(n_given)
    a = _matrix(spec, "a", p["a"], n)
    uniform = a is None
    if a is None:
        level = float(np.atleast_1d(np.asarray(p["a"], np.float64))[0])
        a = np.full((n, n), level)
        np.fill_diagonal(a, 1.0)
    else:
        level = math.nan
    if np.any(a < 0.0) or np.any(a > 1.0):
        raise ValueError(f"{spec.id}: the entries of a are probabilities and must lie in [0, 1]")
    if np.any(np.diagonal(a) != 1.0):
        raise ValueError(f"{spec.id}: the diagonal of a must be 1 (a speaker's sentences are "
                         "compatible with the speaker's own grammar)")
    learning = str(p["learning"])
    sentences = float(p["b"])
    if learning in ("memoryless", "batch") and sentences != int(sentences):
        raise ValueError(f"{spec.id}: b must be a whole number of sentences")
    if learning == "accuracy":
        q = uniform_learning_matrix(n, float(p["q"]))
    elif learning == "memoryless":
        q = memoryless_learning_matrix(a, int(sentences))
    elif learning == "batch":
        if not uniform:
            raise ValueError(f"{spec.id}: the source gives the batch learner's accuracy only when "
                             "all grammars are equally far apart: give a as one number")
        q = uniform_learning_matrix(n, batch_learner_accuracy(level, n, sentences))
    else:
        given = _matrix(spec, "Q", p["Q"], n)
        if given is None:
            if float(np.atleast_1d(np.asarray(p["Q"], np.float64))[0]) != 1.0:
                raise ValueError(f"{spec.id}: Q must be the n x n matrix row by row, or the single "
                                 "number 1 for learning without mistakes")
            given = np.eye(n)
        if np.any(given < 0.0) or np.any(np.abs(given.sum(axis=1) - 1.0) > 1e-9):
            raise ValueError(f"{spec.id}: every row of Q must be probabilities that add up to 1")
        q = given
    return {"n": n, "a": a, "payoff": 0.5 * (a + a.T), "learning": q, "uniform": uniform,
            "accuracy": float(np.diagonal(q).mean())}


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    n = shared["n"]
    if init.mode == "values":
        if init.values is None or len(init.values) != n:
            raise ValueError(f"initial shares need one value per type ({n})")
        x = np.asarray(init.values, np.float64)
        if np.any(x < 0) or abs(float(x.sum()) - 1.0) > 1e-9:
            raise ValueError("initial shares must be non-negative and add up to 1")
    elif init.mode == "random":
        x = generator(seed).dirichlet(np.ones(n))  # uniform over all possible mixes
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return shared, x / x.sum()


def _rhs(t: float, x: Vec, c: dict[str, Any]) -> Vec:
    f = c["payoff"] @ x
    return np.asarray((x * f) @ c["learning"] - float(x @ f) * x)


def _series(x: Vec, c: dict[str, Any]) -> list[float]:
    return [*(float(v) for v in x), float(x @ c["payoff"] @ x)]


def _names(shared: dict[str, Any]) -> tuple[str, ...]:
    return (*(f"share_{i + 1}" for i in range(shared["n"])), "coherence")


def _summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    n = c["n"]
    last = arr[-1, :n]
    late = arr[arr.shape[0] // 2:, :n]
    return {"largest_share": float(last.max()), "dominant_type": int(np.argmax(last)) + 1,
            "learning_accuracy": c["accuracy"],
            "late_share_range": float((late.max(axis=0) - late.min(axis=0)).max()),
            "total_share": float(last.sum())}


SYSTEMS["replicator-mutator"] = OdeSystem(
    "none", _rhs, (), _series, _begin, prepare, names=_names, summary=_summary)
