"""One system of differential equations, registered in
:data:`unde.engines.e4_ode.SYSTEMS` when this module is imported.

``random-community``  the disturbances x_j of the populations of n species
from an equilibrium, near that equilibrium (May 1972, Eqs. 1 and 2):

    dx/dt = A x,    A = B - I

Every species alone returns to its equilibrium at the rate 1 (the diagonal of
A is -1; this sets the unit of time).  The element b_jk of B is the effect of
species k on species j.  It is zero where the network has no link from k to j;
where it has one, it is a random number with mean zero and mean square
alpha^2, drawn once per realisation and then fixed.  A link of an undirected
network counts in both directions, with two independent strengths.  On a
directed random network in which every possible link is present with
probability C this is the ensemble of the source.

The source asks for 'some statistical distribution' with mean zero and a given
mean square and names none; three are offered: ``normal`` (standard deviation
alpha), ``uniform`` (between -alpha sqrt(3) and alpha sqrt(3)) and
``two-point`` (+alpha or -alpha with equal probability).

The strengths are drawn from the realisation's stream in the order of the rows
of B (the species affected), within a row in the order of the node numbers of
the species that affect it; then the initial disturbances, independent
standard normal numbers, unless initial values are given.

The equations are linear, so a solution can shrink or grow by any factor.  To
keep its relative accuracy the system advances itself: the state is held as a
vector of length 1 and the logarithm of its length; every recorded interval is
cut into pieces over which the length changes by at most a factor e^5, each
integrated with DOP853 at the engine's tolerances from a vector of length 1.
A run ends with the reason ``size-limit`` when the length reaches
:data:`DIVERGED`, or when it has integrated :data:`MAX_PIECES` pieces.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import norm as sparse_norm

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import ATOL, RTOL, SYSTEMS, OdeSystem, Vec
from .stepped import generator

#: most species (nodes) of a community
MAX_SPECIES = 5000
#: a run ends with the reason ``size-limit`` when the length of the vector of
#: disturbances reaches this
DIVERGED = 1e12
#: most elements of B that are not zero
MAX_INTERACTIONS = 2_000_000
#: a single run lists its drawn interactions up to this many
MAX_LISTED = 200_000
#: the leading eigenvalue is worked out for a run's summary up to this many species
MAX_EIGEN_SPECIES = 400
#: largest change of the logarithm of the length over one integrated piece
_PIECE = 5.0
#: a run ends with the reason ``size-limit`` after this many pieces: this bounds
#: the work of a run whatever its time limit
MAX_PIECES = 20000

DISTRIBUTIONS = ("normal", "uniform", "two-point")


def _check(spec: ModelSpec, p: dict[str, Any]) -> None:
    if p["distribution"] not in DISTRIBUTIONS:
        raise ValueError(f"{spec.id}: distribution must be one of {DISTRIBUTIONS}")
    if not math.isfinite(float(p["strength"])) or float(p["strength"]) < 0:
        raise ValueError(f"{spec.id}: strength must be a number that is not negative")


def interaction_pattern(graph: Any) -> sparse.csr_array:
    """Which elements of B are not zero: entry [j, k] is 1 where species k
    affects species j, that is where the network has a link from k to j (a
    link of an undirected network counts both ways).  Rows and, within a row,
    columns are in the order of the node numbers."""
    pattern = sparse.csr_array(graph.to_scipy().T)
    pattern.sum_duplicates()
    pattern.sort_indices()
    pattern.data = np.ones(pattern.data.size)
    return pattern


def draw_strengths(rng: np.random.Generator, count: int, strength: float,
                   distribution: str) -> NDArray[np.float64]:
    """``count`` independent numbers with mean zero and mean square ``strength``^2."""
    if distribution == "normal":
        return np.asarray(rng.normal(0.0, 1.0, count) * strength)
    if distribution == "uniform":
        return np.asarray(rng.uniform(-1.0, 1.0, count) * (strength * math.sqrt(3.0)))
    if distribution == "two-point":
        return np.asarray(np.where(rng.random(count) < 0.5, -strength, strength), np.float64)
    raise ValueError(f"distribution must be one of {DISTRIBUTIONS}")


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    _check(spec, p)
    n = graph.n_nodes
    if n < 2 or n > MAX_SPECIES:
        raise ValueError(f"{spec.id}: needs a network with at least two and at most {MAX_SPECIES} nodes "
                         "(one species per node)")
    if graph.weights is not None:
        raise ValueError(f"{spec.id}: link weights are not used (the strength of every link is drawn "
                         "at random); give a network without weights")
    pattern = interaction_pattern(graph)
    if pattern.nnz > MAX_INTERACTIONS:
        raise ValueError(f"{spec.id}: at most {MAX_INTERACTIONS} interactions (links, an undirected one "
                         f"counting twice); this network has {pattern.nnz}")
    if pattern.diagonal().any():
        raise ValueError(f"{spec.id}: a link from a node to itself is not allowed (the effect of a "
                         "species on itself is fixed at -1)")
    return {"n": n, "pattern": pattern, "strength": float(p["strength"]),
            "distribution": str(p["distribution"]), "connectance": pattern.nnz / (n * (n - 1))}


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Draw the strengths of the links, then the initial disturbances."""
    rng = generator(seed)
    n, pattern = shared["n"], shared["pattern"]
    drawn = draw_strengths(rng, pattern.nnz, shared["strength"], shared["distribution"])
    interactions = sparse.csr_array((drawn, pattern.indices, pattern.indptr), shape=(n, n))
    matrix = sparse.csr_array(interactions - sparse.eye_array(n, format="csr"))
    if init.mode == "values":
        v = init.values
        if v is None or len(v) != n or not np.all(np.isfinite(v)) or not np.any(v):
            raise ValueError(f"initial values: the disturbance of every species, one number per node "
                             f"({n}), not all of them zero (with all at zero the community sits at "
                             "its equilibrium and nothing moves)")
        y = np.asarray(v, np.float64).copy()
    elif init.mode == "random":
        y = rng.standard_normal(n)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    length = float(np.linalg.norm(y))
    if not 0.0 < length < DIVERGED:
        raise ValueError(f"initial values: the length of the vector of disturbances must be above 0 "
                         f"and below {DIVERGED:g}")
    # no solution of dx/dt = A x changes its length faster than the largest singular
    # value of A, which the geometric mean of these two norms bounds
    bound = math.sqrt(float(sparse_norm(matrix, 1)) * float(sparse_norm(matrix, np.inf)))
    ctx = {**shared, "matrix": matrix, "drawn": drawn, "bound": bound, "unit": y / length, "log": math.log(length),
           "pieces": 0}
    return ctx, y


def _rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 1 of the source."""
    return np.asarray(c["matrix"] @ y)


def _advance(y: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    """Integrate from t0 to t1 in pieces, each from a vector of length 1."""
    pieces = max(1, math.ceil((t1 - t0) * c["bound"] / _PIECE))
    edges = np.linspace(t0, t1, pieces + 1)
    unit, log = c["unit"], c["log"]
    for a, b in pairwise(edges):
        if c["pieces"] >= MAX_PIECES:
            c["ended"], c["ended_at"] = "size-limit", float(a)
            break
        sol = solve_ivp(_rhs, (float(a), float(b)), unit, method="DOP853", rtol=RTOL, atol=ATOL, args=(c,))
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        unit = sol.y[:, -1]
        length = float(np.linalg.norm(unit))
        unit, log = unit / length, log + math.log(length)
        c["pieces"] += 1
        if log >= math.log(DIVERGED):
            c["ended"], c["ended_at"] = "size-limit", float(b)
            break
    c["unit"], c["log"] = unit, log
    return np.asarray(unit * math.exp(log))


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    return [math.exp(c["log"]), c["log"]]


def leading_eigenvalue(matrix: Any) -> float:
    """The largest real part of the eigenvalues of a matrix (dense or sparse).
    The system dx/dt = A x is stable when it is negative (the source, below Eq. 2)."""
    dense = np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix, np.float64)
    return float(np.linalg.eigvals(dense).real.max())


def _summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    n, strength, connectance = c["n"], c["strength"], c["connectance"]
    out: dict[str, Any] = {"n_species": n, "n_interactions": int(c["pattern"].nnz),
                           "connectance": connectance,
                           "complexity": strength * math.sqrt(n * connectance)}
    # rate of change of the logarithm of the length over the second half of the record
    k = (arr.shape[0] - 1) // 2
    if times[-1] > times[k]:
        out["late_growth_rate"] = float((arr[-1, 1] - arr[k, 1]) / (times[-1] - times[k]))
    if n <= MAX_EIGEN_SPECIES:
        if "leading" not in c:
            c["leading"] = leading_eigenvalue(c["matrix"])
        out["leading_eigenvalue"] = c["leading"]
        out["stable"] = float(c["leading"] < 0)
    return out


def _node(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    pattern = c["pattern"]
    return {"disturbance": np.asarray(y, np.float64),
            "affected_by": np.diff(pattern.indptr).astype(np.int64),
            "affects": np.bincount(pattern.indices, minlength=c["n"]).astype(np.int64)}


def _events(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    """The drawn interactions: species ``source`` affects species ``affected``
    with the strength b = ``strength`` (the diagonal, -1, is not listed).
    Nothing is listed for a community of more than :data:`MAX_LISTED` interactions."""
    pattern = c["pattern"]
    if pattern.nnz > MAX_LISTED:
        return {}
    affected = np.repeat(np.arange(c["n"], dtype=np.int64), np.diff(pattern.indptr))
    return {"affected": affected, "source": pattern.indices.astype(np.int64), "strength": c["drawn"].copy()}


SYSTEMS["random-community"] = OdeSystem(
    "static", _rhs, ("length", "log_length"), _series, _begin, _prepare, summary=_summary, node=_node,
    events=_events, advance=_advance, check=_check, directed=True)

__all__ = ["DISTRIBUTIONS", "DIVERGED", "MAX_EIGEN_SPECIES", "MAX_INTERACTIONS", "MAX_LISTED", "MAX_PIECES",
           "MAX_SPECIES", "draw_strengths", "interaction_pattern", "leading_eigenvalue"]
