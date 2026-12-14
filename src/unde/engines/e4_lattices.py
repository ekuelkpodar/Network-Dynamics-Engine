"""Two morphogens that react inside cells and diffuse between neighbouring
cells, for engine E4.

``morphogens``  every node of a static, undirected graph is a cell holding the
concentrations X and Y of two substances (Turing 1952, Sec. 3 and Eq. 6.1),

    dX_i/dt = f(X_i, Y_i) + mu sum_j A_ij (X_j - X_i),
    dY_i/dt = g(X_i, Y_i) + nu sum_j A_ij (Y_j - Y_i).

On a ring the sums are X_(i+1) - 2 X_i + X_(i-1), which is the source's Eq. 6.1.
An edge weight multiplies both diffusion constants on that edge (the source
lets the diffusibility between each two adjacent cells be given, Sec. 1).

The reaction rates f and g are those of one of three systems of the source
(:func:`unde.analytic_lattices.turing_reaction_rates`).  A concentration
cannot become negative.  The source states the rule with each system: a
substance that has run out in a cell is 'destroyed only at the rate at which
it is reaching that cell by diffusion' (Sec. 4), so its rate of change, if
negative at concentration zero, is set to zero.  In the first example of
Sec. 10 the reaction that then runs short is the conversion of Y into X, so
what Y is spared, X does not receive: the shortfall is taken off dX/dt.

The right-hand side therefore switches where a concentration reaches zero.
The system drives the solver (DOP853, the engine's tolerances) itself: it
restarts it at the two times where the ramp of the evocator parameter gamma
turns, sets concentrations that the solver left a rounding error below zero
back to zero after every recorded interval, counts cell updates, and ends the
run with the reason ``size-limit`` when their ceiling is reached or when a
concentration exceeds ``MAX_CONCENTRATION`` (the linear system grows without
bound when the homogeneous state is unstable).
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import DOP853

from ..analytic_lattices import turing_gamma, turing_homogeneous_state, turing_reaction_rates
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import ATOL, RTOL, SYSTEMS, OdeSystem, Vec
from .stepped import generator

#: ceiling on the cell updates of one run (evaluations of the right-hand side
#: times the number of cells; the default run on a ring of 20 cells for 400
#: time units needs about 1e5)
MAX_WORK = 2_000_000_000
#: a concentration above this ends the run (the equilibrium values are of order 1)
MAX_CONCENTRATION = 1e9


def _check(spec: ModelSpec, p: dict[str, Any]) -> None:
    """Parameter values that are wrong on any network."""
    if float(p["gamma_rate"]) > 0 and p["reactions"] == "example-1":
        if float(p["gamma_peak"]) < float(p["gamma_start"]):
            raise ValueError(f"{spec.id}: gamma rises first, so gamma_peak must not be below gamma_start")
        if float(p["gamma_peak"]) < float(p["gamma"]):
            raise ValueError(f"{spec.id}: gamma then falls to its final value, so gamma_peak must not "
                             "be below gamma")
    try:
        turing_homogeneous_state(p["reactions"], gamma=_gamma_at(0.0, p), beta=float(p["beta"]),
                                 h=float(p["h"]), k=float(p["k"]))
    except ValueError as err:
        raise ValueError(f"{spec.id}: {err}") from None


def _gamma_at(t: float, p: dict[str, Any]) -> float:
    return turing_gamma(t, float(p["gamma"]), float(p["gamma_start"]), float(p["gamma_peak"]),
                        float(p["gamma_rate"]))


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    _check(spec, p)
    n = graph.n_nodes
    if n < 2:
        raise ValueError(f"{spec.id}: needs a network with at least two cells")
    if graph.directed:
        raise ValueError(f"{spec.id}: diffusion between two cells goes both ways; the network must be undirected")
    adjacency = graph.to_scipy().tocsr()
    if adjacency.nnz and float(adjacency.data.min()) < 0:
        raise ValueError(f"{spec.id}: edge weights multiply the diffusion constants and must not be negative")
    rate = float(p["gamma_rate"]) if p["reactions"] == "example-1" else 0.0
    turns: tuple[float, ...] = ()
    if rate > 0:
        t_peak = (float(p["gamma_peak"]) - float(p["gamma_start"])) / rate
        turns = (t_peak, t_peak + (float(p["gamma_peak"]) - float(p["gamma"])) / rate)
    return {"n": n, "adjacency": adjacency, "degree": np.asarray(adjacency.sum(axis=1)).ravel(),
            "reactions": p["reactions"], "mu": float(p["mu"]), "nu": float(p["nu"]),
            "ramp": (float(p["gamma"]), float(p["gamma_start"]), float(p["gamma_peak"]), rate),
            "turns": turns, "disturbance": float(p["disturbance"]),
            "rates": {"beta": float(p["beta"]), "a": float(p["a"]), "b": float(p["b"]),
                      "c": float(p["c"]), "d": float(p["d"]), "h": float(p["h"]), "k": float(p["k"])}}


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Given concentrations, or the homogeneous state with every concentration
    displaced by an independent uniform amount of at most ``disturbance``."""
    n = shared["n"]
    ctx = {**shared, "work": 0, "now": 0.0}
    if init.mode == "values":
        if init.values is None or len(init.values) != 2 * n:
            raise ValueError(f"initial values: the {n} concentrations of X, then the {n} of Y")
        y = np.asarray(init.values, np.float64).copy()
        if np.any(y < 0):
            raise ValueError("initial concentrations must not be negative")
        return ctx, y
    if init.mode != "random":
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    rates = shared["rates"]
    h, k = turing_homogeneous_state(shared["reactions"], gamma=turing_gamma(0.0, *shared["ramp"]),
                                    beta=rates["beta"], h=rates["h"], k=rates["k"])
    y = np.concatenate([np.full(n, h), np.full(n, k)])
    y += shared["disturbance"] * generator(seed).uniform(-1.0, 1.0, 2 * n)
    return ctx, np.maximum(y, 0.0)


def _rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Reaction and diffusion, with the rule that keeps concentrations from going below zero."""
    n, adjacency, degree = c["n"], c["adjacency"], c["degree"]
    x, v = y[:n], y[n:]
    f, g = turing_reaction_rates(c["reactions"], x, v, gamma=turing_gamma(t, *c["ramp"]), **c["rates"])
    dx = f + c["mu"] * (adjacency @ x - degree * x)
    dv = g + c["nu"] * (adjacency @ v - degree * v)
    short = (v <= 0.0) & (dv < 0.0)
    if c["reactions"] == "example-1":
        # the conversion of Y into X is cut back by what Y lacks, so X gets that much less
        dx = np.where(short, dx + dv, dx)
    dv = np.where(short, 0.0, dv)
    dx = np.where((x <= 0.0) & (dx < 0.0), 0.0, dx)
    return np.concatenate([dx, dv])


def _advance(y: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    """Integrate from ``t0`` to ``t1``, restarting where the ramp of gamma turns."""
    n = c["n"]
    cuts = sorted(b for b in c["turns"] if t0 < b < t1)
    for a, b in pairwise([t0, *cuts, t1]):
        solver = DOP853(lambda t, state: _rhs(t, state, c), a, y, b, rtol=RTOL, atol=ATOL)
        done, status = 0, "running"
        while status == "running":
            message = solver.step()
            status = str(solver.status)  # 'running', 'finished' (the end reached) or 'failed'
            if status == "failed":
                raise RuntimeError(f"integration failed: {message}")
            c["work"] += (solver.nfev - done) * n
            done = solver.nfev
            size = float(np.abs(solver.y).max())
            if not size <= MAX_CONCENTRATION or (c["work"] >= MAX_WORK and status == "running"):
                c["ended"], c["ended_at"] = "size-limit", float(solver.t)
                c["now"] = float(solver.t)
                kept = np.nan_to_num(solver.y, nan=MAX_CONCENTRATION, posinf=MAX_CONCENTRATION)
                return np.asarray(np.maximum(kept, 0.0), np.float64)
        y = np.maximum(np.asarray(solver.y, np.float64), 0.0)
    c["now"] = t1
    return y


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    n = c["n"]
    x, v = y[:n], y[n:]
    rate = _rhs(c["now"], y, c)
    return [float(x.mean()), float(v.mean()), float(x.max() - x.min()), float(v.max() - v.min()),
            float(np.count_nonzero(v <= 0.0)), float(np.abs(rate).max()), turing_gamma(c["now"], *c["ramp"])]


def _summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    return {"largest_spread_Y": float(arr[:, 3].max()), "cell_updates": int(c["work"])}


def _node(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    return {"X": y[:n].copy(), "Y": y[n:].copy()}


SYSTEMS["morphogens"] = OdeSystem(
    "static", _rhs, ("mean_X", "mean_Y", "spread_X", "spread_Y", "empty_cells", "max_rate", "gamma"),
    _series, _begin, _prepare, summary=_summary, node=_node, advance=_advance, check=_check)
