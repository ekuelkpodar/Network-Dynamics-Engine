"""A differential-equation system of engine E4 on a network: lateral
inhibition with feedback between neighbouring cells (Delta-Notch signalling).

``lateral-inhibition``  every node is a cell with a level of Notch activity n
and of Delta activity d (Collier, Monk, Maini, Lewis 1996, Eq. 2, in the
source's dimensionless form):

    dn_i/dt = f(<d>_i) - n_i,
    dd_i/dt = v (g(n_i) - d_i),

where <d>_i is the mean of d over the cells in contact with cell i, and
(their Eq. 4)

    f(x) = x^k / (a + x^k),      g(x) = 1 / (1 + b x^h).

f increases (Delta in the neighbours activates Notch), g decreases (Notch
activity suppresses the cell's own Delta).  The mean is the sum over the
neighbours divided by the number of contacts of a cell: its number of
neighbours, or a fixed number r for every cell.  With a fixed r a cell with
fewer than r neighbours borders on cells without Delta, which is the source's
boundary condition "zero Delta activity on the boundary".

The system is registered in :data:`unde.engines.e4_ode.SYSTEMS`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec
from .stepped import generator


def notch_production(x: Vec, a: float, k: float) -> Vec:
    """f(x) = x^k / (a + x^k): Notch activity produced at mean neighbouring Delta x."""
    xk = np.power(x, k)
    return np.asarray(xk / (a + xk))


def delta_production(x: Vec, b: float, h: float) -> Vec:
    """g(x) = 1 / (1 + b x^h): Delta activity produced at Notch activity x."""
    return np.asarray(1.0 / (1.0 + b * np.power(x, h)))


def homogeneous_state(a: float, b: float, k: float, h: float) -> tuple[float, float]:
    """The state in which all cells are alike: (x0, g(x0)) with x0 = f(g(x0)).

    f(g(x)) decreases from f(1) at x = 0, so x - f(g(x)) has exactly one root
    in [0, f(1)] (the source's Appendix A).
    """
    def gap(x: float) -> float:
        return x - float(notch_production(delta_production(np.array(x), b, h), a, k))

    top = float(notch_production(np.array(1.0), a, k))
    x0 = float(brentq(gap, 0.0, top, xtol=1e-15, rtol=1e-14))
    return x0, float(delta_production(np.array(x0), b, h))


def _check(spec: ModelSpec, p: dict[str, Any]) -> None:
    contacts = float(p["contacts"])
    if contacts != int(contacts):
        raise ValueError(f"{spec.id}: contacts must be a whole number (0: each cell's own number of neighbours)")
    if float(p["start_low"]) > float(p["start_high"]):
        raise ValueError(f"{spec.id}: start_low must not be greater than start_high")
    if not (float(p["a"]) > 0 and float(p["v"]) > 0):
        raise ValueError(f"{spec.id}: a and v must be greater than 0")


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    _check(spec, p)
    n = graph.n_nodes
    if n < 2:
        raise ValueError(f"{spec.id}: needs a network with at least two nodes")
    if graph.weights is not None:
        raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
    adjacency = graph.to_scipy().tocsr()
    if adjacency.diagonal().any():
        raise ValueError(f"{spec.id}: the network must not have links from a node to itself")
    degree = np.asarray(graph.out_degree, np.float64)
    contacts = float(p["contacts"])
    if contacts == 0:
        if degree.min() == 0:
            raise ValueError(f"{spec.id}: a cell without neighbours has no mean over its neighbours; "
                             "remove it or give the number of contacts per cell")
        divisor = degree
    else:
        if degree.max() > contacts:
            raise ValueError(f"{spec.id}: a cell has {int(degree.max())} neighbours, more than the "
                             f"{int(contacts)} contacts per cell")
        divisor = np.full(n, contacts)
    low, high = float(p["start_low"]), float(p["start_high"])
    a, b, k, h = float(p["a"]), float(p["b"]), float(p["k"]), float(p["h"])
    x0, d0 = homogeneous_state(a, b, k, h)
    row, col = adjacency.nonzero()
    return {"n": n, "adjacency": adjacency, "divisor": divisor, "a": a, "b": b, "k": k, "h": h,
            "v": float(p["v"]), "low": low, "high": high, "x0": x0, "d0": d0,
            "row": row[row < col], "col": col[row < col]}


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Notch then Delta.  Explicit values win; otherwise every level is drawn
    uniformly between ``start_low`` and ``start_high``."""
    n = shared["n"]
    if init.mode == "values":
        if init.values is None or len(init.values) != 2 * n:
            raise ValueError(f"initial values: the Notch level of every cell followed by the "
                             f"Delta level of every cell ({2 * n} numbers)")
        y = np.asarray(init.values, np.float64).copy()
        if np.any(y < 0):
            raise ValueError("initial levels must not be negative")
    elif init.mode == "random":
        y = generator(seed).uniform(shared["low"], shared["high"], 2 * n)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return shared, y


def _rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    n = c["n"]
    # the solver's trial points may dip a rounding error below zero
    notch, delta = np.maximum(y[:n], 0.0), np.maximum(y[n:], 0.0)
    around = (c["adjacency"] @ delta) / c["divisor"]
    return np.concatenate([notch_production(around, c["a"], c["k"]) - y[:n],
                           c["v"] * (delta_production(notch, c["b"], c["h"]) - y[n:])])


def _low(y: Vec, c: dict[str, Any]) -> NDArray[np.bool_]:
    """Cells whose Notch activity is below the level of the homogeneous state."""
    return np.asarray(y[:c["n"]] < c["x0"], np.bool_)


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    n = c["n"]
    notch = y[:n]
    low = _low(y, c)
    return [float(notch.mean()), float(y[n:].mean()), float(notch.max() - notch.min()),
            float(np.count_nonzero(low)), float(np.count_nonzero(low[c["row"]] & low[c["col"]]))]


def _summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    low = float(arr[-1, 3])
    # how far the recorded levels still moved over the last tenth of the run
    back = min(arr.shape[0] - 1, max(1, arr.shape[0] // 10))
    return {"homogeneous_notch": c["x0"], "homogeneous_delta": c["d0"],
            "low_notch_share": low / c["n"],
            "late_change": float(np.abs(arr[-1, :3] - arr[-1 - back, :3]).max())}


def _node(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    low = _low(y, c)
    # for every cell: how many of its neighbours are, like itself, low in Notch
    alike = np.where(low, c["adjacency"] @ low.astype(np.float64), 0.0).astype(np.int64)
    return {"notch": y[:n].copy(), "delta": y[n:].copy(), "low_notch": low.astype(np.int8),
            "low_notch_neighbours_of_low_notch_cell": alike}


SYSTEMS["lateral-inhibition"] = OdeSystem(
    "static", _rhs, ("mean_notch", "mean_delta", "notch_range", "low_notch_cells",
                     "adjacent_low_notch_pairs"), _series, _begin,
    _prepare, summary=_summary, node=_node, check=_check)
