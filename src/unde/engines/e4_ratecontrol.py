"""Two systems of engine E4: rate control by congestion prices (Kelly, Maulloo
and Tan 1998).

A network of resources (links, switches) carries routes; a route is a set of
resources and belongs to one user, who is willing to pay w_r per unit time.
The input network has a node for every resource and for every route and a link
from a route to each resource it uses (:func:`unde.analytic_markets2.rate_control_incidence`
finds the two sides).

``rate-control-primal`` (Eqs. 5-6): the rates x_r change gradually,

    dx_r/dt = kappa (w_r - x_r sum_{j in r} mu_j),   mu_j = p_j(sum_{s: j in s} x_s),

a steady increase in proportion to w_r and a decrease in proportion to the
congestion signals received; p_j is the price of resource j as a function of
its load.

``rate-control-dual`` (Eqs. 9-10): the prices mu_j change gradually,

    dmu_j/dt = kappa (sum_{r: j in r} x_r - q_j(mu_j)),   x_r = w_r / sum_{k in r} mu_k,

q_j(eta) being the flow through resource j that goes with the price eta.

Both are deterministic.  The state integrated is the vector of rates (one per
route node, in node order) or of prices (one per resource node).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_markets2 import (
    rate_control_incidence,
    rate_control_penalty,
    rate_control_price,
    rate_control_supply,
)
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec

Arr = NDArray[np.float64]


def _check(spec: ModelSpec, p: dict[str, Any]) -> None:
    for name in ("threshold", "resources"):
        if float(p[name]) != int(p[name]):
            raise ValueError(f"{spec.id}: {name} must be a whole number")
    if float(p["gain"]) <= 0 or float(p["slot"]) <= 0 or float(p["epsilon"]) <= 0:
        raise ValueError(f"{spec.id}: gain, slot and epsilon must be positive")
    if float(p["start"]) <= 0:
        raise ValueError(f"{spec.id}: start must be positive (a rate or a price)")
    # a list has one entry per node and those of the other side are not used: checked on the network
    for name, what in (("willingness", "willingness to pay"), ("capacity", "capacity")):
        value = np.asarray(p[name], np.float64)
        if value.ndim == 0 and value <= 0:
            raise ValueError(f"{spec.id}: the {what} must be positive")


def _per_node(spec: ModelSpec, value: Any, name: str, n: int, nodes: NDArray[np.int64]) -> Arr:
    """A parameter given as one number or as one number per node, for ``nodes``."""
    arr = np.asarray(value, np.float64)
    if arr.ndim == 0:
        return np.full(nodes.size, float(arr))
    if arr.size != n:
        raise ValueError(f"{spec.id}: {name} needs one value per node ({n}), got {arr.size}")
    return np.asarray(arr[nodes])


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    _check(spec, p)
    try:
        a, res, routes = rate_control_incidence(graph, int(p["resources"]))
    except ValueError as exc:
        raise ValueError(f"{spec.id}: {exc}") from None
    n = int(graph.n_nodes)
    w = _per_node(spec, p["willingness"], "willingness", n, routes)
    cap = _per_node(spec, p["capacity"], "capacity", n, res)
    if np.any(w <= 0) or np.any(cap <= 0):
        raise ValueError(f"{spec.id}: willingness (of routes) and capacity (of resources) must be positive")
    return {"a": a, "at": a.T.tocsr(), "res": res, "routes": routes, "n": n, "w": w,
            "kappa": float(p["gain"]), "start": float(p["start"]),
            "through": np.asarray(a.sum(axis=1)).ravel(),
            "price": {"kind": str(p["price"]), "threshold": int(p["threshold"]), "slot": float(p["slot"]),
                      "capacity": cap, "epsilon": float(p["epsilon"])},
            "supply": {"kind": str(p["supply"]), "sensitivity": float(p["sensitivity"]),
                       "capacity": cap, "epsilon": float(p["epsilon"])}}


def _start(shared: dict[str, Any], init: InitSpec, size: int, what: str) -> Vec:
    if init.mode == "values":
        if init.values is None or len(init.values) != size:
            raise ValueError(f"initial values need one positive number per {what} ({size}), in node order")
        y = np.asarray(init.values, np.float64)
        if np.any(y <= 0):
            raise ValueError(f"initial values must be positive (one per {what})")
        return y
    if init.mode != "random":  # 'random' is the mode of a run that says nothing about its start
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return np.full(size, shared["start"])


# ------------------------------------------------------------------ primal
def _primal_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    return shared, _start(shared, init, shared["routes"].size, "route")


def primal_rhs(t: float, x: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 5 with the prices of Eq. 6."""
    mu = rate_control_price(c["a"] @ x, **c["price"])
    return np.asarray(c["kappa"] * (c["w"] - x * (c["at"] @ mu)))


def primal_objective(x: Vec, c: dict[str, Any]) -> float:
    """Eq. 7: sum_r w_r log x_r - sum_j integral_0^load_j p_j(y) dy."""
    cost = rate_control_penalty(c["a"] @ x, **c["price"])
    return float(c["w"] @ np.log(x) - cost.sum())


def _primal_series(x: Vec, c: dict[str, Any]) -> list[float]:
    mu = rate_control_price(c["a"] @ x, **c["price"])
    charge = x * (c["at"] @ mu)
    return [float(x.sum()), float(x.min()), float(x.max()), float(mu.max()), primal_objective(x, c),
            float(np.max(np.abs(c["w"] - charge) / c["w"]))]


def _primal_node(x: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    load = c["a"] @ x
    mu = rate_control_price(load, **c["price"])
    return _node(c, x, mu, load)


def _node(c: dict[str, Any], x: Vec, mu: Arr, load: Arr) -> dict[str, NDArray[Any]]:
    rate, price, flow, pays = (np.full(c["n"], np.nan) for _ in range(4))
    rate[c["routes"]] = x
    pays[c["routes"]] = x * (c["at"] @ mu)
    price[c["res"]] = mu
    flow[c["res"]] = load
    is_resource = np.zeros(c["n"], np.int8)
    is_resource[c["res"]] = 1
    return {"is_resource": is_resource, "rate": rate, "charge_per_unit_time": pays,
            "shadow_price": price, "load": flow}


# -------------------------------------------------------------------- dual
def _dual_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    return shared, _start(shared, init, shared["res"].size, "resource")


def _dual_rates(mu: Vec, c: dict[str, Any]) -> Arr:
    """Eq. 10."""
    total = c["at"] @ mu
    if np.any(total <= 0):
        raise ValueError("the prices along a route have fallen to zero or below, where the rate of "
                         "Eq. 10 is not defined: start from higher prices or use a smaller gain")
    return np.asarray(c["w"] / total)


def dual_rhs(t: float, mu: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 9 with the rates of Eq. 10."""
    return np.asarray(c["kappa"] * (c["a"] @ _dual_rates(mu, c)
                                    - rate_control_supply(mu, c["through"], **c["supply"])))


def dual_objective(mu: Vec, c: dict[str, Any]) -> float:
    """Eq. 11: sum_r w_r log(sum_{j in r} mu_j) - sum_j integral_0^mu_j q_j(eta) d eta."""
    held = rate_control_supply(mu, c["through"], what="integral", **c["supply"])
    return float(c["w"] @ np.log(c["at"] @ mu) - held.sum())


def _dual_series(mu: Vec, c: dict[str, Any]) -> list[float]:
    x = _dual_rates(mu, c)
    load = c["a"] @ x
    excess = load - rate_control_supply(mu, c["through"], **c["supply"])
    return [float(x.sum()), float(x.min()), float(x.max()), float(mu.max()), dual_objective(mu, c),
            float(np.max(np.abs(excess) / np.maximum(load, 1e-300)))]


def _dual_node(mu: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    x = _dual_rates(mu, c)
    return _node(c, x, mu, c["a"] @ x)


def _summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    return {"n_routes": int(c["routes"].size), "n_resources": int(c["res"].size),
            "objective_gain": float(arr[-1, 4] - arr[0, 4]),
            "objective_never_fell": int(bool(np.all(np.diff(arr[:, 4]) >= -1e-9 * np.abs(arr[:-1, 4]) - 1e-12)))}


_SERIES = ("total_rate", "lowest_rate", "highest_rate", "highest_price", "objective")
SYSTEMS["rate-control-primal"] = OdeSystem(
    "static", primal_rhs, (*_SERIES, "charge_gap"), _primal_series,
    _primal_begin, _prepare, summary=_summary, node=_primal_node, method="LSODA", check=_check)
SYSTEMS["rate-control-dual"] = OdeSystem(
    "static", dual_rhs, (*_SERIES, "supply_gap"), _dual_series,
    _dual_begin, _prepare, summary=_summary, node=_dual_node, method="LSODA", check=_check)
