"""Engine E7: line outages around a least-cost power dispatch.

Executes :class:`~unde.spec.DispatchCascadeRule` (Carreras, Lynch, Dobson,
Newman, Chaos 12, 985 (2002), Sec. II: the fast dynamics of the OPA blackout
model on a fixed network).

One round is: (1) a dispatch, a linear programme that chooses the generation
and the served load of every node at least cost, subject to the generator
limits, the demands, the DC power flow equations and the line limits; (2) the
flows on the lines for that dispatch; (3) a test of every overloaded line,
which goes out of service with a given probability.  The rounds repeat until
no line goes out.

The engine is a composition, as the other E7 engines are: its own outage rule
around two solvers.  The dispatch is solved by the HiGHS dual simplex method
(``scipy.optimize.linprog``); the line flows are then computed from the
dispatched injections by the DC power flow kernel of engine E13
(:func:`unde.engines.e13_network_solver.solve_potentials`), on the lines that
are still in service.

The optimum of the dispatch is in general not unique (when generation falls
short, any choice of the loads to shed costs the same), and the lines that
overload depend on which optimum is taken.  The source says the same of its
own simplex solver (end of its Sec. IV).  Here the optimum is the vertex that
the dual simplex method returns; the amount of load shed by one dispatch does
not depend on that choice, the outages that follow can.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components

from ..run.config import InitSpec, StopSpec
from ..spec import DispatchCascadeRule, ModelSpec
from ..substrates.static import StaticGraph
from .base import Compiled
from .e13_network_solver import edge_flows, edge_list, solve_potentials
from .stepped import SteppedEngine, SteppedState, generator

Arr = NDArray[np.float64]

#: relative slack of the comparisons with a line limit or a demand.  The
#: dispatch is solved to an absolute feasibility of about 1e-7, so a flow that
#: is mathematically at its limit can come back a little below it.
RTOL = 1e-6

GENERATOR, FULL, PART, DARK, PASSIVE = 0, 1, 2, 3, 4

#: Table I of the source: generator limit, load and line limits of its tree
#: networks.  ``TREE_LINE_LIMIT[k]`` is the limit of the lines that join
#: generation k of nodes to generation k + 1 (the table's column "n = k").
TREE_GENERATOR_LIMIT = 2623.9
TREE_LOAD = 74.0
TREE_LINE_LIMIT = (15620.0, 7748.7, 3812.9, 1844.9, 860.97, 368.99, 123.00)
#: the generators of the source's tree networks sit in this generation
TREE_GENERATOR_GENERATION = 3


def dispatch(n: int, eu: NDArray[np.int64], ev: NDArray[np.int64], susceptance: Arr, limit: Arr,
             in_service: NDArray[np.bool_], capacity: Arr, demand: Arr,
             price: float) -> tuple[Arr, Arr]:
    """Generation and served load of every node at least cost.

    Minimises ``sum(generation) + price * sum(demand - served)`` subject to
    ``0 <= generation <= capacity``, ``0 <= served <= demand``, the DC power
    flow equations ``generation_i - served_i = sum_k b_ik (theta_i - theta_k)``
    over the lines in service, and ``|b_ik (theta_i - theta_k)| <= limit`` on
    each of them.  The balance of total generation and total served load
    follows from the flow equations, separately in every connected part.
    Returns ``(generation, served)``; of several optima, the vertex found by
    the dual simplex method.
    """
    live = np.flatnonzero(in_service)
    u, v, b = eu[live], ev[live], susceptance[live]
    k = live.size
    nodes = np.arange(n)
    # unknowns: generation (n), served load (n), angle (n)
    balance = sp.csr_array(
        (np.concatenate([np.ones(n), -np.ones(n), -b, b, -b, b]),
         (np.concatenate([nodes, nodes, u, u, v, v]),
          np.concatenate([nodes, n + nodes, 2 * n + u, 2 * n + v, 2 * n + v, 2 * n + u]))),
        shape=(n, 3 * n))
    lines = np.arange(k)
    flow = sp.csr_array((np.concatenate([b, -b]), (np.concatenate([lines, lines]),
                                                  np.concatenate([2 * n + u, 2 * n + v]))),
                        shape=(k, 3 * n))
    cost = np.concatenate([np.ones(n), np.full(n, -float(price)), np.zeros(n)])
    bounds = np.concatenate([
        np.column_stack([np.zeros(n), capacity]),
        np.column_stack([np.zeros(n), demand]),
        np.column_stack([np.full(n, -np.inf), np.full(n, np.inf)]),
    ])
    solve: Any = linprog  # the type stubs do not list sparse constraint matrices
    res = solve(cost, A_ub=sp.vstack([flow, -flow]).tocsr() if k else None,
                b_ub=np.concatenate([limit[live], limit[live]]) if k else None,
                A_eq=balance, b_eq=np.zeros(n), bounds=bounds, method="highs-ds")
    if res.status != 0:  # cannot happen for valid data: zero generation and load is always feasible
        raise RuntimeError(f"the dispatch could not be solved: {res.message}")
    x = np.asarray(res.x, np.float64)
    return np.clip(x[:n], 0.0, capacity), np.clip(x[n:2 * n], 0.0, demand)


def line_flows(n: int, eu: NDArray[np.int64], ev: NDArray[np.int64], susceptance: Arr,
               in_service: NDArray[np.bool_], injection: Arr) -> Arr:
    """DC power flow on the lines in service for given node injections
    (the source's Eq. 1), by the kernel of engine E13.  The lowest-numbered
    node of every connected part is the reference; lines out of service carry
    nothing."""
    b = np.where(in_service, susceptance, 0.0)
    adj = sp.coo_array((b[in_service], (eu[in_service], ev[in_service])), shape=(n, n))
    n_parts, label = connected_components(adj, directed=False)
    reference = np.full(n_parts, n, np.int64)
    np.minimum.at(reference, label, np.arange(n, dtype=np.int64))
    theta = solve_potentials(n, eu, ev, b, injection, reference, np.zeros(n_parts), method="direct")
    return edge_flows(eu, ev, b, theta)


def tree_case(generations: int) -> tuple[StaticGraph, dict[str, Any]]:
    """A tree network of the source with its data (Fig. 1 and Table I).

    Node 0 is the centre and has three neighbours; every other node that is
    not in the last generation has two neighbours further out, so the network
    has 3 * 2**generations - 2 nodes (46, 94, 190, 382 for 4 to 7
    generations, the sizes the source uses).  The twelve nodes of generation 3
    are generators; all others are loads.  Returns the network and the
    parameters ``capacity``, ``demand``, ``limit`` and ``level`` of Table I:
    generator limit 2623.9, load 74 at every load node, and line limits by
    generation.
    """
    if not 4 <= generations <= len(TREE_LINE_LIMIT):
        raise ValueError(f"the source's table covers 4 to {len(TREE_LINE_LIMIT)} generations")
    parent, shell = [0], [0]
    frontier = [0]
    for k in range(1, generations + 1):
        grown = []
        for node in frontier:
            for _ in range(3 if k == 1 else 2):
                grown.append(len(parent))
                parent.append(node)
                shell.append(k)
        frontier = grown
    n = len(parent)
    graph = StaticGraph.from_edges(n, parent[1:], list(range(1, n)))
    generation = np.asarray(shell)
    is_generator = generation == TREE_GENERATOR_GENERATION
    capacity = np.where(is_generator, TREE_GENERATOR_LIMIT, 0.0)
    demand = np.where(is_generator, 0.0, TREE_LOAD)
    _eu, ev, _w = edge_list(graph)  # the outer end of every line is its higher-numbered node
    limit = np.asarray(TREE_LINE_LIMIT)[generation[ev] - 1]
    return graph, {"capacity": capacity.tolist(), "demand": demand.tolist(), "limit": limit.tolist(),
                   "level": float(demand.sum() / capacity.sum())}


class DispatchCascadeEngine(SteppedEngine):
    """Engine E7 for :class:`~unde.spec.DispatchCascadeRule` (see the module docstring)."""

    code = "E7"
    #: a run ends by itself after at most one round per line and one more
    default_max_steps = 1_000_000
    time_label = "Round"
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DispatchCascadeRule)
        if not 0.0 <= float(params[rule.outage]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.outage} is a probability, between 0 and 1")
        if not 1.0 <= float(params[rule.spread]) <= 2.0:
            raise ValueError(f"{spec.id}: {rule.spread} must lie between 1 (no fluctuation) and 2")
        if not 0.0 <= float(params[rule.margin]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.margin} must be at least 0 and below 1")
        if not float(params[rule.level]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.level} must be greater than 0")
        if not float(params[rule.price]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.price} must be greater than 0")
        for name in (rule.capacity, rule.demand):
            values = np.asarray(params[name], np.float64)
            if np.any(values < 0) or not values.sum() > 0:
                raise ValueError(f"{spec.id}: {name} must not be negative and not all zero")
        if np.any(np.asarray(params[rule.limit], np.float64) <= 0):
            raise ValueError(f"{spec.id}: {rule.limit} must be greater than 0 on every line")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DispatchCascadeRule)
        n = graph.n_nodes
        eu, ev, b = edge_list(graph)
        m = eu.size
        if m == 0:
            raise ValueError(f"{spec.id}: needs a network with at least one line")
        if np.any(b <= 0) or not np.all(np.isfinite(b)):
            raise ValueError(f"{spec.id}: line susceptances (link weights) must be positive")
        capacity = np.asarray(params[rule.capacity], np.float64)
        share = np.asarray(params[rule.demand], np.float64)
        for name, values in ((rule.capacity, capacity), (rule.demand, share)):
            if values.shape != (n,):
                raise ValueError(f"{spec.id}: {name} must list one value per node ({n}), "
                                 f"got {values.size}")
        limit = np.asarray(params[rule.limit], np.float64)
        if limit.size == 1:
            limit = np.full(m, float(limit[0]))
        if limit.shape != (m,):
            raise ValueError(f"{spec.id}: {rule.limit} must list one value per line ({m}), in the "
                             "order of the line list (lower node number first, sorted by both "
                             f"ends), or a single value for all lines; got {limit.size}")
        total_capacity = float(capacity.sum())
        level = float(params[rule.level])
        return {"eu": eu, "ev": ev, "b": b, "limit": limit, "capacity": capacity,
                "base_demand": level * total_capacity * share / share.sum(),
                "total_capacity": total_capacity, "outage": float(params[rule.outage]),
                "spread": float(params[rule.spread]), "margin": float(params[rule.margin]),
                "price": float(params[rule.price])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("generator", "load served in full", "load served in part", "load not served",
                "no load, no generator")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("lines out", "load shed", "overloaded lines", "largest loading")

    # ---- a run -----------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        cd = state.compiled.data
        rng = generator(state.seed)
        demand = cd["base_demand"]
        if cd["spread"] > 1.0:
            demand = demand * rng.uniform(2.0 - cd["spread"], cd["spread"], demand.size)
        m = cd["eu"].size
        state.data.update(rng=rng, demand=demand, total_demand=float(demand.sum()),
                          in_service=np.ones(m, np.bool_), out_round=np.full(m, -1, np.int64),
                          rounds=0)
        self._solve(state)
        state.data.update(shed_first=state.data["shed"])

    def _solve(self, state: SteppedState) -> None:
        """Dispatch on the lines in service, the flows, the overloaded lines, the node states."""
        c, d = state.compiled, state.data
        cd = c.data
        n = c.graph.n_nodes
        demand, live = d["demand"], d["in_service"]
        gen, served = dispatch(n, cd["eu"], cd["ev"], cd["b"], cd["limit"], live, cd["capacity"],
                               demand, cd["price"])
        flow = line_flows(n, cd["eu"], cd["ev"], cd["b"], live, gen - served)
        loading = np.abs(flow) / cd["limit"]
        over = live & (loading >= (1.0 - cd["margin"]) * (1.0 - RTOL))
        codes = np.full(n, PASSIVE, np.int8)
        codes[cd["capacity"] > 0] = GENERATOR
        has = demand > 0
        codes[has] = PART
        codes[has & (served >= demand * (1.0 - RTOL))] = FULL
        codes[has & (served <= demand * RTOL)] = DARK
        state.codes = codes
        d.update(generation=gen, served=served, flow=flow, loading=loading, overloaded=over,
                 shed=max(0.0, 1.0 - float(served.sum()) / d["total_demand"]))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(np.count_nonzero(~d["in_service"])), float(d["shed"]),
                float(np.count_nonzero(d["overloaded"])), float(d["loading"].max(initial=0.0))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        cd, d = state.compiled.data, state.data
        state.time = float(state.step + 1)
        over = d["overloaded"]
        out = over & (d["rng"].random(over.size) < cd["outage"])
        if not out.any():
            return "absorbed"
        d["in_service"] &= ~out
        d["out_round"][out] = state.step + 1
        d["rounds"] += 1
        self._solve(state)
        return None

    # ---- output ----------------------------------------------------------
    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled, state.data
        cd = c.data
        served = float(d["served"].sum())
        return {"n_nodes": c.graph.n_nodes, "n_lines": int(cd["eu"].size),
                "load_shed": float(d["shed"]),
                "load_shed_before_outages": float(d["shed_first"]),
                "lines_out": int(np.count_nonzero(~d["in_service"])),
                "outage_rounds": int(d["rounds"]),
                "power_demand": float(d["total_demand"]),
                "power_served": served,
                "generation_limit": float(cd["total_capacity"]),
                "demand_over_generation_limit": float(d["total_demand"] / cd["total_capacity"]),
                "overloaded_lines": int(np.count_nonzero(d["overloaded"])),
                "largest_loading": float(d["loading"].max(initial=0.0))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "demand": d["demand"].copy(),
                "served": d["served"].copy(), "generation": d["generation"].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        cd, d = state.compiled.data, state.data
        return {"line_from": cd["eu"], "line_to": cd["ev"], "line_limit": cd["limit"],
                "line_flow": d["flow"].copy(), "line_loading": d["loading"].copy(),
                "line_out_round": d["out_round"].copy()}
