"""Engine E13 for a flow network whose conductances adapt to the flow they carry.

Executes :class:`~unde.spec.AdaptiveFlowRule` (Tero, Kobayashi, Nakagaki 2007:
the tube network of the slime mould *Physarum*).  Every edge is a tube with a
fixed length L and a conductivity D that changes.  One unit of flux enters at
the source node and leaves at the sink node.  At every moment the node
pressures p solve the network Poisson equation (their Eq. 6)

    sum over neighbours i of  (D_ij / L_ij) (p_j - p_i)  =  +1 at the source,
                                                            -1 at the sink,
                                                             0 elsewhere,

with p = 0 at the sink: one sparse linear solve of the kind engine E13 is
built around (:func:`unde.engines.e13_network_solver.solve_potentials`), here
with the matrix laid out once per run and only its entries renewed at every
step (:class:`PressurePlan`).  The flux through a
tube is Q_ij = (D_ij / L_ij) (p_i - p_j), and the conductivities follow the
adaptation equation (their Eq. 5, dimensionless)

    dD_ij/dt = f(|Q_ij|) - D_ij,

with f(Q) = Q^mu ("Type I") or f(Q) = (1 + a) Q^mu / (1 + a Q^mu) ("Type
II").  One step of the engine is one step of the source's semi-implicit
scheme,

    (D(n+1) - D(n)) / dt = f(|Q(n)|) - D(n+1),

that is D(n+1) = (D(n) + dt f(|Q(n)|)) / (1 + dt).

The work per step is one sparse linear solve whatever the state, so a step
limit bounds the time of a run.  The equations have no end of their own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu

from ..run.config import InitSpec, StopSpec
from ..spec import AdaptiveFlowRule, ModelSpec
from .base import Compiled, check_nodes
from .e13_network_solver import edge_list
from .stepped import SteppedEngine, SteppedState, generator

Arr = NDArray[np.float64]

#: a tube whose conductance D / L is below this share of the largest one enters
#: the pressure equations with exactly this share and carries no flux.  Its true
#: flux would be of that relative size at most, far below what the arithmetic
#: resolves; without the floor, conductances near the smallest representable
#: number (reached by a dead end after about 700 time units) and conductances
#: of exactly 0 would make the equations singular
NEGLIGIBLE = 1e-200
#: node states shown by an interface
SOURCE, SINK, ON_TUBE, OFF = 0, 1, 2, 3


def flux_response(q: Arr, response: str, mu: float, a: float) -> Arr:
    """f(Q) for non-negative Q: ``power`` Q^mu, ``saturating`` (1 + a) Q^mu / (1 + a Q^mu).

    Both are 0 at Q = 0 and 1 at Q = 1 (the source's dimensionless form).
    """
    qm = np.power(q, mu)
    if response == "power":
        return np.asarray(qm, np.float64)
    return np.asarray((1.0 + a) * qm / (1.0 + a * qm), np.float64)


@dataclass(frozen=True)
class PressurePlan:
    """The network Poisson equation (the source's Eq. 6) of one network with
    one source and one sink, set up once so that every step only fills in the
    conductances.

    The unknowns are the pressures of the nodes that the network joins to the
    sink, the sink itself excepted (its pressure is 0).  ``assemble`` maps the
    conductances of the tubes onto the stored entries of the matrix
    sum_k g_ik (p_i - p_k), which has the same sparsity pattern at every step.
    """

    n: int
    eu: NDArray[np.int64]
    ev: NDArray[np.int64]
    length: Arr
    source: int
    sink: int
    #: node numbers of the unknowns
    free: NDArray[np.int64]
    #: position of the source among the unknowns
    source_row: int
    #: (stored entries x tubes): entries = assemble @ conductances
    assemble: Any
    indices: NDArray[np.int32]
    indptr: NDArray[np.int32]


def pressure_plan(n: int, eu: NDArray[np.int64], ev: NDArray[np.int64], length: Arr,
                  source: int, sink: int) -> PressurePlan:
    """Set up the pressure equations; raises ``ValueError`` if the network does
    not join the source to the sink."""
    m = eu.size
    adjacency = sp.coo_array((np.ones(m), (eu, ev)), shape=(n, n))
    _, label = connected_components(adjacency, directed=False)
    if source == sink or label[source] != label[sink]:
        raise ValueError(f"the source (node {source}) and the sink (node {sink}) must be two nodes "
                         "that the network connects")
    is_free = label == label[sink]
    is_free[sink] = False
    free = np.flatnonzero(is_free)
    row_of = np.full(n, -1, np.int64)
    row_of[free] = np.arange(free.size)
    ru, rv = row_of[eu], row_of[ev]
    tube = np.arange(m)
    # a tube adds +g to the diagonal entry of each free end and -g to the two
    # entries that couple its ends when both are free
    both = (ru >= 0) & (rv >= 0)
    rows = np.concatenate([ru[ru >= 0], rv[rv >= 0], ru[both], rv[both]])
    cols = np.concatenate([ru[ru >= 0], rv[rv >= 0], rv[both], ru[both]])
    sign = np.concatenate([np.ones(np.count_nonzero(ru >= 0)), np.ones(np.count_nonzero(rv >= 0)),
                           -np.ones(2 * np.count_nonzero(both))])
    which = np.concatenate([tube[ru >= 0], tube[rv >= 0], tube[both], tube[both]])
    k = free.size
    # stored entries in column-major order; several tubes can feed one entry
    key, entry = np.unique(cols * k + rows, return_inverse=True)
    assemble = sp.coo_array((sign, (entry, which)), shape=(key.size, m)).tocsr()
    indptr = np.zeros(k + 1, np.int32)
    np.cumsum(np.bincount(key // k, minlength=k), out=indptr[1:])
    return PressurePlan(n, eu, ev, length, source, sink, free, int(row_of[source]), assemble,
                        (key % k).astype(np.int32), indptr)


def solve_pressures(plan: PressurePlan, conductivity: Arr) -> tuple[Arr, Arr]:
    """Node pressures (0 at the sink) and the flux from ``u`` to ``v`` on every
    tube, for one unit of flux from the source to the sink (Eqs. 1 and 6).

    A tube with a conductance below :data:`NEGLIGIBLE` times the largest
    carries no flux.  A node all of whose tubes are such, or that the network
    does not join to the sink, has no pressure (``nan``).
    """
    g = conductivity / plan.length
    floor = NEGLIGIBLE * float(g.max(initial=0.0))
    if not floor > 0.0:
        raise RuntimeError("no tube conducts: the flux cannot pass from the source to the sink")
    live = g > floor
    k = plan.free.size
    matrix = sp.csc_array((plan.assemble @ np.where(live, g, floor), plan.indices, plan.indptr), shape=(k, k))
    rhs = np.zeros(k)
    rhs[plan.source_row] = 1.0
    try:
        x = splu(matrix, permc_spec="MMD_AT_PLUS_A").solve(rhs)
    except RuntimeError as exc:  # the factorisation met a zero pivot
        raise RuntimeError("the pressure equations could not be solved: neighbouring tubes differ in "
                           "conductance by more than the precision of the arithmetic allows") from exc
    p = np.full(plan.n, np.nan)
    p[plan.free] = x
    p[plan.sink] = 0.0
    touched = np.zeros(plan.n, np.bool_)
    touched[plan.eu[live]] = True
    touched[plan.ev[live]] = True
    touched[plan.sink] = True
    flux = np.where(live, g * (p[plan.eu] - p[plan.ev]), 0.0)
    p[~touched] = np.nan
    return p, np.where(np.isfinite(flux), flux, 0.0)


def tube_fluxes(n: int, eu: NDArray[np.int64], ev: NDArray[np.int64], conductivity: Arr, length: Arr,
                source: int, sink: int) -> tuple[Arr, Arr]:
    """Pressures and fluxes of one state: :func:`pressure_plan` and :func:`solve_pressures` in one call."""
    return solve_pressures(pressure_plan(n, eu, ev, length, source, sink), conductivity)


def adapt(conductivity: Arr, flux: Arr, dt: float, response: str, mu: float, a: float) -> Arr:
    """One semi-implicit step of the adaptation equation: (D + dt f(|Q|)) / (1 + dt)."""
    return np.asarray((conductivity + dt * flux_response(np.abs(flux), response, mu, a)) / (1.0 + dt),
                      np.float64)


class AdaptiveFlowEngine(SteppedEngine):
    """Engine E13 for :class:`~unde.spec.AdaptiveFlowRule` (see the module docstring)."""

    code = "E13"
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")
    needs_max_time = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, AdaptiveFlowRule)
        if not float(params[rule.exponent]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.exponent} must be greater than 0")
        if not float(params[rule.step]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.step} must be greater than 0")
        if params[rule.response] == "saturating" and not float(params[rule.saturation]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.saturation} must be greater than 0")
        if float(params[rule.start_low]) > float(params[rule.start_high]):
            raise ValueError(f"{spec.id}: {rule.start_low} must not be greater than {rule.start_high}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, AdaptiveFlowRule)
        if graph.n_nodes < 2 or graph.n_edges == 0:
            raise ValueError(f"{spec.id}: needs a network with at least two nodes and one link")
        eu, ev, length = edge_list(graph)
        if np.any(length <= 0) or not np.all(np.isfinite(length)):
            raise ValueError(f"{spec.id}: tube lengths (link weights) must be positive")
        return {"eu": eu, "ev": ev, "length": length,
                "response": str(params[rule.response]), "mu": float(params[rule.exponent]),
                "a": float(params[rule.saturation]), "dt": float(params[rule.step]),
                "low": float(params[rule.start_low]), "high": float(params[rule.start_high]),
                "thin": float(params[rule.open_above])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("source", "sink", "on a remaining tube", "on no remaining tube")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("remaining tubes", "length of remaining tubes", "pressure difference",
                "largest rate of change")

    # ---- a run -----------------------------------------------------------
    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        cd = c.data
        n, m = c.graph.n_nodes, cd["eu"].size
        rng = generator(state.seed)
        if init.mode == "nodes":
            ends = check_nodes(init.nodes, n)
            if ends.size != 2:
                raise ValueError("give two initial nodes: the source and the sink")
        elif init.mode == "random":
            ends = rng.choice(n, size=2, replace=False).astype(np.int64)
        else:
            raise ValueError(f"init mode {init.mode!r} is not available for this model")
        source, sink = int(ends[0]), int(ends[1])
        if init.values is not None:
            if len(init.values) != m:
                raise ValueError(f"initial values: one conductivity per link ({m}), in the order of "
                                 "the link list (smaller node number first, sorted)")
            d0 = np.asarray(init.values, np.float64).copy()
            if np.any(d0 < 0) or not np.all(np.isfinite(d0)):
                raise ValueError("initial conductivities must not be negative")
        else:
            d0 = rng.uniform(cd["low"], cd["high"], m)
        try:
            plan = pressure_plan(n, cd["eu"], cd["ev"], cd["length"], source, sink)
        except ValueError as exc:
            raise ValueError(f"{c.spec.id}: {exc}") from None
        reach = dijkstra(c.graph.to_scipy(), directed=False, indices=source)
        state.data.update(source=source, sink=sink, d=d0, shortest=float(reach[sink]), plan=plan)
        self._solve(state)
        state.data["rate"] = self._rate(state)

    def _solve(self, state: SteppedState) -> None:
        """Pressures and fluxes for the present conductivities, and the node states."""
        c, d = state.compiled, state.data
        cd = c.data
        n = c.graph.n_nodes
        p, q = solve_pressures(d["plan"], d["d"])
        open_ = d["d"] > cd["thin"]
        codes = np.full(n, OFF, np.int8)
        codes[np.unique(np.concatenate([cd["eu"][open_], cd["ev"][open_]]))] = ON_TUBE
        codes[d["source"]], codes[d["sink"]] = SOURCE, SINK
        state.codes = codes
        d.update(pressure=p, flux=q, open=open_)

    def _rate(self, state: SteppedState) -> float:
        """Largest |f(|Q|) - D| over the tubes: how fast the network is still changing."""
        cd, d = state.compiled.data, state.data
        f = flux_response(np.abs(d["flux"]), cd["response"], cd["mu"], cd["a"])
        return float(np.abs(f - d["d"]).max())

    def _row(self, state: SteppedState) -> list[float]:
        cd, d = state.compiled.data, state.data
        return [float(np.count_nonzero(d["open"])), float(cd["length"][d["open"]].sum()),
                float(d["pressure"][d["source"]]), float(d["rate"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        cd, d = state.compiled.data, state.data
        d["d"] = adapt(d["d"], d["flux"], cd["dt"], cd["response"], cd["mu"], cd["a"])
        state.time = (state.step + 1) * cd["dt"]
        self._solve(state)
        d["rate"] = self._rate(state)
        return None

    # ---- output ----------------------------------------------------------
    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled, state.data
        cd = c.data
        length = float(cd["length"][d["open"]].sum())
        return {"n_nodes": c.graph.n_nodes, "n_tubes": int(cd["eu"].size),
                "remaining_tubes": int(np.count_nonzero(d["open"])),
                "remaining_length": length,
                "shortest_path_length": d["shortest"],
                "only_shortest_path_remains": int(abs(length - d["shortest"]) <= 1e-9 * d["shortest"]),
                "largest_conductivity": float(d["d"].max()),
                "pressure_difference": float(d["pressure"][d["source"]]),
                "largest_rate_of_change": float(d["rate"]),
                "time": float(state.time)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "pressure": state.data["pressure"].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        cd, d = state.compiled.data, state.data
        return {"tube_from": cd["eu"], "tube_to": cd["ev"], "tube_length": cd["length"],
                "conductivity": d["d"].copy(), "flux": d["flux"].copy()}
