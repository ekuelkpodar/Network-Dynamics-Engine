"""Engine E4: ordinary differential equations.

Executes :class:`~unde.spec.OdeRule` specs.  A run needs an end time; it is
divided into ``OUTPUT_STEPS`` equal intervals and each is integrated with
SciPy's DOP853 (explicit Runge-Kutta of order 8, adaptive step) to tight
tolerances, so the recorded values are accurate independently of the output
spacing.

A system either has no network (``bass``: one equation, deterministic, every
realisation identical) or lives on the nodes of a static graph (``kuramoto``:
one phase per node).  For a system on a graph the equations themselves are
deterministic; what differs between realisations is the draw of the natural
frequencies and of the initial phases.

A right-hand side may change abruptly at known times (``swing``: a fault that
lasts for a fixed interval).  Such a system lists those times in ``breaks``;
the integration is then restarted at each of them, so that no step of the
solver straddles a jump.

A system may need to see its solution between the recorded times: the height of
a spike a millisecond wide, or the period of an oscillation, cannot be read off
201 recorded rows.  Such a system gives a ``track`` function; it is handed the
solution sampled ``TRACK_POINTS`` times inside every step the solver takes.

A system whose equation has a white-noise term gives a ``noise`` function.  It
is then not integrated by DOP853 but by the stochastic Heun scheme of
:mod:`unde.engines.sde`, with a fixed step that is a parameter of the model.

A system whose rates differ by orders of magnitude names another method of
SciPy's ``solve_ivp`` in ``method`` (``kinase-cascade``: Radau, an implicit
Runge-Kutta scheme of order 5 for stiff equations) and may give the matrix of
derivatives of its right-hand side in ``jac``.  The tolerances are the same.

A system whose solution can become infinite in a finite time gives a ``limit``
function; the run then ends with the reason ``size-limit`` where that function
first reaches zero.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, OdeRule
from .base import Compiled
from .sde import heun_steps, heun_stratonovich
from .stepped import SteppedEngine, SteppedState, generator

OUTPUT_STEPS = 200
RTOL, ATOL = 1e-10, 1e-13
#: samples handed to ``OdeSystem.track`` per step of the solver
TRACK_POINTS = 8

Vec = NDArray[np.float64]


@dataclass(frozen=True)
class OdeSystem:
    """A right-hand side and what is recorded of its solution.

    ``ctx`` is what the functions receive besides the state: the parameters for
    a system without a network, and for a system on a graph the dictionary
    built by ``prepare`` (per graph) and completed by ``begin`` (per realisation).
    """

    substrate: str
    rhs: Callable[[float, Vec, dict[str, Any]], Vec]
    series_names: tuple[str, ...]
    series: Callable[[Vec, dict[str, Any]], list[float]]
    #: per realisation: returns (context, initial state)
    begin: Callable[[dict[str, Any], InitSpec, int], tuple[dict[str, Any], Vec]]
    #: per compile: checks the graph and parameters, returns the shared context
    prepare: Callable[[ModelSpec, Any, dict[str, Any]], dict[str, Any]] = lambda spec, graph, p: p
    #: series names that depend on the parameters (replaces ``series_names``)
    names: Callable[[dict[str, Any]], tuple[str, ...]] | None = None
    #: times at which the right-hand side jumps
    breaks: Callable[[dict[str, Any]], tuple[float, ...]] | None = None
    #: the context to integrate with between two consecutive breaks
    piece: Callable[[dict[str, Any], float, float], dict[str, Any]] | None = None
    #: further scalars of a run, from (recorded rows, their times, context)
    summary: Callable[[NDArray[np.float64], NDArray[np.float64], dict[str, Any]], dict[str, Any]] | None = None
    #: per-node results, from (state, context, elapsed time)
    node: Callable[[Vec, dict[str, Any], float], dict[str, NDArray[Any]]] | None = None
    #: follows the solution between recorded times: called after every integrated
    #: interval with (times, states at those times as columns, context) and keeps
    #: what it needs in the context of the realisation
    track: Callable[[Vec, NDArray[np.float64], dict[str, Any]], None] | None = None
    #: amplitude b_i(t, y) of an independent white noise on every component, for
    #: a stochastic equation dy_i/dt = rhs_i + b_i xi_i read in the Stratonovich
    #: sense.  Such a system is integrated with the fixed-step scheme of
    #: :mod:`unde.engines.sde`; its context must hold the step ``dt`` and the
    #: realisation's generator ``rng``
    noise: Callable[[float, Vec, dict[str, Any]], Vec] | None = None
    #: results of a single run that are not per node (for a system without a
    #: network: one entry per unit), from (state, context, elapsed time)
    events: Callable[[Vec, dict[str, Any], float], dict[str, NDArray[Any]]] | None = None
    #: a system that integrates itself (a fixed-step scheme with resets): called
    #: with (state, start and end of the interval, context), returns the state at
    #: the end; DOP853 is then not used.  It may end the run by putting a stop
    #: reason under ``ended`` (and the time reached under ``ended_at``) in the context
    advance: Callable[[Vec, float, float, dict[str, Any]], Vec] | None = None
    #: method of ``scipy.integrate.solve_ivp`` that integrates the system.  A
    #: system whose rates differ by orders of magnitude (a stiff one) names an
    #: implicit method here, e.g. ``Radau``
    method: Literal["DOP853", "Radau", "BDF", "LSODA"] = "DOP853"
    #: matrix of derivatives of ``rhs`` with respect to the state, for an implicit method
    jac: Callable[[float, Vec, dict[str, Any]], NDArray[np.float64]] | None = None
    #: for a system on a graph: raises ``ValueError`` for parameter values that
    #: are wrong on any graph (cheap; an interface calls it before the run)
    check: Callable[[ModelSpec, dict[str, Any]], None] | None = None
    #: for a system whose solution can grow without bound in a finite time: a
    #: function of (time, state, context) that is positive while the state is in
    #: range.  The run ends with the reason ``size-limit`` where it first reaches zero
    limit: Callable[[float, Vec, dict[str, Any]], float] | None = None
    #: whether a system on a graph is also defined on a directed graph
    directed: bool = False


# ----------------------------------------------------------------- Bass
def _bass(t: float, y: Vec, p: dict[str, Any]) -> Vec:
    return np.array([(p["p"] + p["q"] * y[0]) * (1.0 - y[0])])


def _bass_series(y: Vec, p: dict[str, Any]) -> list[float]:
    f = float(y[0])
    return [f, p["m"] * f, p["m"] * (p["p"] + p["q"] * f) * (1.0 - f)]


# ------------------------------------------------------------- Kuramoto
def _kuramoto_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n = graph.n_nodes
    if n < 2:
        raise ValueError(f"{spec.id}: needs a network with at least two nodes")
    omega = np.asarray(p["omega"], np.float64)
    if omega.ndim == 1 and omega.size != n:
        raise ValueError(f"{spec.id}: omega needs one value per node ({n}), got {omega.size}")
    scale = {"none": 1.0, "size": 1.0 / n, "mean-degree": n / max(2.0 * graph.n_edges, 1.0)}
    # all pairs linked with weight 1: the sum over neighbours is a sum over everyone
    complete = graph.weights is None and graph.n_edges == n * (n - 1) // 2
    return {"n": n, "k": float(p["coupling"]) * scale[p["normalisation"]], "complete": complete,
            "adjacency": None if complete else graph.to_scipy(), "frequencies": p["frequencies"],
            "width": float(p["frequency_width"]), "given": np.broadcast_to(omega, (n,))}


def _kuramoto_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Draw the natural frequencies, then the initial phases, from the realisation's stream."""
    rng = generator(seed)
    n, kind, width = shared["n"], shared["frequencies"], shared["width"]
    if kind == "given":
        omega = np.array(shared["given"], np.float64)
    elif kind == "lorentzian":
        omega = width * rng.standard_cauchy(n)
    elif kind == "gaussian":
        omega = rng.normal(0.0, width, n) if width > 0 else np.zeros(n)
    else:
        omega = rng.uniform(-width, width, n)
    if init.mode == "values":
        if init.values is None or len(init.values) != n:
            raise ValueError(f"initial phases need one value per node ({n})")
        theta = np.asarray(init.values, np.float64)
    elif init.mode == "random":
        theta = rng.uniform(-np.pi, np.pi, n)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "omega": omega, "theta0": theta.copy()}, theta


def _kuramoto(t: float, theta: Vec, c: dict[str, Any]) -> Vec:
    """omega_i + k sum_j A_ij sin(theta_j - theta_i), with the sine of the
    difference expanded so that the sum is two matrix-vector products."""
    s, co = np.sin(theta), np.cos(theta)
    if c["complete"]:
        # the j = i terms cancel: cos_i sin_i - sin_i cos_i = 0
        pull = co * s.sum() - s * co.sum()
    else:
        a = c["adjacency"]
        pull = co * (a @ s) - s * (a @ co)
    return np.asarray(c["omega"] + c["k"] * pull)


def kuramoto_order(theta: Vec) -> float:
    """r = |mean_j exp(i theta_j)|."""
    return float(np.hypot(np.cos(theta).mean(), np.sin(theta).mean()))


#: system name -> definition
SYSTEMS: dict[str, OdeSystem] = {
    "bass": OdeSystem("none", _bass, ("F", "adopters", "sales"), _bass_series,
                      lambda p, init, seed: (p, np.zeros(1))),
    "kuramoto": OdeSystem("static", _kuramoto, ("r",), lambda y, c: [kuramoto_order(y)],
                          _kuramoto_begin, _kuramoto_prepare),
}


# ---------------------------------------------------------------- swing
def swing_locked_state(adjacency: Any, power: Vec, damping: Vec, k: float) -> tuple[Vec, float]:
    """The phase-locked state reached by Newton's method from equal phases.

    In a phase-locked state every node turns at the same velocity v, so
    0 = P_i - alpha_i v + k sum_j A_ij sin(theta_j - theta_i).  Summing over the
    nodes of an undirected graph removes the coupling: v = sum(P) / sum(alpha).
    The phases are then solved for with node 0 held at 0 (only differences
    matter).  Returns (phases, v); raises ``ValueError`` when the iteration does
    not converge, which is what happens when the lines cannot carry the power.
    """
    n = power.size
    if float(damping.sum()) <= 0.0:
        raise ValueError("a phase-locked start needs some damping")
    v = float(power.sum() / damping.sum())
    need = power - damping * v
    scale = max(1.0, float(np.abs(need).max()))
    coo = adjacency.tocoo()
    row, col, w = coo.row, coo.col, k * coo.data
    theta = np.zeros(n)
    for _ in range(100):
        d = theta[col] - theta[row]
        residual = need + np.bincount(row, w * np.sin(d), n)
        if float(np.abs(residual).max()) <= 1e-12 * scale:
            return theta, v
        c = w * np.cos(d)
        jac = sparse.coo_matrix((c, (row, col)), (n, n)).tocsr() - sparse.diags(np.bincount(row, c, n))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MatrixRankWarning)  # a singular matrix gives nan
            step = spsolve(jac[1:, 1:].tocsc(), -residual[1:])
        if not np.all(np.isfinite(step)):
            break
        theta[1:] += step
    raise ValueError("no phase-locked state was found starting from equal phases: the lines "
                     "cannot carry the power (raise the coupling), or the network is not connected")


def _swing_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n = graph.n_nodes
    if n < 2:
        raise ValueError(f"{spec.id}: needs a network with at least two nodes")
    vectors = {}
    for name in ("power", "damping"):
        value = np.asarray(p[name], np.float64)
        if value.ndim == 1 and value.size != n:
            raise ValueError(f"{spec.id}: {name} needs one value per node ({n}), got {value.size}")
        vectors[name] = np.array(np.broadcast_to(value, (n,)), np.float64)
    node = float(p["fault_node"])
    if node != int(node) or not 0 <= node < n:
        raise ValueError(f"{spec.id}: fault_node must be a node index from 0 to {n - 1}")
    adjacency = graph.to_scipy().tocsr()
    k = float(p["coupling"])
    shared = {"n": n, "k": k, "adjacency": adjacency, "power": vectors["power"],
              "damping": vectors["damping"], "start": p["start"], "fault_node": int(node),
              "fault_power": float(p["fault_power"]), "fault_start": float(p["fault_start"]),
              "fault_end": float(p["fault_start"]) + float(p["fault_duration"]), "locked": None}
    return shared


def _swing_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Phases then velocities.  Explicit values win; otherwise the ``start`` parameter decides."""
    n = shared["n"]
    if init.mode == "values":
        if init.values is None or len(init.values) not in (n, 2 * n):
            raise ValueError(f"initial values: one phase per node ({n}), or the phases followed "
                             f"by one velocity per node ({2 * n})")
        y = np.zeros(2 * n)
        y[:len(init.values)] = np.asarray(init.values, np.float64)
    elif init.mode != "random":
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    elif shared["start"] == "locked":
        if shared["locked"] is None:  # the same for every realisation: computed once
            try:
                shared["locked"] = swing_locked_state(shared["adjacency"], shared["power"],
                                                      shared["damping"], shared["k"])
            except ValueError as err:
                raise ValueError(f"{err}; or give initial values, or set start to 'random'") from None
        theta, v = shared["locked"]
        y = np.concatenate([theta, np.full(n, v)])
    else:
        y = np.concatenate([generator(seed).uniform(-np.pi, np.pi, n), np.zeros(n)])
    return {**shared, "theta0": y[:n].copy(), "power_now": shared["power"]}, y


def _swing_breaks(c: dict[str, Any]) -> tuple[float, ...]:
    return (c["fault_start"], c["fault_end"]) if c["fault_power"] != 0.0 else ()


def _swing_piece(c: dict[str, Any], t0: float, t1: float) -> dict[str, Any]:
    """During the fault the faulty node absorbs ``fault_power`` more."""
    if c["fault_power"] == 0.0 or not c["fault_start"] <= 0.5 * (t0 + t1) < c["fault_end"]:
        return c
    power = c["power"].copy()
    power[c["fault_node"]] -= c["fault_power"]
    return {**c, "power_now": power}


def _swing_flow(theta: Vec, c: dict[str, Any]) -> Vec:
    """k sum_j A_ij sin(theta_j - theta_i): the power each node receives over its lines."""
    s, co = np.sin(theta), np.cos(theta)
    a = c["adjacency"]
    return np.asarray(c["k"] * (co * (a @ s) - s * (a @ co)))


def _swing(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    n = c["n"]
    theta, velocity = y[:n], y[n:]
    return np.concatenate([velocity, c["power_now"] - c["damping"] * velocity + _swing_flow(theta, c)])


def _swing_series(y: Vec, c: dict[str, Any]) -> list[float]:
    n = c["n"]
    velocity = y[n:]
    return [kuramoto_order(y[:n]), float(velocity.max() - velocity.min()),
            float(_swing_flow(y[:n], c)[c["fault_node"]])]


def _swing_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    late = arr[arr.shape[0] // 2:]
    return {"late_mean_r": float(late[:, 0].mean()),
            "late_max_frequency_spread": float(late[:, 1].max())}


def _swing_node(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    return {"phase": np.angle(np.exp(1j * y[:n])), "frequency": y[n:].copy(),
            "phase_change": y[:n] - c["theta0"], "power": c["power"].copy()}


# ----------------------------------------------------------- replicator
def _replicator_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    flat = np.asarray(p["payoff"], np.float64)
    n = math.isqrt(flat.size)
    if n < 2 or n * n != flat.size:
        raise ValueError(f"{spec.id}: payoff must list the n x n entries of a square matrix row "
                         f"by row, with n at least 2; got {flat.size} numbers")
    return {"n": n, "payoff": flat.reshape(n, n)}


def _replicator_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The state integrated is the logarithm of the shares of the strategies that are present."""
    n = shared["n"]
    if init.mode == "values":
        if init.values is None or len(init.values) != n:
            raise ValueError(f"initial shares need one value per strategy ({n})")
        s = np.asarray(init.values, np.float64)
        if np.any(s < 0) or abs(float(s.sum()) - 1.0) > 1e-9:
            raise ValueError("initial shares must be non-negative and add up to 1")
    elif init.mode == "random":
        # uniform on the simplex
        s = generator(seed).dirichlet(np.ones(n))
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    present = np.flatnonzero(s > 0)
    ctx = {**shared, "present": present, "sub": shared["payoff"][np.ix_(present, present)]}
    return ctx, np.log(s[present])


def _shares(u: Vec) -> Vec:
    """exp(u) scaled to add up to 1."""
    e = np.exp(u - u.max())
    return np.asarray(e / e.sum())


def _replicator(t: float, u: Vec, c: dict[str, Any]) -> Vec:
    """d ln(s_i)/dt = (A s)_i - s A s, with s = exp(u) scaled to add up to 1.

    This is ds_i/dt = s_i [(A s)_i - s A s] for the shares.  In logarithms the
    shares stay positive and add up to 1 whatever the rounding, and a share
    that becomes very small keeps its relative accuracy, which matters when
    the mix runs along the edges of the state space.
    """
    s = _shares(u)
    fitness = c["sub"] @ s
    return np.asarray(fitness - s @ fitness)


def _replicator_series(u: Vec, c: dict[str, Any]) -> list[float]:
    s = np.zeros(c["n"])
    s[c["present"]] = _shares(u)
    return [*(float(x) for x in s), float(s @ c["payoff"] @ s)]


def _replicator_names(shared: dict[str, Any]) -> tuple[str, ...]:
    return (*(f"share_{i + 1}" for i in range(shared["n"])), "mean_fitness")


def _replicator_summary(arr: NDArray[np.float64], times: NDArray[np.float64],
                        c: dict[str, Any]) -> dict[str, Any]:
    n = c["n"]
    late = arr[arr.shape[0] // 2:, :n]
    return {"late_share_range": float((late.max(axis=0) - late.min(axis=0)).max()),
            "smallest_final_share": float(arr[-1, :n].min())}


SYSTEMS["swing"] = OdeSystem(
    "static", _swing, ("r", "frequency_spread", "power_received"), _swing_series, _swing_begin,
    _swing_prepare, breaks=_swing_breaks, piece=_swing_piece, summary=_swing_summary, node=_swing_node)
SYSTEMS["replicator"] = OdeSystem(
    "none", _replicator, (), _replicator_series, _replicator_begin, _replicator_prepare,
    names=_replicator_names, summary=_replicator_summary)


def _terminal(limit: Callable[[float, Vec, dict[str, Any]], float]) -> Any:
    """``limit`` as an event of ``solve_ivp`` that stops the integration."""
    def event(t: float, y: Vec, ctx: dict[str, Any]) -> float:
        return limit(t, y, ctx)

    event.terminal = True  # type: ignore[attr-defined]
    return event


class OdeEngine(SteppedEngine):
    """Engine E4."""

    code = "E4"
    default_max_steps = OUTPUT_STEPS
    time_label = "Time"
    substrate_kinds = ("none", "static")
    needs_max_time = True

    def allows_directed(self, rule: Any) -> bool:
        return isinstance(rule, OdeRule) and SYSTEMS[rule.system].directed

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        """A system without a network is prepared from its parameters alone,
        which is cheap: do it here so that an interface hears of a bad value
        before the run."""
        assert isinstance(rule, OdeRule)
        system = SYSTEMS[rule.system]
        if system.substrate == "none":
            system.prepare(spec, None, params)
        if system.check is not None:
            system.check(spec, params)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, OdeRule)
        system = SYSTEMS[rule.system]
        if graph.kind != system.substrate:
            raise ValueError(f"{spec.id}: the {rule.system} system does not run on {graph.kind} substrates")
        return {"system": rule.system, "shared": system.prepare(spec, graph, params)}

    def _system(self, compiled: Compiled) -> OdeSystem:
        return SYSTEMS[compiled.data["system"]]

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        system = self._system(compiled)
        return system.names(compiled.data["shared"]) if system.names else system.series_names

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        state.data["ctx"], state.data["y"] = self._system(c).begin(c.data["shared"], init, state.seed)

    def _row(self, state: SteppedState) -> list[float]:
        return self._system(state.compiled).series(state.data["y"], state.data["ctx"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        if stop.max_time is None:
            raise ValueError("a differential-equation model has no natural end: give a max_time")
        system = self._system(state.compiled)
        ctx, track = state.data["ctx"], system.track
        t0, t1 = state.time, float(stop.max_time) * (state.step + 1) / OUTPUT_STEPS
        if system.advance is not None:
            state.data["y"] = system.advance(state.data["y"], t0, t1, ctx)
            state.time = t1
            if ctx.get("ended"):  # the system stopped itself (its ceiling on work): reason and time
                state.time = float(ctx.get("ended_at", t1))
                return str(ctx["ended"])
            return "time-limit" if state.step + 1 >= OUTPUT_STEPS else None
        if system.noise is not None:
            state.data["y"] = heun_stratonovich(system.rhs, system.noise, state.data["y"], t0, t1,
                                                heun_steps(t0, t1, float(ctx["dt"])), ctx["rng"], ctx)
            state.time = t1
            return "time-limit" if state.step + 1 >= OUTPUT_STEPS else None
        cuts = sorted(b for b in system.breaks(ctx) if t0 < b < t1) if system.breaks else []
        for a, b in pairwise([t0, *cuts, t1]):
            part = system.piece(ctx, a, b) if system.piece else ctx
            extra: dict[str, Any] = {} if system.jac is None else {"jac": system.jac}
            if system.limit is not None:
                extra["events"] = _terminal(system.limit)
            sol = solve_ivp(system.rhs, (a, b), state.data["y"], method=system.method, rtol=RTOL,
                            atol=ATOL, args=(part,), dense_output=track is not None, **extra)
            if not sol.success:
                raise RuntimeError(f"integration failed: {sol.message}")
            state.data["y"] = sol.y[:, -1]
            if sol.status == 1:  # the system's limit was reached
                state.time = float(sol.t[-1])
                return "size-limit"
            if track is not None and sol.sol is not None:
                # every step of the solver, cut into TRACK_POINTS equal parts
                inner = np.linspace(sol.t[:-1], sol.t[1:], TRACK_POINTS, endpoint=False).T.ravel()
                dense = np.append(inner, sol.t[-1])
                track(dense, sol.sol(dense), ctx)
        state.time = t1
        return "time-limit" if state.step + 1 >= OUTPUT_STEPS else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        names = self.series_names(state.compiled)
        arr = np.asarray(state.rows, np.float64)
        out: dict[str, Any] = {"duration": state.time}
        for i, name in enumerate(names):
            out[f"final_{name}"] = float(arr[-1, i])
        system = state.compiled.data["system"]
        if system == "bass":
            k = int(np.argmax(arr[:, 2]))
            out.update(peak_sales=float(arr[k, 2]), peak_sales_time=float(state.times[k]))
        if system == "kuramoto":
            # average over the second half of what has been recorded so far
            out["late_mean_r"] = float(arr[arr.shape[0] // 2:, 0].mean())
        extra = SYSTEMS[system].summary
        if extra is not None:
            out.update(extra(arr, np.asarray(state.times, np.float64), state.data["ctx"]))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        per_node = self._system(state.compiled).node
        if per_node is not None:
            return per_node(state.data["y"], state.data["ctx"], state.time)
        if state.compiled.data["system"] != "kuramoto":
            return {}
        ctx, theta = state.data["ctx"], state.data["y"]
        elapsed = state.time
        rate = (theta - ctx["theta0"]) / elapsed if elapsed > 0 else np.zeros_like(theta)
        return {"phase": np.angle(np.exp(1j * theta)), "natural_frequency": ctx["omega"].copy(),
                "mean_frequency": rate}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        listed = self._system(state.compiled).events
        return listed(state.data["y"], state.data["ctx"], state.time) if listed is not None else {}
