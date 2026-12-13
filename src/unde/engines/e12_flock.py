"""Two agent models of engine E12, registered in
:data:`unde.engines.e12_agent.MODELS` when this module is imported.

``cucker-smale``  k birds in three-dimensional space (Cucker & Smale 2007).
Every bird adjusts its velocity towards the velocity of every other bird, with
a weight that falls off with their distance:

    a_ij = K / (sigma^2 + |x_i - x_j|^2)^beta                       (Eqs. 2-3)

    continuous time (Eq. 5):   x_i' = v_i,   v_i' = sum_j a_ij (v_j - v_i)
    discrete time   (Eq. 4):   x_i(t+1) = x_i(t) + dt v_i(t),
                               v_i(t+1) = v_i(t) + sum_j a_ij(t) (v_j(t) - v_i(t))

There is no network (every bird acts on every other) and nothing is random
after the start.  The continuous form is integrated with the classical
fourth-order Runge-Kutta method with a fixed step; one step of the engine is
one such step, or one step of the map.  The work per step grows as k^2.

``burglary``  burglars on a lattice of houses (Short et al. 2008, Sec. 2).
House s has an attractiveness A_s = A0 + B_s.  In every time step dt each
burglar either burgles the house it is at, with probability
1 - exp(-A_s dt) (Eq. 2.2), and is then removed, or moves to a neighbouring
house n chosen with probability A_n / (sum of A over the neighbours)
(Eq. 2.3).  Then every house is updated (Eqs. 2.5-2.6),

    B_s(t+dt) = [(1 - eta) B_s + (eta / z) sum_{s'~s} B_s'] (1 - omega dt) + theta E_s,

with E_s the number of burglaries at s in the step and z the number of
neighbours of a house, and new burglars appear at every house at rate Gamma.
The source's lattice is square with periodic boundaries (z = 4); the rule is
written with "the sites neighbouring s" and one coordination number z, so the
model runs on any undirected network in which all nodes have the same number
of links.  Burglars are interchangeable, so the engine keeps their number at
every house.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e12_agent import MODELS, AgentModel, Params, _count
from .rng import randint, seed_state, uniform
from .stepped import SteppedState, generator
from .variates import poisson

Arr = NDArray[np.float64]
Ints = NDArray[np.int64]

#: the fixed-step Runge-Kutta scheme is stable while step * (largest rate) stays below about 2.78;
#: the largest rate is at most 2 (k - 1) K / sigma^(2 beta) (the source's Lemma 3)
RK4_LIMIT = 2.5
#: a run of the map ends with "size-limit" when a velocity component reaches this size
VELOCITY_LIMIT = 1e100


# ================================================================ Cucker-Smale
@njit(cache=True, nogil=True)
def flock_rates(x: Arr, v: Arr, k_c: float, sigma2: float, beta: float, out: Arr) -> None:
    """sum_j a_ij (v_j - v_i) for every bird i, with the weights of Eqs. 2-3,
    written into ``out``.  Each pair is visited once (a_ij = a_ji)."""
    n = x.shape[0]
    for i in range(n):
        out[i, 0] = 0.0
        out[i, 1] = 0.0
        out[i, 2] = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i, 0] - x[j, 0]
            dy = x[i, 1] - x[j, 1]
            dz = x[i, 2] - x[j, 2]
            a = k_c / (sigma2 + dx * dx + dy * dy + dz * dz) ** beta
            for c in range(3):
                f = a * (v[j, c] - v[i, c])
                out[i, c] += f
                out[j, c] -= f


@njit(cache=True, nogil=True)
def _flock_rk4(x: Arr, v: Arr, k_c: float, sigma2: float, beta: float, h: float, work: Arr) -> None:
    """One step of the classical Runge-Kutta method for Eq. 5, in place."""
    k1, k2, k3, k4, xs, vs = work[0], work[1], work[2], work[3], work[4], work[5]
    flock_rates(x, v, k_c, sigma2, beta, k1)
    xs[:] = x + 0.5 * h * v
    vs[:] = v + 0.5 * h * k1
    flock_rates(xs, vs, k_c, sigma2, beta, k2)
    xs[:] = x + 0.5 * h * v + 0.25 * h * h * k1
    vs[:] = v + 0.5 * h * k2
    flock_rates(xs, vs, k_c, sigma2, beta, k3)
    xs[:] = x + h * v + 0.5 * h * h * k2
    vs[:] = v + h * k3
    flock_rates(xs, vs, k_c, sigma2, beta, k4)
    x += h * v + h * h * (k1 + k2 + k3) / 6.0
    v += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


@njit(cache=True, nogil=True)
def _flock_map(x: Arr, v: Arr, k_c: float, sigma2: float, beta: float, dt: float, work: Arr) -> None:
    """One step of the map of Eq. 4, in place: both lines use the state at time t."""
    flock_rates(x, v, k_c, sigma2, beta, work[0])
    x += dt * v
    v += work[0]


def flock_spread(u: Arr) -> float:
    """(1/2) sum_{i != j} |u_i - u_j|^2 over ordered pairs: the source's Gamma for
    positions and Lambda for velocities.  Equals k times the summed squared
    distances from the mean."""
    return float(u.shape[0] * ((u - u.mean(axis=0)) ** 2).sum())


def _flock_check(spec: ModelSpec, p: Params) -> None:
    if not float(p["K"]) > 0.0 or not float(p["sigma"]) > 0.0:
        raise ValueError(f"{spec.id}: K and sigma must be positive")
    if float(p["beta"]) < 0.0:
        raise ValueError(f"{spec.id}: beta must not be negative")
    if not float(p["time_step"]) > 0.0:
        raise ValueError(f"{spec.id}: time_step must be positive")
    if float(p["start_spread"]) < 0.0 or float(p["start_speed"]) < 0.0:
        raise ValueError(f"{spec.id}: start_spread and start_speed must not be negative")


def _flock_begin(state: SteppedState, init: InitSpec) -> None:
    p = state.compiled.params
    if init.mode == "values":
        if init.values is None or len(init.values) % 6 or len(init.values) < 12:
            raise ValueError("initial values: the three coordinates of every bird (bird after bird), "
                             "then the three velocity components of every bird (two equal parts, at "
                             "least two birds)")
        both = np.asarray(init.values, np.float64).reshape(2, -1, 3)
        if not np.all(np.isfinite(both)):
            raise ValueError("initial values must be finite numbers")
        x, v = both[0].copy(), both[1].copy()
    else:
        n = _count(init, "birds")
        if n < 2:
            raise ValueError("at least two birds are needed")
        rng = generator(state.seed)
        x = (rng.random((n, 3)) - 0.5) * float(p["start_spread"])
        v = (rng.random((n, 3)) * 2.0 - 1.0) * float(p["start_speed"])
    k = x.shape[0]
    if p["time"] == "continuous":
        rate = 2.0 * (k - 1) * float(p["K"]) / float(p["sigma"]) ** (2.0 * float(p["beta"]))
        if float(p["time_step"]) * rate > RK4_LIMIT:
            raise ValueError(
                f"time_step is too long for {k} birds: the integration is only stable for steps up to "
                f"{RK4_LIMIT / rate:.3g} (2.5 sigma^(2 beta) / (2 (k - 1) K))")
    state.data.update(x=x, v=v, work=np.empty((6, k, 3)), gamma0=flock_spread(x),
                      lambda0=flock_spread(v), v_mean0=v.mean(axis=0))


def _flock_step(state: SteppedState) -> str | None:
    d, p = state.data, state.compiled.params
    args = (d["x"], d["v"], float(p["K"]), float(p["sigma"]) ** 2, float(p["beta"]),
            float(p["time_step"]), d["work"])
    if p["time"] == "continuous":
        _flock_rk4(*args)
    else:
        _flock_map(*args)
    state.time = float(state.step + 1)
    # the map of Eq. 4 can blow up when K is too large for the number of birds (the source's
    # Theorem 3 needs K < sigma^(2 beta) / ((k - 1) sqrt(k))): end the run before numbers overflow
    if not float(np.abs(d["v"]).max()) < VELOCITY_LIMIT:
        return "size-limit"
    return None


def _largest_distance(x: Arr) -> float:
    diff = x[:, None, :] - x[None, :, :]
    return float(np.sqrt((diff ** 2).sum(axis=2).max()))


def _flock_row(state: SteppedState) -> list[float]:
    d = state.data
    return [flock_spread(d["v"]), flock_spread(d["x"]), _largest_distance(d["x"])]


def _flock_scalars(state: SteppedState) -> dict[str, Any]:
    d, p = state.data, state.compiled.params
    lam = flock_spread(d["v"])
    mean_v = d["v"].mean(axis=0)
    return {"n_birds": int(d["x"].shape[0]), "time": state.step * float(p["time_step"]),
            "velocity_spread": lam, "position_spread": flock_spread(d["x"]),
            "initial_velocity_spread": float(d["lambda0"]),
            "initial_position_spread": float(d["gamma0"]),
            "velocity_spread_ratio": lam / d["lambda0"] if d["lambda0"] > 0 else 0.0,
            "largest_distance": _largest_distance(d["x"]),
            "flock_speed": float(np.sqrt((mean_v ** 2).sum())),
            "mean_velocity_drift": float(np.abs(mean_v - d["v_mean0"]).max()), "steps": state.step}


def _flock_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"x": d["x"][:, 0].copy(), "y": d["x"][:, 1].copy(), "z": d["x"][:, 2].copy(),
            "vx": d["v"][:, 0].copy(), "vy": d["v"][:, 1].copy(), "vz": d["v"][:, 2].copy()}


# =================================================================== burglary
@njit(cache=True, nogil=True)
def spread_and_decay(b: Arr, events: Ints, indptr: Ints, indices: Ints, eta: float, decay: float,
                     theta: float, out: Arr) -> None:
    """Eq. 2.5: ``out[s] = [(1 - eta) b[s] + (eta / z) sum of b over the
    neighbours of s] * decay + theta * events[s]``, with ``decay`` = 1 - omega dt."""
    for s in range(b.size):
        total = 0.0
        for q in range(indptr[s], indptr[s + 1]):
            total += b[indices[q]]
        z = indptr[s + 1] - indptr[s]
        out[s] = ((1.0 - eta) * b[s] + eta * total / z) * decay + theta * events[s]


@njit(cache=True, nogil=True)
def burglary_steps(indptr: Ints, indices: Ints, b: Arr, spare: Arr, n: Ints, moved: Ints, events: Ints,
                   totals: Ints, a0: float, eta: float, omega: float, theta: float, rate: float,
                   dt: float, n_steps: int, rng: NDArray[np.uint64]) -> int:
    """``n_steps`` time steps of the model, in place (``b``: dynamic
    attractiveness, ``n``: burglars at every house, ``totals``: burglaries at
    every house so far).  Returns the number of burglaries in these steps.

    Order within a step, as in the source's Fig. 2: every burglar burgles or
    moves, using the attractiveness of the start of the step; then the houses
    are updated; then new burglars are placed.  The number placed in a step on
    all houses together is Poisson with mean ``rate * dt * houses`` and each
    goes to a house drawn uniformly, which is the same as an independent
    Poisson number at every house.
    """
    sites = b.size
    count = 0
    for _ in range(n_steps):
        for s in range(sites):
            events[s] = 0
            moved[s] = 0
        for s in range(sites):
            here = n[s]
            if here == 0:
                continue
            p_burgle = 1.0 - math.exp(-(a0 + b[s]) * dt)
            total = 0.0
            for q in range(indptr[s], indptr[s + 1]):
                total += a0 + b[indices[q]]
            for _c in range(here):
                if uniform(rng) < p_burgle:
                    events[s] += 1
                    continue
                u = uniform(rng) * total
                acc = 0.0
                pick = indices[indptr[s + 1] - 1]
                for q in range(indptr[s], indptr[s + 1]):
                    acc += a0 + b[indices[q]]
                    if u < acc:
                        pick = indices[q]
                        break
                moved[pick] += 1
        spread_and_decay(b, events, indptr, indices, eta, 1.0 - omega * dt, theta, spare)
        for s in range(sites):
            b[s] = spare[s]
            n[s] = moved[s]
            totals[s] += events[s]
            count += events[s]
        for _c in range(poisson(rng, rate * dt * sites)):
            n[randint(rng, sites)] += 1
    return count


def _burglary_check(spec: ModelSpec, p: Params) -> None:
    if not 0.0 <= float(p["eta"]) <= 1.0:
        raise ValueError(f"{spec.id}: eta must lie between 0 and 1")
    if not float(p["A0"]) > 0.0:
        raise ValueError(f"{spec.id}: the static attractiveness A0 must be positive (a burglar could "
                         "otherwise face neighbours of zero attractiveness, for which the source gives "
                         "no rule)")
    if float(p["theta"]) < 0.0 or float(p["Gamma"]) < 0.0:
        raise ValueError(f"{spec.id}: theta and Gamma must not be negative")
    if not float(p["time_step"]) > 0.0 or not float(p["omega"]) > 0.0:
        raise ValueError(f"{spec.id}: time_step and omega must be positive")
    if float(p["omega"]) * float(p["time_step"]) >= 1.0:
        raise ValueError(f"{spec.id}: omega * time_step must be below 1 (Eq. 2.4 multiplies the "
                         "attractiveness by 1 - omega * time_step)")
    steps = float(p["steps_per_record"])
    if steps < 1 or steps != int(steps):
        raise ValueError(f"{spec.id}: steps_per_record must be a whole number of at least 1")


def _burglary_prepare(spec: ModelSpec, graph: Any, p: Params) -> dict[str, Any]:
    if graph.weights is not None:
        raise ValueError(f"{spec.id}: link weights have no meaning in this model")
    degree = np.diff(graph.indptr)
    if graph.n_nodes < 2 or degree.min() < 1 or degree.min() != degree.max():
        raise ValueError(
            f"{spec.id}: every house must have the same number of neighbours (the source's "
            "coordination number z; its lattice is square with periodic boundaries, z = 4)")
    return {"indptr": graph.indptr.astype(np.int64), "indices": graph.indices.astype(np.int64),
            "z": int(degree[0])}


def burglary_equilibrium(p: Params) -> tuple[float, float]:
    """(B, n) of the homogeneous equilibrium, Eq. 2.10: the dynamic
    attractiveness theta Gamma / omega and the mean number of burglars per house
    Gamma dt / (1 - exp(-A dt)) with A = A0 + B."""
    b = float(p["theta"]) * float(p["Gamma"]) / float(p["omega"])
    dt = float(p["time_step"])
    return b, float(p["Gamma"]) * dt / -math.expm1(-(float(p["A0"]) + b) * dt)


def _burglary_begin(state: SteppedState, init: InitSpec) -> None:
    p = state.compiled.params
    sites = int(state.compiled.graph.n_nodes)
    rng = generator(state.seed)
    b_eq, n_eq = burglary_equilibrium(p)
    state.data.update(
        b=np.full(sites, b_eq), spare=np.empty(sites), n=rng.poisson(n_eq, sites).astype(np.int64),
        moved=np.zeros(sites, np.int64), events=np.zeros(sites, np.int64),
        totals=np.zeros(sites, np.int64), last=0, b_eq=b_eq, n_eq=n_eq,
        rng=seed_state(np.uint64(rng.integers(0, 2**63))))


def _burglary_step(state: SteppedState) -> str | None:
    d, p, c = state.data, state.compiled.params, state.compiled.data
    d["last"] = burglary_steps(
        c["indptr"], c["indices"], d["b"], d["spare"], d["n"], d["moved"], d["events"], d["totals"],
        float(p["A0"]), float(p["eta"]), float(p["omega"]), float(p["theta"]), float(p["Gamma"]),
        float(p["time_step"]), int(p["steps_per_record"]), d["rng"])
    state.time = float(state.step + 1)
    return None


def hotspot_share(b: Arr, b_eq: float) -> float:
    """Share of houses whose dynamic attractiveness is at least twice the
    homogeneous equilibrium value (the red end of the colour scale of the
    source's Fig. 3)."""
    return float(np.count_nonzero(b >= 2.0 * b_eq) / b.size) if b_eq > 0 else 0.0


def _burglary_row(state: SteppedState) -> list[float]:
    d = state.data
    b = d["b"]
    return [float(d["n"].sum()), float(d["last"]), float(b.mean()), float(b.max()),
            hotspot_share(b, d["b_eq"])]


def _burglary_scalars(state: SteppedState) -> dict[str, Any]:
    d, p = state.data, state.compiled.params
    b = d["b"]
    mean = float(b.mean())
    return {"n_houses": int(b.size),
            "time": state.step * int(p["steps_per_record"]) * float(p["time_step"]),
            "burglars": int(d["n"].sum()), "burglaries": int(d["totals"].sum()),
            "mean_dynamic_attractiveness": mean, "largest_dynamic_attractiveness": float(b.max()),
            "attractiveness_variation": float(b.std() / mean) if mean > 0 else 0.0,
            "hotspot_share": hotspot_share(b, d["b_eq"]),
            "equilibrium_dynamic_attractiveness": float(d["b_eq"]),
            "equilibrium_burglars": float(d["n_eq"] * b.size), "steps": state.step}


def _burglary_node(state: SteppedState) -> dict[str, NDArray[Any]]:
    d = state.data
    return {"attractiveness": float(state.compiled.params["A0"]) + d["b"],
            "burglars": d["n"].copy(), "burglaries": d["totals"].copy()}


MODELS.update({
    "cucker-smale": AgentModel(
        series=("velocity spread", "position spread", "largest distance"),
        check=_flock_check, begin=_flock_begin, step=_flock_step, row=_flock_row,
        scalars=_flock_scalars, node=_flock_node),
    "burglary": AgentModel(
        series=("burglars", "burglaries", "mean dynamic attractiveness",
                "largest dynamic attractiveness", "hotspot share"),
        check=_burglary_check, begin=_burglary_begin, step=_burglary_step, row=_burglary_row,
        scalars=_burglary_scalars, node=_burglary_node, substrates=("static",),
        prepare=_burglary_prepare, init_modes=()),
})
