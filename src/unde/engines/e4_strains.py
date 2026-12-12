"""A differential-equation system of engine E4: many strains of one pathogen
that interact through cross-immunity (Gog and Grenfell 2002).  It has no
network of hosts: the strains stand in a line and the host population is
well mixed.

``multi-strain``  for each strain i = 1 ... n the share S_i of hosts that are
susceptible to it and the share I_i that are infectious with it (the source's
Eqs. 1-2 with the mutation term of its appendix):

    dI_i/dt = beta S_i I_i - nu I_i - mu I_i + m (I_(i-1) - 2 I_i + I_(i+1)),
    dS_i/dt = mu - sum_j beta S_i sigma_ij I_j - mu S_i,

with sigma_ij = exp(-((i - j) / d)^2) (the source's Fig. 1): an infection with
strain j makes a host immune to strain i with probability sigma_ij.  With
d = 0 the matrix is the identity: an infection protects against its own
strain only.

The source does not say what happens at the two ends of the line.  Here a
strain at an end mutates only to its one neighbour, at rate m, so mutation
moves infections along the line and never removes any (our choice; see
:func:`mutation_matrix`).

The infectious shares ahead of a spreading front are smaller than any fixed
absolute tolerance, and they decide how fast the front moves.  The system
therefore integrates itself (``advance``): DOP853 with the engine's relative
tolerance and an absolute tolerance of 1e-100, so that every share keeps its
relative accuracy however small it is.

The system is registered in :data:`unde.engines.e4_ode.SYSTEMS`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import RTOL, SYSTEMS, OdeSystem, Vec

Arr = NDArray[np.float64]

#: absolute tolerance of the integration: far below any share that matters
STRAIN_ATOL = 1e-100
#: a maximum of the total infectious share counts as a cluster when it
#: reaches this fraction of the largest maximum of the run
PEAK_FRACTION = 0.1
#: the drift speed is fitted while the mean strain lies between these
#: fractions of the line (away from the start and from the far end)
FIT_RANGE = (0.1, 0.9)


def cross_immunity(n: int, d: float) -> Arr:
    """The matrix sigma_ij = exp(-((i - j) / d)^2) of the source's Fig. 1 for
    n strains in a line; the identity matrix when d = 0."""
    if d < 0:
        raise ValueError("the cross-immunity width d must not be negative")
    if d == 0:
        return np.eye(n)
    i = np.arange(n, dtype=np.float64)
    return np.asarray(np.exp(-(((i[:, None] - i[None, :]) / d) ** 2)))


def mutation_matrix(n: int) -> Arr:
    """The matrix L with (L I)_i = I_(i-1) - 2 I_i + I_(i+1) inside the line
    and (L I)_1 = I_2 - I_1, (L I)_n = I_(n-1) - I_n at its ends: every strain
    sends infections to each neighbour it has at the same rate, so the columns
    of L add up to zero."""
    lap = np.zeros((n, n))
    for i in range(n - 1):
        lap[i, i + 1] = lap[i + 1, i] = 1.0
    lap -= np.diag(lap.sum(axis=0))
    return lap


def strain_wave_speed(beta: float, nu: float, mu: float, m: float) -> float:
    """C_min of the source's appendix: the smallest speed, in strains per unit
    of time, of the travelling solutions I_i = exp(lambda (c t - i)) of the
    equations linearised about S_i = 1,

        C_min = min over lambda > 0 of [beta - nu - mu + 2 m (cosh(lambda) - 1)] / lambda.

    The source proposes it as the speed at which infection drifts along the
    line of strains (its 'linear conjecture').  0 when beta <= nu + mu (no
    strain can spread) or m = 0 (no mutation)."""
    growth = beta - nu - mu
    if growth <= 0 or m <= 0:
        return 0.0
    found = minimize_scalar(lambda lam: (growth + 2.0 * m * (math.cosh(lam) - 1.0)) / lam,
                            bounds=(1e-6, 50.0), method="bounded", options={"xatol": 1e-12})
    return float(found.fun)


def strain_endemic_state(beta: float, nu: float, mu: float) -> tuple[float, float]:
    """The steady state (S, I) of one strain on its own (no mutation, no
    cross-immunity from other strains): S = (nu + mu) / beta and
    I = mu (1 - S) / (beta S) when beta > nu + mu, else (1, 0).  Own derivation
    from the source's Eqs. 1-2 set to zero with sigma_ii = 1."""
    if beta <= nu + mu:
        return 1.0, 0.0
    s = (nu + mu) / beta
    return s, (mu * (1.0 - s) / (beta * s) if mu > 0 else 0.0)


def _whole(spec: ModelSpec, p: dict[str, Any], name: str, least: int) -> int:
    value = float(p[name])
    if value != int(value) or value < least:
        raise ValueError(f"{spec.id}: {name} must be a whole number, {least} or more")
    return int(value)


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n = _whole(spec, p, "strains", 1)
    first = _whole(spec, p, "first_strain", 1)
    if first > n:
        raise ValueError(f"{spec.id}: first_strain must be one of the strains 1 to {n}")
    c = {k: float(p[k]) for k in ("beta", "nu", "mu", "m", "d", "initial_infectious")}
    for name in ("beta", "nu", "mu", "m", "d"):
        if c[name] < 0:
            raise ValueError(f"{spec.id}: {name} must not be negative")
    if not 0.0 < c["initial_infectious"] <= 1.0:
        raise ValueError(f"{spec.id}: initial_infectious is a share of the hosts: above 0, at most 1")
    return {**c, "n": n, "first": first, "sigma": cross_immunity(n, c["d"]),
            "mutation": c["m"] * mutation_matrix(n)}


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Everybody susceptible to every strain and a share ``initial_infectious``
    of the hosts infectious with strain ``first_strain``; or the 2 n values
    given (S_1 ... S_n, then I_1 ... I_n)."""
    n = shared["n"]
    if init.mode == "values":
        if init.values is None or len(init.values) != 2 * n:
            raise ValueError(f"initial values must be {2 * n} shares between 0 and 1: the susceptible "
                             f"share for each of the {n} strains, then the infectious share for each")
        y = np.asarray(init.values, np.float64)
        if np.any(y < 0) or np.any(y > 1):
            raise ValueError("initial values are shares of the hosts and must lie between 0 and 1")
    elif init.mode == "random":  # the mode of a run that says nothing about its start
        y = np.concatenate([np.ones(n), np.zeros(n)])
        y[n + shared["first"] - 1] = shared["initial_infectious"]
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "peak_t": [0.0], "peak_y": [float(y[n:].sum())]}, y


def strain_rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Right-hand side for the state (S_1 ... S_n, I_1 ... I_n)."""
    n = c["n"]
    s, i = y[:n], y[n:]
    force = c["beta"] * i
    return np.concatenate([c["mu"] - s * (c["sigma"] @ force) - c["mu"] * s,
                           (c["beta"] * s - c["nu"] - c["mu"]) * i + c["mutation"] @ i])


def _advance(y: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    sol = solve_ivp(strain_rhs, (t0, t1), y, method="DOP853", rtol=RTOL, atol=STRAIN_ATOL, args=(c,))
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")
    # the total infectious share at every step the solver took, for the count of clusters
    c["peak_t"].extend(float(v) for v in sol.t[1:])
    c["peak_y"].extend(float(v) for v in sol.y[c["n"]:, 1:].sum(axis=0))
    return np.asarray(sol.y[:, -1])


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    n = c["n"]
    s, i = y[:n], y[n:]
    total = float(i.sum())
    top = int(np.argmax(i))
    mean = float(np.arange(1, n + 1) @ i / total) if total > 0 else float("nan")
    return [total, mean, float(top + 1), float(i[top]), float(s.mean())]


def cluster_times(times: Arr, total: Arr) -> Arr:
    """Times at which the total infectious share has a maximum that counts as
    a cluster: it reaches ``PEAK_FRACTION`` of the largest maximum of the run
    and is separated from the next counted maximum, or from the start or the
    end of the run, by a fall to less than half its height.  Of several maxima
    not separated in this way the highest is taken."""
    if total.size < 3:
        return np.empty(0)
    inner = np.flatnonzero((total[1:-1] > total[:-2]) & (total[1:-1] >= total[2:])) + 1
    if not inner.size:
        return np.empty(0)
    kept: list[int] = []
    for k in inner[total[inner] >= PEAK_FRACTION * total[inner].max()]:
        if kept and total[kept[-1]:k + 1].min() > 0.5 * min(total[kept[-1]], total[k]):
            if total[k] > total[kept[-1]]:
                kept[-1] = int(k)
            continue
        kept.append(int(k))
    if len(kept) == 1:
        k = kept[0]
        if min(total[:k + 1].min(), total[k:].min()) > 0.5 * total[k]:
            kept = []
    return np.asarray(times[kept], np.float64)


def drift_speed(times: Arr, mean_strain: Arr, n: int) -> float:
    """Slope of a straight line fitted to the mean strain (weighted by the
    infectious shares) against time, the measure of the source's Fig. 3a, over
    the recorded times at which the mean strain lies inside ``FIT_RANGE`` of the
    line.  NaN when fewer than three such times were recorded."""
    low, high = 1.0 + FIT_RANGE[0] * (n - 1), 1.0 + FIT_RANGE[1] * (n - 1)
    use = np.flatnonzero((mean_strain >= low) & (mean_strain <= high))
    if use.size < 3:
        return float("nan")
    return float(np.polyfit(times[use], mean_strain[use], 1)[0])


def _summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    peaks = cluster_times(np.asarray(c["peak_t"]), np.asarray(c["peak_y"]))
    return {"strains": c["n"],
            "linear_wave_speed": strain_wave_speed(c["beta"], c["nu"], c["mu"], c["m"]),
            "drift_speed": drift_speed(times, arr[:, 1], c["n"]),
            "clusters": int(peaks.size),
            "mean_time_between_clusters": float(np.diff(peaks).mean()) if peaks.size > 1 else float("nan"),
            "peak_infectious_total": float(arr[:, 0].max())}


def _per_strain(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    return {"strain": np.arange(1, n + 1), "susceptible": y[:n].copy(), "infectious": y[n:].copy()}


SYSTEMS["multi-strain"] = OdeSystem(
    "none", strain_rhs,
    ("infectious_total", "mean_strain", "dominant_strain", "dominant_infectious", "mean_susceptible"),
    _series, _begin, _prepare, summary=_summary, events=_per_strain, advance=_advance)
