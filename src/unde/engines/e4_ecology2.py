"""Two systems of differential equations, registered in
:data:`unde.engines.e4_ode.SYSTEMS` when this module is imported.

``patch-occupancy``  the number N of local populations among T sites that can
support one (Levins 1969, Eq. 1): new populations are founded at the rate
m N (1 - N/T) and existing ones die out at the rate E N,

    dN/dt = m N (1 - N/T) - E N.

``macroparasite``  the numbers H of hosts and P of parasites of a mixed
population (Anderson and May 1978).  A host with i parasites dies at the rate
b + alpha i (or b + alpha i^2), so the equations hold the second (and third)
moment of i, which the source closes by assuming a distribution of the
parasites among the hosts with mean m = P/H (its Appendix 1):
E(i^2) = q2 m^2 + m and E(i^3) = q3 m^3 + 3 q2 m^2 + m.  With h = H/(H0 + H):

    linear (Basic model, model A; Eqs. 7, 8, 9, 13)
        dH/dt = (a - b) H - alpha P
        dP/dt = lambda P h - (b + mu) P - alpha H E(i^2)
    quadratic (model B; Eqs. 18, 19)
        dH/dt = (a - b) H - alpha H E(i^2)
        dP/dt = lambda P h - (b + mu) P - alpha H E(i^3)
    crowding (model C; Eqs. 7, 20)
        dH/dt = (a - b) H - alpha P
        dP/dt = lambda P h - b P - (mu + alpha) H E(i^2)

The equations are integrated in the variables ln H and m = P/H, in which they
have no division by H and the number of hosts cannot become negative:

    d(ln H)/dt = (dH/dt)/H,      dm/dt = m [ (dP/dt)/P - (dH/dt)/H ].
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_ecology2 import (
    DISTRIBUTIONS,
    VARIANTS,
    levins_equilibrium,
    macroparasite_equilibrium,
    macroparasite_moment_factors,
    macroparasite_threshold,
)
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec

#: a run of the host-parasite system ends with the reason ``size-limit`` when
#: the number of hosts reaches this (hosts that the parasite does not regulate
#: grow exponentially: the source's equations hold no other limit) ...
MAX_HOSTS = 1e12
#: ... or when the mean number of parasites per host reaches this (with
#: under-dispersed parasites it can become infinite in a finite time)
MAX_BURDEN = 1e9


# ------------------------------------------------------ patch occupancy
def _patch_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c = {name: float(p[name]) for name in ("migration", "extinction", "sites", "occupied_0")}
    if not c["sites"] > 0:
        raise ValueError(f"{spec.id}: sites must be greater than 0")
    if c["occupied_0"] > c["sites"]:
        raise ValueError(f"{spec.id}: occupied_0 must not exceed sites (no more local populations "
                         "than sites that can support one)")
    return c


def _patch_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    if init.mode == "random":  # the mode of a run that says nothing about its start
        n0 = shared["occupied_0"]
    elif init.mode == "values":
        if init.values is None or len(init.values) != 1 or not 0.0 <= init.values[0] <= shared["sites"]:
            raise ValueError("initial values: one number between 0 and sites, the number of local "
                             "populations at the start")
        n0 = float(init.values[0])
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return shared, np.array([n0])


def _patch(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 1 of the source."""
    n = float(y[0])
    return np.array([c["migration"] * n * (1.0 - n / c["sites"]) - c["extinction"] * n])


def _patch_series(y: Vec, c: dict[str, Any]) -> list[float]:
    n = float(y[0])
    return [n, n / c["sites"]]


def _patch_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    return {"equilibrium_occupied": levins_equilibrium(c["migration"], c["extinction"], c["sites"]),
            "start_occupied": float(arr[0, 0])}


SYSTEMS["patch-occupancy"] = OdeSystem(
    "none", _patch, ("occupied", "occupied_share"), _patch_series, _patch_begin, _patch_prepare,
    summary=_patch_summary)


# ---------------------------------------------- host-parasite models
_RATES = ("host_birth", "host_death", "pathogenicity", "parasite_birth", "parasite_death",
          "transmission", "clumping")


def _parasite_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c: dict[str, Any] = {name: float(p[name]) for name in (*_RATES, "hosts_0", "parasites_0")}
    variant, distribution = str(p["form"]), str(p["distribution"])
    if variant not in VARIANTS:
        raise ValueError(f"{spec.id}: form must be one of {', '.join(VARIANTS)}")
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"{spec.id}: distribution must be one of {', '.join(DISTRIBUTIONS)}")
    if distribution != "poisson" and not c["clumping"] > 0:
        raise ValueError(f"{spec.id}: clumping must be greater than 0")
    if distribution == "positive-binomial" and c["clumping"] < 1:
        raise ValueError(f"{spec.id}: clumping must be at least 1 for the positive binomial "
                         "distribution (there it is the largest number of parasites a host can carry)")
    if not c["hosts_0"] > 0:
        raise ValueError(f"{spec.id}: hosts_0 must be greater than 0")
    c["variant"], c["distribution"] = variant, distribution
    c["q2"], c["q3"] = macroparasite_moment_factors(distribution, c["clumping"])
    return c


def _parasite_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The state is (ln H, P/H)."""
    if init.mode == "random":  # the mode of a run that says nothing about its start
        hosts, parasites = shared["hosts_0"], shared["parasites_0"]
    elif init.mode == "values":
        v = init.values
        if v is None or len(v) != 2 or not 0 < v[0] < MAX_HOSTS or v[1] < 0 or v[1] >= MAX_BURDEN * v[0]:
            raise ValueError("initial values: the number of hosts (greater than 0) and the number of "
                             "parasites (not negative)")
        hosts, parasites = float(v[0]), float(v[1])
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return shared, np.array([math.log(hosts), parasites / hosts])


def _parasite(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """The source's equations in the variables u = ln H and m = P/H."""
    u, m = float(y[0]), float(y[1])
    a, b, alpha, mu = c["host_birth"], c["host_death"], c["pathogenicity"], c["parasite_death"]
    q2, q3 = c["q2"], c["q3"]
    # lambda H/(H0 + H), Eq. 3; written so that a large H does not overflow
    gain = c["parasite_birth"] / (1.0 + c["transmission"] * math.exp(-u))
    second = q2 * m + 1.0                       # E(i^2)/m
    if c["variant"] == "quadratic":
        host = a - b - alpha * m * second                              # Eq. 18 over H
        parasite = gain - (mu + b) - alpha * (q3 * m * m + 3.0 * q2 * m + 1.0)   # Eq. 19 over P
    elif c["variant"] == "crowding":
        host = a - b - alpha * m                                       # Eq. 7 over H
        parasite = gain - b - (mu + alpha) * second                    # Eq. 20 over P
    else:
        host = a - b - alpha * m                                       # Eq. 7 over H
        parasite = gain - (b + mu) - alpha * second                    # Eq. 8 over P
    return np.array([host, m * (parasite - host)])


def _parasite_limit(t: float, y: Vec, c: dict[str, Any]) -> float:
    return min(math.log(MAX_HOSTS) - float(y[0]), MAX_BURDEN - float(y[1]))


def _parasite_series(y: Vec, c: dict[str, Any]) -> list[float]:
    hosts, burden = math.exp(float(y[0])), float(y[1])
    return [hosts, burden * hosts, burden]


def _parasite_summary(arr: NDArray[np.float64], times: NDArray[np.float64],
                      c: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"peak_hosts": float(arr[:, 0].max()), "peak_parasites": float(arr[:, 1].max()),
                           "late_hosts_range": float(np.ptp(arr[arr.shape[0] // 2:, 0]))}
    rates = [c[name] for name in _RATES]
    if rates[0] > rates[1] and rates[2] > 0:
        out["regulation_threshold"] = macroparasite_threshold(
            c["variant"], c["distribution"], rates[0], rates[1], rates[2], rates[4], rates[6])
        point = macroparasite_equilibrium(c["variant"], c["distribution"], *rates)
        if point is not None:
            out["equilibrium_hosts"], out["equilibrium_parasites"] = point
    return out


SYSTEMS["macroparasite"] = OdeSystem(
    "none", _parasite, ("hosts", "parasites", "mean_burden"), _parasite_series, _parasite_begin,
    _parasite_prepare, summary=_parasite_summary, limit=_parasite_limit)

__all__ = ["MAX_BURDEN", "MAX_HOSTS"]
