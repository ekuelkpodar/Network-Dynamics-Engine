"""Two systems of engine E4: a law of mortality and a model of wealth.

* ``gompertz``: the number of persons living at each age when the death rate
  per person grows geometrically with age (Gompertz 1825, Art. 5).  One
  equation, no network, no randomness.
* ``bouchaud-mezard``: the wealth of every node of a network, multiplied by a
  random return and exchanged with the node's neighbours (Bouchaud and Mezard
  2000, Eq. 2).  A stochastic differential equation in the Stratonovich sense;
  it is integrated with the fixed-step Heun scheme of :mod:`unde.engines.sde`.

The systems are registered in :data:`unde.engines.e4_ode.SYSTEMS`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec
from .stepped import generator

Arr = NDArray[np.float64]
_LN10 = math.log(10.0)


# ------------------------------------------------------------- Gompertz
def gompertz_living(age: Any, log_d: float, loglog_g: float, log_q: float) -> Arr:
    """L_x = d g^(q^x) from the three logarithms Gompertz prints for a table:
    log10 L_x = log_d - 10^(loglog_g + x log_q), with log_d = log10 d,
    loglog_g = log10(-log10 g) and log_q = log10 q (Gompertz 1825, Art. 12)."""
    x = np.asarray(age, np.float64)
    return np.asarray(10.0 ** (log_d - 10.0 ** (loglog_g + x * log_q)))


def _gompertz_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    log_d, loglog_g, log_q = float(p["log_d"]), float(p["loglog_g"]), float(p["log_q"])
    age = float(p["start_age"])
    # L = exp(ln d - b e^(c x)) with b = -ln g > 0 and c = ln q
    return {"log_d": log_d, "loglog_g": loglog_g, "log_q": log_q, "start_age": age,
            "b": 10.0 ** loglog_g * _LN10, "c": log_q * _LN10}


def _gompertz_rate(age: float, c: dict[str, Any]) -> float:
    """Deaths per person per unit of age at ``age``: Gompertz's a q^x, with
    a = (-ln g)(ln q).  Negative when q < 1: the number then grows."""
    return float(c["b"] * c["c"] * math.exp(c["c"] * age))


def _gompertz_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The number living at the starting age: the formula's, or the one given.

    The second state is the age itself (dx/dt = 1), so that what is recorded
    can be computed from the state alone.
    """
    age = shared["start_age"]
    if init.mode == "random":  # the mode of a run that says nothing about its start
        living = float(gompertz_living(age, shared["log_d"], shared["loglog_g"], shared["log_q"]))
    elif init.mode == "values":
        if init.values is None or len(init.values) != 1 or not init.values[0] > 0:
            raise ValueError("initial values must be one positive number: the number living at the starting age")
        living = float(init.values[0])
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "living_0": living}, np.array([living, age])


def _gompertz(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """dL/dx = -a q^x L (Art. 5: 'a L_x q^x' is the fluxion of the number of deaths)."""
    return np.array([-_gompertz_rate(float(y[1]), c) * y[0], 1.0])


def _gompertz_series(y: Vec, c: dict[str, Any]) -> list[float]:
    rate = _gompertz_rate(float(y[1]), c)
    return [float(y[0]), rate, rate * float(y[0])]


def _gompertz_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    return {"end_age": c["start_age"] + float(times[-1]), "survival": float(arr[-1, 0] / c["living_0"])}


SYSTEMS["gompertz"] = OdeSystem(
    "none", _gompertz, ("living", "mortality", "deaths"), _gompertz_series, _gompertz_begin,
    _gompertz_prepare, summary=_gompertz_summary)


# ------------------------------------------------------ Bouchaud-Mezard
#: largest product of the step with a rate of the model that the integrator accepts
MAX_STEP_RATE = 0.5


def _wealth_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n = graph.n_nodes
    if n < 2:
        raise ValueError(f"{spec.id}: needs a network with at least two nodes")
    rate, sigma, dt = float(p["J"]), float(p["sigma"]), float(p["dt"])
    if not dt > 0:
        raise ValueError(f"{spec.id}: dt must be positive")
    scale = {"none": 1.0, "size": 1.0 / n, "mean-degree": n / max(2.0 * graph.n_edges, 1.0)}
    k = rate * scale[p["normalisation"]]
    # all pairs linked with weight 1: the sum over neighbours is a sum over everyone
    complete = graph.weights is None and graph.n_edges == n * (n - 1) // 2
    adjacency = None if complete else graph.to_scipy().tocsr()
    strength = np.full(n, n - 1.0) if adjacency is None else np.asarray(adjacency.sum(axis=1)).ravel()
    fastest = max(2.0 * sigma * sigma, k * float(strength.max()), abs(float(p["m"])))
    if fastest * dt > MAX_STEP_RATE:
        raise ValueError(
            f"{spec.id}: the step dt = {dt:g} is too long for these rates (the largest of 2 sigma^2, "
            f"|m| and the exchange rate of the best connected node is {fastest:.3g} per unit time); "
            f"lower dt to {MAX_STEP_RATE / fastest:.3g} or less")
    return {"n": n, "k": k, "complete": complete, "adjacency": adjacency, "strength": strength,
            "m": float(p["m"]), "amplitude": math.sqrt(2.0) * sigma, "dt": dt}


def _wealth_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Equal wealth 1 for everyone, or the wealths given.  The generator of the
    realisation drives the random returns."""
    n = shared["n"]
    if init.mode == "random":  # the mode of a run that says nothing about its start
        wealth = np.ones(n)
    elif init.mode == "values":
        if init.values is None or len(init.values) != n:
            raise ValueError(f"initial wealths need one value per node ({n})")
        wealth = np.asarray(init.values, np.float64)
        if np.any(wealth < 0) or not float(wealth.sum()) > 0:
            raise ValueError("initial wealths must be non-negative and not all zero")
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "rng": generator(seed), "wealth_0": float(wealth.mean())}, wealth


def _wealth(t: float, w: Vec, c: dict[str, Any]) -> Vec:
    """m W_i + sum_j J_ij (W_j - W_i) for symmetric J_ij = k A_ij: the mean of
    the random return and the exchange terms of Eq. (2)."""
    received = w.sum() - w if c["complete"] else c["adjacency"] @ w
    return np.asarray(c["m"] * w + c["k"] * (received - c["strength"] * w))


def _wealth_noise(t: float, w: Vec, c: dict[str, Any]) -> Vec:
    """sqrt(2) sigma W_i: eta_i - m is a white noise of variance 2 sigma^2."""
    return np.asarray(c["amplitude"] * w)


def gini(values: Vec) -> float:
    """Gini coefficient of non-negative numbers: 0 when all are equal, close to 1
    when one holds everything."""
    v = np.sort(np.asarray(values, np.float64))
    n, total = v.size, float(v.sum())
    if total <= 0:
        return 0.0
    return float(2.0 * (np.arange(1, n + 1) @ v) / (n * total) - (n + 1.0) / n)


def _wealth_series(w: Vec, c: dict[str, Any]) -> list[float]:
    share = w / w.sum()
    return [float(w.mean()), float(share @ share), float(share.max()), gini(w)]


def _wealth_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    late = arr[arr.shape[0] // 2:]
    elapsed = float(times[-1])
    growth = math.log(arr[-1, 0] / c["wealth_0"]) / elapsed if elapsed > 0 and arr[-1, 0] > 0 else math.nan
    return {"late_mean_Y2": float(late[:, 1].mean()), "late_mean_gini": float(late[:, 3].mean()),
            "growth_rate": growth}


def _wealth_node(w: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    return {"wealth": w.copy(), "relative_wealth": w / w.mean()}


SYSTEMS["bouchaud-mezard"] = OdeSystem(
    "static", _wealth, ("mean_wealth", "Y2", "largest_share", "gini"), _wealth_series, _wealth_begin,
    _wealth_prepare, summary=_wealth_summary, node=_wealth_node, noise=_wealth_noise)
