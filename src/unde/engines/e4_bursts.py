"""Two systems of differential equations, registered in
:data:`unde.engines.e4_ode.SYSTEMS` when this module is imported, and the
engine that runs them under the engine codes the registry gives their models
(E5 and E1; see :class:`FiledOdeEngine`).

``izhikevich-network``  the pulse-coupled network of spiking neurons of
Izhikevich (2003).  Neuron i has a membrane potential v_i (mV) and a recovery
variable u_i,

    dv/dt = 0.04 v^2 + 5 v + 140 - u + I,    du/dt = a (b v - u)      (Eqs. 1-2)

and when v reaches 30 mV it is reset: v <- c, u <- u + d (Eq. 3).  The firing
of neuron j changes the input of neuron i by the weight s_ij at once.  The
scheme is that of the program printed in the source's Section IV, line for
line, with its fixed step of 1 ms:

    1. every neuron draws its thalamic input, a normal variate times the
       strength of its kind;
    2. the neurons with v >= 30 have fired: v <- c, u <- u + d;
    3. the weights of the neurons that fired are added to the inputs;
    4. v is advanced by two Euler steps of 0.5 ms, then u by one of 1 ms.

The network is the program's too: ``n_excitatory`` excitatory and
``n_inhibitory`` inhibitory neurons, every neuron connected to every neuron
(itself included), the weight from an excitatory neuron uniform between 0 and
``excitatory_weight``, the weight from an inhibitory one uniform between
minus ``inhibitory_weight`` and 0.  Excitatory neuron i has
(c, d) = (c_e, d_e) + h (15, -6) r_i^2 and inhibitory neuron i has
(a, b) = (a_i, b_i) + h (0.08, -0.05) r_i, with r_i uniform on [0, 1] and h the
parameter ``heterogeneity`` (1 in the source).  There are no links to give:
the weights are drawn afresh for every realisation, in the order of the
program (the r of the excitatory neurons, the r of the inhibitory ones, the
weight matrix, then the inputs step by step).

``seiz``  the four compartments of the SEIZ model as written by Jin,
Dougherty, Saraf, Cao, Ramakrishnan (2013), Eq. 2, without a network:

    dS/dt = -beta S I / N - b S Z / N
    dE/dt = (1 - p) beta S I / N + (1 - l) b S Z / N - rho E I / N - eps E
    dI/dt = p beta S I / N + rho E I / N + eps E
    dZ/dt = l b S Z / N

with N = S + E + I + Z, which the equations keep constant.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeEngine, OdeSystem, Vec
from .stepped import generator


class FiledOdeEngine(OdeEngine):
    """The differential-equation engine under another engine code.

    The registry files some models whose source defines them by differential
    equations (or by a fixed-step scheme with resets) under a code other than
    E4.  :data:`unde.engines.RULE_ENGINES` holds one of these for each such
    code, for rules of kind ``ode``; it behaves exactly as the engine of E4.
    """

    def __init__(self, code: str) -> None:
        self.code = code


#: the largest network accepted: the weight matrix has N^2 entries
MAX_NEURONS = 3000
#: the step of the source's program, in milliseconds
STEP_MS = 1.0
#: potential at which a neuron has fired, in mV (Eq. 3)
PEAK = 30.0
#: the spikes of a single run are listed up to this number
MAX_LISTED_SPIKES = 1_000_000
#: spread of (c, d) over the excitatory and of (a, b) over the inhibitory neurons (Section IV)
_EXC_SPREAD = (15.0, -6.0)
_INH_SPREAD = (0.08, -0.05)


def izhikevich_step(v: Vec, u: Vec, a: Vec, b: Vec, current: Vec) -> None:
    """Step 4 of the scheme, in place: two Euler steps of 0.5 ms for v, one of
    1 ms for u (the last three lines of the loop of the source's program)."""
    v += 0.5 * (0.04 * v * v + 5.0 * v + 140.0 - u + current)
    v += 0.5 * (0.04 * v * v + 5.0 * v + 140.0 - u + current)
    u += a * (b * v - u)


def _whole(spec: ModelSpec, p: dict[str, Any], name: str) -> int:
    value = float(p[name])
    if value != int(value):
        raise ValueError(f"{spec.id}: {name} must be a whole number")
    return int(value)


def _izh_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    ne, ni = _whole(spec, p, "n_excitatory"), _whole(spec, p, "n_inhibitory")
    if not 1 <= ne + ni <= MAX_NEURONS:
        raise ValueError(f"{spec.id}: the number of neurons (excitatory plus inhibitory) must be "
                         f"from 1 to {MAX_NEURONS}")
    c = {name: float(p[name]) for name in (
        "excitatory_weight", "inhibitory_weight", "excitatory_input", "inhibitory_input",
        "constant_input", "heterogeneity", "a_excitatory", "b_excitatory", "c_excitatory",
        "d_excitatory", "a_inhibitory", "b_inhibitory", "c_inhibitory", "d_inhibitory")}
    for name in ("c_excitatory", "c_inhibitory"):
        if c[name] >= PEAK:
            raise ValueError(f"{spec.id}: {name} must be below the peak of {PEAK:g} mV")
    c.update(ne=ne, ni=ni, n=ne + ni)
    return c


def _izh_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Draw the neurons and the weights as the program does; v = -65, u = b v."""
    if init.mode != "random":
        raise ValueError(f"init mode {init.mode!r} is not available for this model: every neuron "
                         "starts at -65 mV, as in the source")
    ne, ni, n, h = shared["ne"], shared["ni"], shared["n"], shared["heterogeneity"]
    rng = generator(seed)
    re, ri = rng.random(ne), rng.random(ni)
    a = np.concatenate([np.full(ne, shared["a_excitatory"]), shared["a_inhibitory"] + h * _INH_SPREAD[0] * ri])
    b = np.concatenate([np.full(ne, shared["b_excitatory"]), shared["b_inhibitory"] + h * _INH_SPREAD[1] * ri])
    c = np.concatenate([shared["c_excitatory"] + h * _EXC_SPREAD[0] * re ** 2, np.full(ni, shared["c_inhibitory"])])
    d = np.concatenate([shared["d_excitatory"] + h * _EXC_SPREAD[1] * re ** 2, np.full(ni, shared["d_inhibitory"])])
    weights = np.concatenate([shared["excitatory_weight"] * rng.random((n, ne)),
                              -shared["inhibitory_weight"] * rng.random((n, ni))], axis=1)
    v = np.full(n, -65.0)
    strength = np.concatenate([np.full(ne, shared["excitatory_input"]), np.full(ni, shared["inhibitory_input"])])
    ctx = {**shared, "rng": rng, "a": a, "b": b, "c": c, "d": d, "weights": weights, "u": b * v,
           "strength": strength, "k": 0, "spikes": np.zeros(n, np.int64), "interval": (0, 0, 0),
           "spike_step": [], "spike_neuron": [], "listed": 0}
    return ctx, v


def _izh_advance(v: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    """Steps k, k + 1, ... up to the whole number of milliseconds nearest to t1."""
    k1 = round(t1 / STEP_MS)
    u, rng, weights, ne = c["u"], c["rng"], c["weights"], c["ne"]
    fired_e = fired_i = 0
    for k in range(c["k"], k1):
        current = c["strength"] * rng.standard_normal(c["n"]) + c["constant_input"]
        fired = np.flatnonzero(v >= PEAK)
        if fired.size:
            v[fired] = c["c"][fired]
            u[fired] += c["d"][fired]
            current += weights[:, fired].sum(axis=1)
            c["spikes"][fired] += 1
            n_e = int(np.searchsorted(fired, ne))
            fired_e += n_e
            fired_i += fired.size - n_e
            if c["listed"] < MAX_LISTED_SPIKES:
                c["spike_step"].append(np.full(fired.size, k + 1, np.int64))
                c["spike_neuron"].append(fired)
                c["listed"] += fired.size
        izhikevich_step(v, u, c["a"], c["b"], current)
    c["interval"] = (fired_e, fired_i, max(k1 - c["k"], 0))
    c["k"] = max(c["k"], k1)
    return v


def _hz(spikes: float, neurons: int, steps: float) -> float:
    return 1000.0 * spikes / (neurons * steps * STEP_MS) if neurons and steps else 0.0


def _izh_series(v: Vec, c: dict[str, Any]) -> list[float]:
    """Firing rates over the steps since the last row, in spikes per neuron per
    second; the mean potential with every value above the peak counted as the
    peak (the source's Fig. 3 draws its spikes that way)."""
    fired_e, fired_i, steps = c["interval"]
    return [_hz(fired_e, c["ne"], steps), _hz(fired_i, c["ni"], steps), float(np.minimum(v, PEAK).mean())]


def _izh_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    ne, steps, spikes = c["ne"], c["k"], c["spikes"]
    return {"mean_rate_excitatory": _hz(float(spikes[:ne].sum()), ne, steps),
            "mean_rate_inhibitory": _hz(float(spikes[ne:].sum()), c["ni"], steps),
            "mean_rate": _hz(float(spikes.sum()), c["n"], steps),
            "spikes": float(spikes.sum())}


def _izh_events(v: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    """Per neuron: its kind and parameters, its number of spikes and its state;
    and the list of spikes (time in ms and neuron), the first million of them.

    A spike is listed at the step in which the program finds v >= 30, as the
    program's ``firings`` does, counting the steps from 1.
    """
    kind = np.concatenate([np.zeros(c["ne"], np.int64), np.ones(c["ni"], np.int64)])
    empty = np.zeros(0, np.int64)
    return {"inhibitory": kind, "a": c["a"].copy(), "b": c["b"].copy(), "c": c["c"].copy(),
            "d": c["d"].copy(), "spikes": c["spikes"].copy(), "potential": v.copy(),
            "recovery": c["u"].copy(),
            "spike_time": STEP_MS * np.concatenate([empty, *c["spike_step"]]),
            "spike_neuron": np.concatenate([empty, *c["spike_neuron"]])}


def _izh_rhs(t: float, v: Vec, c: dict[str, Any]) -> Vec:
    raise RuntimeError("the network of spiking neurons is advanced by the fixed-step scheme of its source")


SYSTEMS["izhikevich-network"] = OdeSystem(
    "none", _izh_rhs, ("rate_excitatory", "rate_inhibitory", "mean_potential"), _izh_series,
    _izh_begin, _izh_prepare, summary=_izh_summary, events=_izh_events, advance=_izh_advance)


# --------------------------------------------------------------------- SEIZ
_SEIZ_START = ("susceptible_0", "exposed_0", "infected_0", "skeptic_0")


def _seiz_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c = {name: float(p[name]) for name in ("contact_rate", "skeptic_contact_rate", "exposed_contact_rate",
                                           "incubation_rate", "adoption_probability",
                                           "skeptic_probability", *_SEIZ_START)}
    if not sum(c[name] for name in _SEIZ_START) > 0:
        raise ValueError(f"{spec.id}: the population (the sum of the four initial numbers) must be positive")
    return c


def _seiz_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    if init.mode == "random":  # the mode of a run that says nothing about its start
        y = np.array([shared[name] for name in _SEIZ_START])
    elif init.mode == "values":
        if init.values is None or len(init.values) != 4 or min(init.values) < 0 or not sum(init.values) > 0:
            raise ValueError("initial values: the numbers of susceptible, exposed, infected and "
                             "skeptic individuals, none negative and not all zero")
        y = np.asarray(init.values, np.float64)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "population": float(y.sum())}, y


def _seiz(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 2a-2d of the source."""
    s, e, i, z = y
    n, p, ell = c["population"], c["adoption_probability"], c["skeptic_probability"]
    by_infected = c["contact_rate"] * s * i / n
    by_skeptic = c["skeptic_contact_rate"] * s * z / n
    adopt = c["exposed_contact_rate"] * e * i / n + c["incubation_rate"] * e
    return np.array([-by_infected - by_skeptic,
                     (1.0 - p) * by_infected + (1.0 - ell) * by_skeptic - adopt,
                     p * by_infected + adopt,
                     ell * by_skeptic])


def _seiz_series(y: Vec, c: dict[str, Any]) -> list[float]:
    return [float(x) for x in y]


def _seiz_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    from ..analytic_bursts import seiz_exposed_ratio
    out: dict[str, Any] = {"population": c["population"], "peak_exposed": float(arr[:, 1].max()),
                           "final_infected_share": float(arr[-1, 2] / c["population"])}
    if c["exposed_contact_rate"] + c["incubation_rate"] > 0:
        out["exposed_ratio"] = seiz_exposed_ratio(
            c["contact_rate"], c["skeptic_contact_rate"], c["exposed_contact_rate"],
            c["incubation_rate"], c["adoption_probability"], c["skeptic_probability"])
    return out


SYSTEMS["seiz"] = OdeSystem("none", _seiz, ("susceptible", "exposed", "infected", "skeptic"),
                            _seiz_series, _seiz_begin, _seiz_prepare, summary=_seiz_summary)
