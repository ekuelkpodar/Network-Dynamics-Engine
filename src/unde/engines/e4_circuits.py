"""Two systems of engine E4, registered in :data:`unde.engines.e4_ode.SYSTEMS`
when this module is imported.

``repressilator``  three genes in a ring, each repressing the next (Elowitz and
Leibler 2000, Box 1).  With m_i the mRNA and p_i the protein of gene i
(i = lacI, tetR, cI) and j the gene before i in the ring (j = cI, lacI, tetR),

    dm_i/dt = -m_i + alpha / (1 + p_j^n) + alpha0,
    dp_i/dt = -beta (p_i - m_i).

Time is in mRNA lifetimes, proteins in units of K_M (the number of repressors
that half-represses a promoter), mRNA in units of the proteins one transcript
gives.  Integrated by the engine's DOP853; the maxima and minima of the first
protein are located between the recorded times to give the period.

``synfire-chain``  groups of leaky integrate-and-fire neurons in a row, every
neuron of a group projecting to every neuron of the next (Diesmann, Gewaltig
and Aertsen 1999, Methods and Fig. 1).  The potential V of a neuron, counted
from rest, obeys

    tau_m dV/dt = -V + i(t),

where every arriving spike adds to i an alpha function, J (t / tau_a)
exp(1 - t / tau_a), with a positive sign for an excitatory and a negative
sign for an inhibitory spike, and J and tau_a such that one spike raises the
potential by ``psp_amplitude`` at ``psp_time_to_peak``.  A neuron whose
potential is at or above the threshold at the end of a time step fires: its
spike reaches the next group ``delay`` later, its potential is put to the
reset value and held there for the refractory time.  Besides the spikes of the
group before it, every neuron receives independent Poisson spikes from
``excitatory_synapses`` and ``inhibitory_synapses`` background cells firing at
fixed rates.  The run is started by a pulse packet: ``packet_spikes`` spike
times drawn from a Gaussian of standard deviation ``packet_dispersion``
around ``packet_time``, each delivered to every neuron of the first group.

Between spikes the equations are linear and are advanced exactly over a time
step (the matrix exponential of the three linear equations per neuron); spike
times, arrivals and threshold crossings sit on the grid of the time step, as
in the source (0.1 ms).  The source also gives its neuron a relative
refractoriness "modelled by K-conductances" without saying how; it is not in
this model (see the spec's notes).  Before time 0 the network runs for
``warm_up`` with background input alone, so that the potentials start from
their stationary spread.  This system integrates itself through the engine's
``advance`` hook; a run that would take more than :data:`MAX_WORK` units of
work (a step costs one unit per neuron plus :data:`STEP_COST`) ends with the
reason ``size-limit``, and so does a run that has recorded more than
:data:`MAX_SPIKES` spikes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ..analytic_circuits import alpha_psp_peak, alpha_psp_time_constant
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec
from .stepped import generator

GENES = ("lacI", "tetR", "cI")


# ------------------------------------------------------------ repressilator
def _rep_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    alpha, alpha0, beta, hill = (float(p[k]) for k in ("alpha", "alpha0", "beta", "hill"))
    if alpha < 0 or alpha0 < 0:
        raise ValueError(f"{spec.id}: alpha and alpha0 must not be negative")
    if not (beta > 0 and hill > 0):
        raise ValueError(f"{spec.id}: beta and hill must be positive")
    start = []
    for name in ("initial_mrna", "initial_protein"):
        values = np.atleast_1d(np.asarray(p[name], np.float64))
        if values.size != 3 or np.any(values < 0) or not np.all(np.isfinite(values)):
            raise ValueError(f"{spec.id}: {name} needs three values that are not negative, one per "
                             "gene (lacI, tetR, cI)")
        start.append(values)
    return {"alpha": alpha, "alpha0": alpha0, "beta": beta, "hill": hill,
            "start": np.concatenate(start)}


def _rep_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    if init.mode == "values":
        if init.values is None or len(init.values) != 6 or min(init.values) < 0:
            raise ValueError("initial values: the three mRNA levels, then the three protein levels "
                             "(lacI, tetR, cI), none negative")
        y = np.asarray(init.values, np.float64).copy()
    elif init.mode == "random":
        y = shared["start"].copy()
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    # what ``_rep_track`` keeps: the last two samples of the first protein and its extremes
    return {**shared, "tail_t": [0.0], "tail_p": [float(y[3])], "maxima": [], "minima": []}, y


def _rep_rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    m, p = y[:3], y[3:]
    # the gene before lacI, tetR, cI in the ring: cI, lacI, tetR.  A level a hair below zero
    # (rounding) is taken as zero so that the power is defined for every n
    repressor = np.maximum(np.roll(p, 1), 0.0)
    return np.concatenate([-m + c["alpha"] / (1.0 + repressor ** c["hill"]) + c["alpha0"],
                           -c["beta"] * (p - m)])


def _rep_series(y: Vec, c: dict[str, Any]) -> list[float]:
    return [float(x) for x in y]


#: an extreme of the first protein counts only if it differs from the one before
#: it by more than this fraction of its size (below it, rounding makes extremes)
_REAL = 1e-7


def _rep_track(times: Vec, states: NDArray[np.float64], c: dict[str, Any]) -> None:
    """Locate the maxima and minima of the first protein: wherever a sample is
    above (below) both its neighbours, at the vertex of the parabola through
    the three."""
    t = np.concatenate([c["tail_t"], times])
    p = np.concatenate([c["tail_p"], states[3]])
    keep = np.concatenate([[True], np.diff(t) > 0])   # the end of one interval is the start of the next
    t, p = t[keep], p[keep]
    for k in range(1, t.size - 1):
        up = p[k] > p[k - 1] and p[k] >= p[k + 1]
        down = p[k] < p[k - 1] and p[k] <= p[k + 1]
        if not (up or down):
            continue
        coeff = np.polyfit(t[k - 1:k + 2] - t[k], p[k - 1:k + 2], 2)
        at = -coeff[1] / (2.0 * coeff[0]) if coeff[0] != 0 else 0.0
        value = float(np.polyval(coeff, at))
        mine, other = (c["maxima"], c["minima"]) if up else (c["minima"], c["maxima"])
        if other and abs(value - other[-1][1]) <= _REAL * (1.0 + abs(value)):
            continue
        mine.append((float(t[k] + at), value))
    c["tail_t"], c["tail_p"] = [float(x) for x in t[-2:]], [float(x) for x in p[-2:]]


def _rep_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    """Period: the mean of the last three intervals between maxima of the first
    protein (fewer if there are fewer; 0 without two maxima)."""
    peaks = [t for t, _ in c["maxima"]]
    gaps = np.diff(peaks)[-3:]
    last_peak = c["maxima"][-1][1] if c["maxima"] else float(arr[-1, 3])
    last_trough = c["minima"][-1][1] if c["minima"] else float(arr[-1, 3])
    return {"period": float(gaps.mean()) if gaps.size else 0.0, "last_peak_p_lacI": last_peak,
            "last_trough_p_lacI": last_trough, "maxima_p_lacI": float(len(peaks))}


SYSTEMS["repressilator"] = OdeSystem(
    "none", _rep_rhs, (*(f"m_{g}" for g in GENES), *(f"p_{g}" for g in GENES)), _rep_series,
    _rep_begin, _rep_prepare, summary=_rep_summary, track=_rep_track)


# ------------------------------------------------------------ synfire chain
#: the largest network accepted
MAX_NEURONS = 20_000
#: work after which a run ends with the reason ``size-limit`` (some 20 seconds): a
#: time step costs one unit per neuron plus ``STEP_COST``, its fixed overhead
MAX_WORK = 100_000_000
STEP_COST = 500
#: recorded spikes after which a run ends with the reason ``size-limit``
MAX_SPIKES = 5_000_000
#: the largest pulse packet accepted
MAX_PACKET = 1_000_000
#: a volley that holds at least this fraction of its group counts as a volley that travels
PASSED = 0.5


def _whole(spec: ModelSpec, p: dict[str, Any], name: str) -> int:
    value = float(p[name])
    if value != int(value):
        raise ValueError(f"{spec.id}: {name} must be a whole number")
    return int(value)


def _syn_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    w, groups, spikes = (_whole(spec, p, k) for k in ("group_size", "groups", "packet_spikes"))
    n_exc, n_inh = (_whole(spec, p, k) for k in ("excitatory_synapses", "inhibitory_synapses"))
    if w < 1 or groups < 1 or w * groups > MAX_NEURONS:
        raise ValueError(f"{spec.id}: group_size and groups must be at least 1 and their product at "
                         f"most {MAX_NEURONS}")
    if spikes < 0 or n_exc < 0 or n_inh < 0:
        raise ValueError(f"{spec.id}: packet_spikes and the numbers of synapses must not be negative")
    if spikes > MAX_PACKET:
        raise ValueError(f"{spec.id}: packet_spikes must be at most {MAX_PACKET}")
    tau, dt = float(p["membrane_time"]), float(p["time_step"])
    rest, threshold, reset = float(p["resting_potential"]), float(p["threshold"]), float(p["reset_potential"])
    if not (tau > 0 and dt > 0):
        raise ValueError(f"{spec.id}: membrane_time and time_step must be positive")
    if not threshold > rest:
        raise ValueError(f"{spec.id}: threshold must be above the resting potential")
    if not reset < threshold:
        raise ValueError(f"{spec.id}: reset_potential must be below the threshold")
    amplitude, to_peak = float(p["psp_amplitude"]), float(p["psp_time_to_peak"])
    try:
        tau_a = alpha_psp_time_constant(tau, to_peak)
    except ValueError as err:
        raise ValueError(f"{spec.id}: psp_time_to_peak: {err}") from None
    numbers = {k: float(p[k]) for k in ("refractory", "delay", "excitatory_rate", "inhibitory_rate",
                                        "packet_dispersion", "packet_time", "warm_up", "volley_window")}
    for name, value in numbers.items():
        if value < 0:
            raise ValueError(f"{spec.id}: {name} must not be negative")
    if amplitude < 0:
        raise ValueError(f"{spec.id}: psp_amplitude must not be negative")
    delay_steps = round(numbers["delay"] / dt)
    if delay_steps < 1:
        raise ValueError(f"{spec.id}: delay must be at least one time_step")
    if not numbers["volley_window"] > 0:
        raise ValueError(f"{spec.id}: volley_window must be positive")
    # state per neuron (y1, y2, V): dy1/dt = -y1/tau_a, dy2/dt = y1 - y2/tau_a, tau dV/dt = -V + y2.
    # A spike adds `jump` to y1, which gives the current y2 = jump t exp(-t/tau_a)
    generator_matrix = np.array([[-1.0 / tau_a, 0.0, 0.0], [1.0, -1.0 / tau_a, 0.0], [0.0, 1.0 / tau, -1.0 / tau]])
    _t, unit_peak = alpha_psp_peak(tau, tau_a)
    return {"w": w, "groups": groups, "n": w * groups, "packet": spikes, "dt": dt,
            "propagator": expm(generator_matrix * dt), "jump": amplitude * math.e / (unit_peak * tau_a),
            "tau_a": tau_a, "rest": rest, "theta": threshold - rest, "reset": reset - rest,
            "refractory_steps": round(numbers["refractory"] / dt), "delay_steps": delay_steps,
            # mean number of background spikes per neuron and step (rates in spikes per second)
            "exc": n_exc * numbers["excitatory_rate"] * dt / 1000.0,
            "inh": n_inh * numbers["inhibitory_rate"] * dt / 1000.0,
            "sigma": numbers["packet_dispersion"], "packet_time": numbers["packet_time"],
            "warm_steps": round(numbers["warm_up"] / dt), "delay": numbers["delay"],
            "window": numbers["volley_window"]}


def _syn_steps(c: dict[str, Any], first: int, last: int) -> None:
    """Steps ``first`` ... ``last - 1``; step k takes the network from time k dt to (k + 1) dt."""
    pr, jump, w, groups = c["propagator"], c["jump"], c["w"], c["groups"]
    y1, y2, v, hold, rng = c["y1"], c["y2"], c["v"], c["hold"], c["rng"]
    ring, arrive = c["ring"], c["arrivals"]
    size, n = ring.shape[0], c["n"]
    for k in range(first, last):
        slot = (k + 1) % size
        # spikes that arrive at the end of this step: background, the group before, the packet
        kicks = np.zeros(n, np.int64)
        if c["exc"] > 0:
            kicks += rng.poisson(c["exc"], n)
        if c["inh"] > 0:
            kicks -= rng.poisson(c["inh"], n)
        incoming = ring[slot]
        incoming[0] += arrive.get(k + 1, 0)
        if incoming.any():
            kicks += np.repeat(incoming, w)
        ring[slot] = 0
        y1n = pr[0, 0] * y1
        y2n = pr[1, 0] * y1 + pr[1, 1] * y2
        vn = pr[2, 0] * y1 + pr[2, 1] * y2 + pr[2, 2] * v
        y1[:], y2[:], v[:] = y1n + jump * kicks, y2n, vn
        held = hold > 0
        v[held] = c["reset"]
        hold[held] -= 1
        fired = np.flatnonzero(v >= c["theta"])
        if fired.size:
            v[fired] = c["reset"]
            hold[fired] = c["refractory_steps"]
            per_group = np.bincount(fired // w, minlength=groups)
            # a spike of group g reaches group g + 1 one delay later
            ring[(k + 1 + c["delay_steps"]) % size, 1:] += per_group[:-1]
            if k + 1 > 0:  # spikes of the warm-up are not recorded
                c["spike_step"].append(np.full(fired.size, k + 1, np.int64))
                c["spike_neuron"].append(fired)
                c["new_spikes"] += int(fired.size)
    c["k"] = last


def _syn_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    if init.mode != "random":
        raise ValueError(f"init mode {init.mode!r} is not available for this model: the run is "
                         "started by the pulse packet (packet_spikes, packet_dispersion)")
    rng = generator(seed)
    n, dt = shared["n"], shared["dt"]
    # the packet: spike times from a Gaussian, put on the grid; none before the first recorded step
    times = rng.normal(shared["packet_time"], shared["sigma"], shared["packet"]) if shared["sigma"] > 0 \
        else np.full(shared["packet"], shared["packet_time"])
    steps = np.maximum(np.rint(times / dt).astype(np.int64), 1)
    where, count = np.unique(steps, return_counts=True)
    c = {**shared, "rng": rng, "y1": np.zeros(n), "y2": np.zeros(n), "v": np.zeros(n),
         "hold": np.zeros(n, np.int64), "ring": np.zeros((shared["delay_steps"] + 1, shared["groups"]), np.int64),
         "arrivals": dict(zip(where.tolist(), count.tolist(), strict=True)),
         "packet_times": np.sort(steps) * dt, "spike_step": [], "spike_neuron": [], "new_spikes": 0,
         "all_spikes": 0,
         "k": -shared["warm_steps"], "work": 0}
    c["work"] = shared["warm_steps"] * (n + STEP_COST)
    if c["work"] > MAX_WORK:
        raise ValueError("warm_up alone exceeds the work a run may take: shorten it or lengthen "
                         "the time step")
    _syn_steps(c, c["k"], 0)
    return c, c["v"]


def _syn_advance(v: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    c["new_spikes"] = 0
    last = round(t1 / c["dt"])
    if last > c["k"]:
        allowed = (MAX_WORK - c["work"]) // (c["n"] + STEP_COST)
        if last - c["k"] > allowed:
            last = c["k"] + int(allowed)
            c["ended"], c["ended_at"] = "size-limit", last * c["dt"]
        c["work"] += (last - c["k"]) * (c["n"] + STEP_COST)
        _syn_steps(c, c["k"], last)
        c["all_spikes"] += c["new_spikes"]
        if c["all_spikes"] > MAX_SPIKES and "ended" not in c:
            c["ended"], c["ended_at"] = "size-limit", last * c["dt"]
    return v  # the array the steps work on (``c["v"]``)


def synfire_volleys(spike_time: NDArray[np.float64], spike_group: NDArray[np.int64], groups: int,
                    packet_time: float, delay: float, window: float) -> NDArray[np.float64]:
    """The volley of every group, as rows (spikes, time, dispersion).

    The volley of group g is the set of its spikes within ``window`` of the
    time at which the volley of the group before it (for the first group: the
    packet, at ``packet_time``) arrives, i.e. that volley's time plus the
    delay.  Its time is the median of those spike times and its dispersion
    half the distance between their 16th and 84th percentiles, which is the
    standard deviation for a Gaussian volley and is hardly moved by a few
    background spikes in the window.  A group with no spike in its window has
    0 spikes, dispersion ``nan`` and the arrival time as its time.
    """
    out = np.zeros((groups, 3))
    before = packet_time - delay
    for g in range(groups):
        centre = before + delay
        mine = spike_time[spike_group == g]
        mine = mine[np.abs(mine - centre) <= window]
        if mine.size:
            low, mid, high = np.percentile(mine, [15.865525393145708, 50.0, 84.13447460685429])
            out[g] = mine.size, mid, 0.5 * (high - low)
        else:
            out[g] = 0.0, centre, np.nan
        before = out[g, 1]
    return out


def _syn_spikes(c: dict[str, Any]) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    if not c["spike_step"]:
        return np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate(c["spike_step"]) * c["dt"], np.concatenate(c["spike_neuron"])


def _syn_volleys(c: dict[str, Any]) -> NDArray[np.float64]:
    times, neurons = _syn_spikes(c)
    return synfire_volleys(times, neurons // c["w"], c["groups"], c["packet_time"], c["delay"], c["window"])


def _front(volleys: NDArray[np.float64], w: int) -> int:
    """The furthest group (counted from 1) whose volley holds at least half the group; 0 if none."""
    full = np.flatnonzero(volleys[:, 0] >= PASSED * w)
    return int(full[-1]) + 1 if full.size else 0


def _syn_series(v: Vec, c: dict[str, Any]) -> list[float]:
    return [float(c["new_spikes"]), c["rest"] + float(v.mean()), float(_front(_syn_volleys(c), c["w"]))]


def _syn_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    """``propagated``: the volley of the last group holds at least half the group."""
    volleys = _syn_volleys(c)
    elapsed = c["k"] * c["dt"]
    total = c["all_spikes"]
    return {"propagated": float(volleys[-1, 0] >= PASSED * c["w"]),
            "last_volley_spikes": float(volleys[-1, 0]),
            "last_volley_dispersion": float(np.nan_to_num(volleys[-1, 2], nan=0.0)),
            "firing_rate": 1000.0 * total / (c["n"] * elapsed) if elapsed > 0 else 0.0}


def _syn_events(v: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    """Per group: its volley.  Per spike: its time and neuron (neurons are
    numbered group by group).  Per packet spike: its time."""
    volleys = _syn_volleys(c)
    times, neurons = _syn_spikes(c)
    return {"group": np.arange(1, c["groups"] + 1), "volley_spikes": volleys[:, 0],
            "volley_time": volleys[:, 1], "volley_dispersion": volleys[:, 2],
            "spike_time": times, "spike_neuron": neurons, "spike_group": neurons // c["w"] + 1,
            "packet_time": c["packet_times"].copy(), "potential": c["rest"] + v}


def _syn_rhs(t: float, v: Vec, c: dict[str, Any]) -> Vec:
    raise RuntimeError("the synfire chain is advanced by its own fixed-step scheme")


SYSTEMS["synfire-chain"] = OdeSystem(
    "none", _syn_rhs, ("spikes", "mean_potential", "front_group"), _syn_series, _syn_begin,
    _syn_prepare, summary=_syn_summary, events=_syn_events, advance=_syn_advance)
