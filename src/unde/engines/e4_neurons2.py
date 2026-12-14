"""Three systems that advance themselves through the ``advance`` hook of the
differential-equation engine, registered in :data:`unde.engines.e4_ode.SYSTEMS`
when this module is imported.  None takes a network: each source defines its
own coupling (all to all, or a random wiring drawn by the rules of the paper).

``pulse-coupled``  the oscillators of Mirollo and Strogatz (1990).  Every
oscillator has a phase phi in [0, 1) that grows at the rate 1 / T and a state
x = f(phi), with f increasing and concave down, f(0) = 0, f(1) = 1.  At phi = 1
the oscillator fires and returns to 0, and every other oscillator is pulled up
by eps in its state, or to the threshold, whichever is less (their Eq. 1.2).
Two curves are offered: Peskin's leaky integrator dx/dt = S0 - gamma x
(Eq. 1.1), for which f(phi) = (1 - exp(-a phi)) / (1 - exp(-a)) with
a = gamma T = ln(S0 / (S0 - gamma)), and the family of Eq. 2.15,
f(phi) = ln(1 + (exp(b) - 1) phi) / b.  The run follows the conventions of the
source's own simulation (Section 3.4): an oscillator brought to the threshold
by a pulse does not fire then; it joins the group that fired, at phi = 0; and a
group of m oscillators firing together pulls the others up by m eps.  The
scheme is exact: the time of the next firing is known in closed form.

``balanced-binary``  the network of two-state units of van Vreeswijk and
Sompolinsky (1996).  N_E excitatory and N_I inhibitory units; a unit of
population l projects to any other unit with probability K / N_l, with the
strength J_kl onto a unit of population k (their note 7).  Every unit of
population k also receives the constant external input K J_k0 m0 (the text:
the external input does not fluctuate).  Thresholds are uniform between
theta_k sqrt(K) and (theta_k + D) sqrt(K).  At every step one unit is chosen
at random and set to active if its input exceeds its threshold, to quiescent
otherwise (note 6); excitatory units are chosen once per unit of time each on
average, inhibitory units once per tau.

``lif-network``  model A of Brunel (2000): N_E excitatory and N_I inhibitory
leaky integrate-and-fire neurons, tau dV/dt = -V + R I (Eq. 1), with pulses
that shift V by J (excitatory) or -g J (inhibitory) a delay D after the spike
of the sender (Eq. 2).  Every neuron receives exactly C_E = eps N_E excitatory
and C_I = eps N_I inhibitory connections from other neurons chosen at random,
and C_E external synapses, each a Poisson process of rate nu_ext.  At V = theta
the neuron fires, is insensitive for tau_rp and then restarts from V_r.  The
scheme is exact for these equations: between pulses V decays exponentially, so
a threshold can only be crossed at the arrival of a pulse, and because every
pulse takes the time D, the neurons can be advanced independently over any
interval not longer than D.  Each neuron owns a random-number state for its
external pulses, so a run does not depend on how the time is cut into rows.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec
from .rng import next_u64, seed_state, uniform
from .stepped import generator

#: the most oscillators of the pulse-coupled system
MAX_OSCILLATORS = 5000
#: the pulse-coupled run ends with ``size-limit`` after this many phase updates
#: (firings times oscillators)
MAX_PULSE_WORK = 3_000_000_000
#: the most links a drawn network may have (expected number, for the binary network)
MAX_LINKS = 60_000_000
#: the most units or neurons of the two networks
MAX_UNITS = 200_000
#: the binary network ends with ``size-limit`` after this many updates of single units
MAX_UPDATES = 20_000_000_000
#: the network of integrate-and-fire neurons ends with ``size-limit`` after this many pulses
MAX_PULSES = 100_000_000_000
#: the spikes of a single run are listed up to this number
MAX_LISTED_SPIKES = 1_000_000


def _whole(spec: ModelSpec, p: dict[str, Any], name: str) -> int:
    value = float(p[name])
    if value != int(value):
        raise ValueError(f"{spec.id}: {name} must be a whole number")
    return int(value)


def _compact(ptr: NDArray[np.int64], tgt: NDArray[np.int32], n: int) -> tuple[NDArray[np.int64], NDArray[Any]]:
    """The lists of receivers in two bytes per link when the indices fit."""
    return (ptr, tgt.astype(np.uint16)) if n <= 65535 else (ptr, tgt)


def _no_rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    raise RuntimeError("this system is advanced by its own exact scheme")


# ---------------------------------------------------------- pulse-coupled
def rise(phi: Any, c: dict[str, Any]) -> Any:
    """The state x = f(phi) of an oscillator at phase phi."""
    phi = np.asarray(phi, np.float64)
    a = c["shape"]
    if c["rise"] == "leaky":
        return -np.expm1(-a * phi) / -math.expm1(-a)
    return np.log1p(math.expm1(a) * phi) / a


def phase_of(x: Any, c: dict[str, Any]) -> Any:
    """The phase g(x) at which an oscillator has the state x (the inverse of :func:`rise`)."""
    x = np.asarray(x, np.float64)
    a = c["shape"]
    if c["rise"] == "leaky":
        return -np.log1p(x * math.expm1(-a)) / a
    return np.expm1(a * x) / math.expm1(a)


def _pulse_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n = _whole(spec, p, "oscillators")
    if not 2 <= n <= MAX_OSCILLATORS:
        raise ValueError(f"{spec.id}: oscillators must be from 2 to {MAX_OSCILLATORS}")
    kind = str(p["rise"])
    if kind == "leaky":
        drive, leak = float(p["drive"]), float(p["leak"])
        if not drive > leak > 0:
            raise ValueError(f"{spec.id}: drive must be larger than leak (otherwise the state never "
                             "reaches the threshold 1), and leak must be positive")
        shape = math.log(drive / (drive - leak))
        period = shape / leak
    else:
        shape, period = float(p["dissipation"]), 1.0
        if not shape > 0:
            raise ValueError(f"{spec.id}: dissipation must be positive")
    return {"n": n, "rise": kind, "shape": shape, "period": period, "eps": float(p["pulse"])}


def _pulse_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    n = shared["n"]
    if init.mode == "values":
        if init.values is None or len(init.values) != n:
            raise ValueError(f"initial values: one state x per oscillator ({n}), each from 0 to below 1")
        x = np.asarray(init.values, np.float64)
        if not np.all((x >= 0) & (x < 1)):
            raise ValueError("initial values: every state x must be from 0 to below 1")
    elif init.mode == "random":  # Section 3.4: the states independent and uniform on [0, 1]
        x = generator(seed).random(n)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    ctx = {**shared, "t": 0.0, "fired": 0, "interval": 0, "firings": 0, "work": 0, "sync_time": None}
    phi = np.asarray(phase_of(x, shared), np.float64)
    if np.all(phi == phi[0]):
        ctx["sync_time"] = 0.0
    return ctx, phi


def _pulse_advance(phi: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    """Firing by firing up to t1; ``phi`` holds the phases at the time ``c['t']``."""
    period, eps, n = c["period"], c["eps"], c["n"]
    fired = 0
    while True:
        top = float(phi.max())
        wait = (1.0 - top) * period
        if c["t"] + wait > t1:
            phi += (t1 - c["t"]) / period
            c["t"] = t1
            break
        if c["sync_time"] is not None:
            # one group: it fires once per period, nothing else happens
            turns = int((t1 - c["t"] - wait) // period)
            fired += n * (turns + 1)
            c["firings"] += turns + 1
            c["t"] += wait + turns * period
            phi[:] = 0.0
            continue
        if c["work"] >= MAX_PULSE_WORK:
            c["ended"], c["ended_at"] = "size-limit", c["t"]
            break
        firing = phi == top
        m = int(firing.sum())
        c["t"] += wait
        state = rise(phi + (1.0 - top), c) + m * eps
        new = np.asarray(phase_of(np.minimum(state, 1.0), c), np.float64)
        new[firing | (state >= 1.0)] = 0.0  # the group that fired and those it absorbed
        phi[:] = new
        fired += m
        c["firings"] += 1
        c["work"] += n
        if not phi.any():
            c["sync_time"] = c["t"]
    c["interval"] = fired
    c["fired"] += fired
    return phi


def _pulse_series(phi: Vec, c: dict[str, Any]) -> list[float]:
    _, sizes = np.unique(phi, return_counts=True)
    return [float(sizes.size), float(sizes.max()) / c["n"], float(c["interval"])]


def _pulse_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"period": c["period"], "synchronized": float(c["sync_time"] is not None),
                           "firings": float(c["firings"])}
    if c["sync_time"] is not None:
        out["synchronized_at"] = float(c["sync_time"])
        out["synchronized_after_periods"] = float(c["sync_time"]) / c["period"]
    return out


def _pulse_events(phi: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    _, group = np.unique(phi, return_inverse=True)
    return {"phase": phi.copy(), "state": np.asarray(rise(phi, c), np.float64), "group": group.astype(np.int64)}


SYSTEMS["pulse-coupled"] = OdeSystem(
    "none", _no_rhs, ("groups", "largest_group", "fired"), _pulse_series, _pulse_begin, _pulse_prepare,
    summary=_pulse_summary, events=_pulse_events, advance=_pulse_advance)


# --------------------------------------------------------- balanced-binary
@njit(cache=True)
def _random_out_lists(ne: int, ni: int, k: float,
                      rng: NDArray[np.uint64]) -> tuple[NDArray[np.int64], NDArray[np.int32]]:
    """For every unit the units it projects to: a unit of a population of size
    N_l projects to each other unit independently with probability k / N_l."""
    n = ne + ni
    ptr = np.zeros(n + 1, np.int64)
    cap = int(2.0 * k * n * 1.05) + 4 * n + 1024
    tgt = np.empty(cap, np.int32)
    total = 0
    for j in range(n):
        p = k / ne if j < ne else k / ni
        if p >= 1.0:
            need = total + n
        else:
            need = total + int(4 * n * p + 64)
        if need > tgt.size:
            bigger = np.empty(max(2 * tgt.size, need + n), np.int32)
            bigger[:total] = tgt[:total]
            tgt = bigger
        if p >= 1.0:
            for i in range(n):
                if i != j:
                    tgt[total] = i
                    total += 1
        else:
            log_q = math.log(1.0 - p)
            i = -1
            while True:
                i += 1 + int(math.log(1.0 - uniform(rng)) / log_q)
                if i >= n:
                    break
                if i != j:
                    if total >= tgt.size:
                        bigger = np.empty(2 * tgt.size, np.int32)
                        bigger[:total] = tgt[:total]
                        tgt = bigger
                    tgt[total] = i
                    total += 1
        ptr[j + 1] = total
    return ptr, tgt[:total].copy()


@njit(cache=True)
def _binary_steps(state: NDArray[np.int8], u: NDArray[np.float64], thr: NDArray[np.float64],
                  ptr: NDArray[np.int64], tgt: NDArray[Any], ne: int, ni: int, p_exc: float,
                  w: NDArray[np.float64], k0: int, k1: int, rng: NDArray[np.uint64],
                  on_since: NDArray[np.int64], active: NDArray[np.int64]) -> None:
    """Updates k0, ..., k1 - 1 of single units.  ``w[l, k]`` is the strength
    from a unit of population l onto a unit of population k (0: excitatory,
    1: inhibitory); ``active[i]`` counts the updates after which unit i was
    active, up to its last change, and ``on_since[i]`` is the update at which
    it last turned on."""
    for step in range(k0, k1):
        if uniform(rng) < p_exc:
            i = int(uniform(rng) * ne)
            if i >= ne:
                i = ne - 1
            src = 0
        else:
            i = int(uniform(rng) * ni)
            if i >= ni:
                i = ni - 1
            i += ne
            src = 1
        new = 1 if u[i] > thr[i] else 0
        if new != state[i]:
            state[i] = new
            if new == 1:
                on_since[i] = step
                to_e, to_i = w[src, 0], w[src, 1]
            else:
                active[i] += step - on_since[i]
                to_e, to_i = -w[src, 0], -w[src, 1]
            for e in range(ptr[i], ptr[i + 1]):
                t = int(tgt[e])
                u[t] += to_e if t < ne else to_i


@njit(cache=True)
def _binary_inputs(state: NDArray[np.int8], u: NDArray[np.float64], ptr: NDArray[np.int64],
                   tgt: NDArray[Any], ne: int, w: NDArray[np.float64]) -> None:
    """Add to ``u`` what the active units send."""
    for j in range(state.size):
        if state[j] == 1:
            src = 0 if j < ne else 1
            for e in range(ptr[j], ptr[j + 1]):
                t = int(tgt[e])
                u[t] += w[src, 0] if t < ne else w[src, 1]


_BINARY_NAMES = ("external_activity", "j_e0", "j_i0", "j_ee", "j_ie", "j_ei", "j_ii", "theta_e",
                 "theta_i", "threshold_spread", "inhibitory_time")


def _binary_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    ne, ni = _whole(spec, p, "n_excitatory"), _whole(spec, p, "n_inhibitory")
    k = float(p["k_inputs"])
    if ne + ni > MAX_UNITS:
        raise ValueError(f"{spec.id}: the number of units (excitatory plus inhibitory) must be at most {MAX_UNITS}")
    if k > min(ne, ni):
        raise ValueError(f"{spec.id}: k_inputs must be at most the size of the smaller population "
                         "(a unit projects to another with probability K / N)")
    if 2.0 * k * (ne + ni) > MAX_LINKS:
        raise ValueError(f"{spec.id}: the network would have about {2.0 * k * (ne + ni):.3g} links; "
                         f"at most {MAX_LINKS} are accepted")
    c: dict[str, Any] = {name: float(p[name]) for name in _BINARY_NAMES}
    if not c["inhibitory_time"] > 0:
        raise ValueError(f"{spec.id}: inhibitory_time must be positive")
    c.update(ne=ne, ni=ni, n=ne + ni, k=k, rate=ne + ni / c["inhibitory_time"])
    return c


def _binary_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    ne, ni, n, k = shared["ne"], shared["ni"], shared["n"], shared["k"]
    if init.mode == "values":
        if init.values is None or len(init.values) != n or any(x not in (0, 1) for x in init.values):
            raise ValueError(f"initial values: 0 (quiescent) or 1 (active) for each of the {n} units, "
                             "the excitatory ones first")
        state = np.asarray(init.values, np.int8)
    elif init.mode == "random":
        state = np.zeros(n, np.int8)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    rng = seed_state(np.uint64(seed))
    ptr, tgt = _compact(*_random_out_lists(ne, ni, k, rng), n)
    root = math.sqrt(k)
    spread = shared["threshold_spread"]
    thr = np.empty(n)
    for i in range(n):
        thr[i] = ((shared["theta_e"] if i < ne else shared["theta_i"]) + spread * uniform(rng)) * root
    w = np.array([[shared["j_ee"], shared["j_ie"]], [shared["j_ei"], shared["j_ii"]]])
    u = np.concatenate([np.full(ne, k * shared["j_e0"] * shared["external_activity"]),
                        np.full(ni, k * shared["j_i0"] * shared["external_activity"])])
    _binary_inputs(state, u, ptr, tgt, ne, w)
    ctx = {**shared, "rng": rng, "ptr": ptr, "tgt": tgt, "thr": thr, "w": w, "u": u, "state": state,
           "step": 0, "on_since": np.zeros(n, np.int64), "active": np.zeros(n, np.int64)}
    return ctx, state.astype(np.float64)


def _binary_advance(y: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    k1 = round(t1 * c["rate"])
    if k1 > MAX_UPDATES:
        k1 = MAX_UPDATES
        c["ended"], c["ended_at"] = "size-limit", k1 / c["rate"]
    if k1 > c["step"]:
        _binary_steps(c["state"], c["u"], c["thr"], c["ptr"], c["tgt"], c["ne"], c["ni"],
                      c["ne"] / c["rate"], c["w"], c["step"], k1, c["rng"], c["on_since"], c["active"])
        c["step"] = k1
    y[:] = c["state"]
    return y


def _binary_series(y: Vec, c: dict[str, Any]) -> list[float]:
    """Share of active units of each population, and the mean input of a unit
    of each population in units of the lowest threshold of that population."""
    ne, root = c["ne"], math.sqrt(c["k"])
    return [float(y[:ne].mean()), float(y[ne:].mean()),
            float(c["u"][:ne].mean()) / (c["theta_e"] * root) if c["theta_e"] > 0 else float("nan"),
            float(c["u"][ne:].mean()) / (c["theta_i"] * root) if c["theta_i"] > 0 else float("nan")]


def _binary_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    late = arr[arr.shape[0] // 2:]
    return {"late_activity_excitatory": float(late[:, 0].mean()),
            "late_activity_inhibitory": float(late[:, 1].mean()),
            "updates": float(c["step"]), "links": float(c["tgt"].size)}


def _binary_events(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    """Per unit: its kind, threshold, state, input, and the share of the run it was active."""
    step = c["step"]
    spent = c["active"] + np.where(c["state"] == 1, step - c["on_since"], 0)
    return {"inhibitory": (np.arange(c["n"]) >= c["ne"]).astype(np.int64), "threshold": c["thr"].copy(),
            "active": c["state"].astype(np.int64), "input": c["u"].copy(),
            "active_share": spent / step if step else np.zeros(c["n"])}


SYSTEMS["balanced-binary"] = OdeSystem(
    "none", _no_rhs, ("activity_excitatory", "activity_inhibitory", "input_excitatory", "input_inhibitory"),
    _binary_series, _binary_begin, _binary_prepare, summary=_binary_summary, events=_binary_events,
    advance=_binary_advance)


# -------------------------------------------------------------- lif-network
@njit(cache=True)
def _fixed_in_degree(ne: int, ni: int, ce: int, ci: int,
                     rng: NDArray[np.uint64]) -> tuple[NDArray[np.int64], NDArray[np.int32]]:
    """Every neuron receives ``ce`` distinct excitatory and ``ci`` distinct
    inhibitory senders other than itself; returned as the list of receivers of
    every sender."""
    n, c = ne + ni, ce + ci
    src = np.empty(n * c, np.int32)
    pool_e, pool_i = np.arange(ne), np.arange(ni)
    for i in range(n):
        k = q = 0
        while k < ce:
            r = q + int(uniform(rng) * (ne - q))
            if r >= ne:
                r = ne - 1
            pool_e[q], pool_e[r] = pool_e[r], pool_e[q]
            if pool_e[q] != i:
                src[i * c + k] = pool_e[q]
                k += 1
            q += 1
        k = q = 0
        while k < ci:
            r = q + int(uniform(rng) * (ni - q))
            if r >= ni:
                r = ni - 1
            pool_i[q], pool_i[r] = pool_i[r], pool_i[q]
            if pool_i[q] + ne != i:
                src[i * c + ce + k] = pool_i[q] + ne
                k += 1
            q += 1
    ptr = np.zeros(n + 1, np.int64)
    for e in range(n * c):
        ptr[src[e] + 1] += 1
    for j in range(n):
        ptr[j + 1] += ptr[j]
    fill = ptr[:-1].copy()
    tgt = np.empty(n * c, np.int32)
    for i in range(n):
        for k in range(c):
            s = src[i * c + k]
            tgt[fill[s]] = i
            fill[s] += 1
    return ptr, tgt


@njit(cache=True)
def _neuron_streams(n: int, rng: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """One random-number state per neuron, each seeded with 64 bits of ``rng``."""
    out = np.empty((n, 4), np.uint64)
    for i in range(n):
        out[i] = seed_state(next_u64(rng))
    return out


@njit(cache=True)
def _deliver(pend_t: NDArray[np.float64], pend_n: NDArray[np.int64], count: int, ptr: NDArray[np.int64],
             tgt: NDArray[Any], ne: int, delay: float, exc: float, inh: float,
             arr_ptr: NDArray[np.int64], fill: NDArray[np.int64], arr_t: NDArray[np.float64],
             arr_w: NDArray[np.float64]) -> None:
    """The pulses of the first ``count`` pending spikes, grouped by receiver.
    The spikes are in order of time, so every receiver's pulses are too."""
    n = fill.size
    for i in range(n + 1):
        arr_ptr[i] = 0
    for s in range(count):
        j = pend_n[s]
        for e in range(ptr[j], ptr[j + 1]):
            arr_ptr[int(tgt[e]) + 1] += 1
    for i in range(n):
        arr_ptr[i + 1] += arr_ptr[i]
        fill[i] = arr_ptr[i]
    for s in range(count):
        j = pend_n[s]
        weight = exc if j < ne else inh
        at = pend_t[s] + delay
        for e in range(ptr[j], ptr[j + 1]):
            i = int(tgt[e])
            q = fill[i]
            arr_t[q] = at
            arr_w[q] = weight
            fill[i] = q + 1


@njit(cache=True)
def _integrate(v: NDArray[np.float64], last: NDArray[np.float64], ready: NDArray[np.float64],
               next_ext: NDArray[np.float64], streams: NDArray[np.uint64], arr_ptr: NDArray[np.int64],
               arr_t: NDArray[np.float64], arr_w: NDArray[np.float64], start: int, t_end: float,
               tau: float, theta: float, reset: float, refractory: float, exc: float, ext_rate: float,
               out_t: NDArray[np.float64], out_n: NDArray[np.int64], filled: int, per_neuron: int,
               spikes: NDArray[np.int64], last_spike: NDArray[np.float64], isi_sum: NDArray[np.float64],
               isi_sq: NDArray[np.float64]) -> tuple[int, int, int]:
    """Neurons ``start``, ``start + 1``, ... up to the time ``t_end``.

    ``v[i]`` is the potential of neuron i at the time ``last[i]``; the neuron
    ignores pulses before ``ready[i]``; ``next_ext[i]`` is the time of its next
    external pulse.  Stops before a neuron if the list of spikes might not
    hold its spikes.  Returns (spikes listed so far, the neuron to go on with,
    pulses handled).
    """
    n = v.size
    pulses = 0
    i = start
    while i < n:
        if filled + per_neuron > out_t.size:
            break
        a, a_end = arr_ptr[i], arr_ptr[i + 1]
        stream = streams[i]
        te, vi, tl, rd = next_ext[i], v[i], last[i], ready[i]
        while True:
            ta = arr_t[a] if a < a_end else math.inf
            if te < ta:
                if te >= t_end:
                    break
                t, w = te, exc
                te -= math.log(1.0 - uniform(stream)) / ext_rate
            else:
                if ta >= t_end:
                    break
                t, w = ta, arr_w[a]
                a += 1
                # pulses that arrive at the same instant act as one jump, their sum (several
                # neurons made to fire by one and the same pulse fire at exactly the same time)
                while a < a_end and arr_t[a] == ta:
                    w += arr_w[a]
                    a += 1
                    pulses += 1
            pulses += 1
            if t < rd:
                continue
            vi = vi * math.exp(-(t - tl) / tau) + w
            tl = t
            if vi >= theta:
                out_t[filled] = t
                out_n[filled] = i
                filled += 1
                spikes[i] += 1
                if spikes[i] > 1:
                    gap = t - last_spike[i]
                    isi_sum[i] += gap
                    isi_sq[i] += gap * gap
                last_spike[i] = t
                vi, rd = reset, t + refractory
                tl = rd
        next_ext[i], v[i], last[i], ready[i] = te, vi, tl, rd
        i += 1
    return filled, i, pulses


_LIF_NAMES = ("psp_amplitude", "relative_inhibition", "external_rate_ratio", "delay", "membrane_time",
              "threshold", "reset_potential", "refractory_time")


def _lif_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    ne, ni = _whole(spec, p, "n_excitatory"), _whole(spec, p, "n_inhibitory")
    eps = float(p["connection_probability"])
    ce, ci = round(eps * ne), round(eps * ni)
    if ne + ni > MAX_UNITS:
        raise ValueError(f"{spec.id}: the number of neurons (excitatory plus inhibitory) must be at most {MAX_UNITS}")
    if ce < 1:
        raise ValueError(f"{spec.id}: every neuron needs at least one excitatory connection: "
                         "connection_probability times n_excitatory must round to 1 or more")
    if ce > ne - 1 or ci > max(ni - 1, 0):
        raise ValueError(f"{spec.id}: connection_probability is too large: a neuron cannot receive "
                         "more connections than there are other neurons of that kind")
    if (ne + ni) * (ce + ci) > MAX_LINKS:
        raise ValueError(f"{spec.id}: the network would have {(ne + ni) * (ce + ci)} links; at most "
                         f"{MAX_LINKS} are accepted")
    c: dict[str, Any] = {name: float(p[name]) for name in _LIF_NAMES}
    if not c["reset_potential"] < c["threshold"]:
        raise ValueError(f"{spec.id}: reset_potential must be below threshold")
    # the frequency per external synapse at which the mean input alone reaches the threshold (per ms)
    c["nu_thr"] = c["threshold"] / (c["psp_amplitude"] * ce * c["membrane_time"])
    c.update(ne=ne, ni=ni, n=ne + ni, ce=ce, ci=ci,
             ext_rate=c["external_rate_ratio"] * c["nu_thr"] * ce)
    return c


def _lif_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    ne, ni, n = shared["ne"], shared["ni"], shared["n"]
    if init.mode == "values":
        if init.values is None or len(init.values) != n or max(init.values) >= shared["threshold"]:
            raise ValueError(f"initial values: one potential per neuron ({n}), in mV, each below the "
                             "threshold, the excitatory neurons first")
        v = np.asarray(init.values, np.float64).copy()
    elif init.mode == "random":
        v = np.zeros(n)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    rng = seed_state(np.uint64(seed))
    ptr, tgt = _compact(*_fixed_in_degree(ne, ni, shared["ce"], shared["ci"], rng), n)
    streams = _neuron_streams(n, rng)
    next_ext = np.full(n, math.inf)
    if shared["ext_rate"] > 0:
        for i in range(n):
            next_ext[i] = -math.log(1.0 - uniform(streams[i])) / shared["ext_rate"]
    ctx = {**shared, "ptr": ptr, "tgt": tgt, "streams": streams, "next_ext": next_ext, "t": 0.0,
           "last": np.zeros(n), "ready": np.zeros(n), "pend_t": np.zeros(0), "pend_n": np.zeros(0, np.int64),
           "spikes": np.zeros(n, np.int64), "last_spike": np.zeros(n), "isi_sum": np.zeros(n),
           "isi_sq": np.zeros(n), "interval": (0, 0, 0.0), "spike_time": [], "spike_neuron": [],
           "listed": 0, "pulses": 0, "arr_ptr": np.zeros(n + 1, np.int64), "fill": np.zeros(n, np.int64),
           "arr_t": np.zeros(1024), "arr_w": np.zeros(1024), "out_t": np.zeros(max(n // 4, 1024)),
           "out_n": np.zeros(max(n // 4, 1024), np.int64)}
    return ctx, v


def _lif_advance(v: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    """Intervals of at most one delay up to t1: within one, no neuron feels a
    spike of the same interval, so each is advanced on its own."""
    ne, delay, ptr = c["ne"], c["delay"], c["ptr"]
    exc, inh = c["psp_amplitude"], -c["relative_inhibition"] * c["psp_amplitude"]
    fired_e = fired_i = 0
    start_time = c["t"]
    while c["t"] < t1:
        if c["pulses"] >= MAX_PULSES:
            c["ended"], c["ended_at"] = "size-limit", c["t"]
            break
        t_end = min(c["t"] + delay, t1)
        pend_t, pend_n = c["pend_t"], c["pend_n"]
        # the spikes whose pulses arrive before t_end (the same sum as in the kernel)
        due = int(np.searchsorted(pend_t + delay, t_end, side="left"))
        need = int((ptr[pend_n[:due] + 1] - ptr[pend_n[:due]]).sum())
        if need > c["arr_t"].size:
            c["arr_t"], c["arr_w"] = np.zeros(2 * need), np.zeros(2 * need)
        _deliver(pend_t, pend_n, due, ptr, c["tgt"], ne, delay, exc, inh, c["arr_ptr"], c["fill"],
                 c["arr_t"], c["arr_w"])
        refractory = c["refractory_time"]
        per_neuron = int((t_end - c["t"]) / refractory) + 2
        filled = start = 0
        while True:
            filled, start, pulses = _integrate(
                v, c["last"], c["ready"], c["next_ext"], c["streams"], c["arr_ptr"], c["arr_t"],
                c["arr_w"], start, t_end, c["membrane_time"], c["threshold"], c["reset_potential"],
                refractory, exc, c["ext_rate"], c["out_t"], c["out_n"], filled, per_neuron, c["spikes"],
                c["last_spike"], c["isi_sum"], c["isi_sq"])
            c["pulses"] += pulses
            if start >= c["n"]:
                break
            size = 2 * c["out_t"].size + per_neuron
            c["out_t"] = np.concatenate([c["out_t"][:filled], np.zeros(size - filled)])
            c["out_n"] = np.concatenate([c["out_n"][:filled], np.zeros(size - filled, np.int64)])
        order = np.argsort(c["out_t"][:filled], kind="stable")
        new_t, new_n = c["out_t"][:filled][order], c["out_n"][:filled][order]
        c["pend_t"] = np.concatenate([pend_t[due:], new_t])
        c["pend_n"] = np.concatenate([pend_n[due:], new_n])
        n_e = int((new_n < ne).sum())
        fired_e += n_e
        fired_i += filled - n_e
        if filled and c["listed"] < MAX_LISTED_SPIKES:
            c["spike_time"].append(new_t)
            c["spike_neuron"].append(new_n)
            c["listed"] += filled
        c["t"] = t_end
    c["interval"] = (fired_e, fired_i, c["t"] - start_time)
    return v


def _hz(spikes: float, neurons: int, span_ms: float) -> float:
    return 1000.0 * spikes / (neurons * span_ms) if neurons and span_ms > 0 else 0.0


def lif_potentials(v: Vec, c: dict[str, Any]) -> NDArray[np.float64]:
    """The potentials at the time ``c['t']``; a refractory neuron is counted at the reset potential."""
    gap = c["t"] - c["last"]
    return np.asarray(np.where(gap >= 0, v * np.exp(-np.maximum(gap, 0.0) / c["membrane_time"]),
                               c["reset_potential"]), np.float64)


def _lif_series(v: Vec, c: dict[str, Any]) -> list[float]:
    fired_e, fired_i, span = c["interval"]
    return [_hz(fired_e, c["ne"], span), _hz(fired_i, c["ni"], span), float(lif_potentials(v, c).mean())]


def _lif_summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    ne, spikes, span = c["ne"], c["spikes"], c["t"]
    out: dict[str, Any] = {"mean_rate_excitatory": _hz(float(spikes[:ne].sum()), ne, span),
                           "mean_rate_inhibitory": _hz(float(spikes[ne:].sum()), c["ni"], span),
                           "mean_rate": _hz(float(spikes.sum()), c["n"], span),
                           "spikes": float(spikes.sum())}
    many = spikes >= 4  # at least three intervals
    if many.any():
        gaps = spikes[many] - 1
        mean = c["isi_sum"][many] / gaps
        var = np.maximum(c["isi_sq"][many] / gaps - mean * mean, 0.0)
        out["cv_interval"] = float(np.mean(np.sqrt(var) / mean))
    return out


def _lif_events(v: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    """Per neuron: its kind, number of spikes, rate and potential; and the
    list of spikes (time in ms and neuron), the first million of them."""
    empty_t, empty_n = np.zeros(0), np.zeros(0, np.int64)
    span = c["t"]
    return {"inhibitory": (np.arange(c["n"]) >= c["ne"]).astype(np.int64), "spikes": c["spikes"].copy(),
            "rate": 1000.0 * c["spikes"] / span if span > 0 else np.zeros(c["n"]),
            "potential": lif_potentials(v, c),
            "spike_time": np.concatenate([empty_t, *c["spike_time"]]),
            "spike_neuron": np.concatenate([empty_n, *c["spike_neuron"]])}


SYSTEMS["lif-network"] = OdeSystem(
    "none", _no_rhs, ("rate_excitatory", "rate_inhibitory", "mean_potential"), _lif_series, _lif_begin,
    _lif_prepare, summary=_lif_summary, events=_lif_events, advance=_lif_advance)
