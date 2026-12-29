"""Engine E9, store-carry-forward message propagation on a two-way highway
(A. Agarwal, D. Starobinski and T. D. C. Little, IEEE Trans. Intell. Transp.
Syst. 13 (2012) 249-263; read from the authors' technical report of 14 August
2011).

Executes :class:`~unde.spec.VehicularMessageRule`, the model of Section 4.1
without the discretization of Section 4.2 (as in the source's simulations
of Section 5).  Gaps between consecutive eastbound vehicles, and between
westbound ones, are i.i.d. exponential; every vehicle moves at speed v, so
in the frame of the eastbound vehicles the westbound traffic is a fixed
Poisson pattern sliding west at 2v.  Two vehicles closer than R are linked.

The message is held by the leading eastbound vehicle that it has reached.
The next eastbound vehicle, a gap g ahead, is reachable when g <= R or when
the westbound vehicles inside the gap chain it with links of at most R.
Westbound vehicles form clusters (runs with spacings <= R); a cluster
spanning [lo, hi] bridges the gap [a, b] at slide s when lo - R <= a + s and
b + s <= hi + R.  The engine takes the earliest such slide: the message
waits (phase 1) and covers half the slide in road distance, because the
holder moves at v while the pattern passes at 2v (the factor 1/2 of
Eq. 10).  Bridged gaps are crossed at the radio speed (phase 2), during
which the westbound pattern keeps sliding.  The average speed is Eq. 4,
(D_1 + D_2)/(D_1/v + D_2/v_radio), from the distances carried and hopped.

Simplification: a chain is taken to hold during the hops it serves; with
v_radio >> v the pattern moves by 2 v g / v_radio, a few metres per hop.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..analytic_dtn import dtn_regime, dtn_speed_bound
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, VehicularMessageRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("east", "west", "range", "speed", "radio", "vehicles", "horizon")
STEPS = 200
MAX_WEST = 5_000_000


@numba.njit(cache=True)
def clusters(w: NDArray[np.float64], R: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extended spans [lo - R, hi + R] of the runs of sorted points with spacings <= R."""
    n = len(w)
    lo = np.empty(n)
    hi = np.empty(n)
    m = 0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and w[j + 1] - w[j] <= R:
            j += 1
        lo[m] = w[i] - R
        hi[m] = w[j] + R
        m += 1
        i = j + 1
    return lo[:m], hi[:m]


@numba.njit(cache=True)
def propagate(x: NDArray[np.float64], lo: NDArray[np.float64], hi: NDArray[np.float64],
              R: float, s: float, k0: int, k1: int, v: float, vr: float,
              smax: float) -> tuple[int, float, float, float, bool]:
    """Move the message from eastbound vehicle k0 towards k1 starting at slide s.  Returns
    (vehicle reached, slide, distance carried, distance hopped, horizon reached)."""
    d1 = 0.0
    d2 = 0.0
    k = k0
    m = len(lo)
    while k < k1:
        a = x[k]
        b = x[k + 1]
        g = b - a
        if g > R:
            left, right = 0, m
            while left < right:                 # first cluster whose span reaches b + s
                mid = (left + right) // 2
                if hi[mid] < b + s:
                    left = mid + 1
                else:
                    right = mid
            c = left
            while c < m and hi[c] - lo[c] < g:
                c += 1
            if c == m:
                d1 += (smax - s) / 2.0
                return k, smax, d1, d2, True
            s_new = max(s, lo[c] - a)
            if s_new > smax:
                d1 += (smax - s) / 2.0
                return k, smax, d1, d2, True
            d1 += (s_new - s) / 2.0
            s = s_new
        d2 += g
        if vr > 0.0:
            s += 2.0 * v * g / vr
        k += 1
    return k, s, d1, d2, False


def average_speed(d1: float, d2: float, v: float, vr: float) -> float:
    """Eq. 4 (Eq. 5 when v_radio is infinite, given as 0)."""
    if d1 <= 0.0:
        return vr if vr > 0 else float("inf")
    return (d1 + d2) / (d1 / v + (d2 / vr if vr > 0 else 0.0))


class VehicularMessageEngine(SteppedEngine):
    """Engine E9 for store-carry-forward messages on a highway (see the module docstring)."""

    code = "E9"
    default_max_steps = STEPS + 1
    time_label = "Vehicles reached"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: VehicularMessageRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, VehicularMessageRule)
        v = self._values(params, rule)
        if min(v["east"], v["west"], v["range"], v["speed"], v["horizon"]) <= 0 or v["radio"] < 0:
            raise ValueError(f"{spec.id}: densities, range, speed and horizon must be positive")
        if v["radio"] and v["radio"] <= v["speed"]:
            raise ValueError(f"{spec.id}: the radio must be faster than the vehicles (or 0)")
        if v["vehicles"] != int(v["vehicles"]) or not 1 <= v["vehicles"] <= 1_000_000:
            raise ValueError(f"{spec.id}: between 1 and 1,000,000 eastbound vehicles")
        span = v["vehicles"] / v["east"] + v["horizon"]
        if v["west"] * span > MAX_WEST:
            raise ValueError(f"{spec.id}: more than {MAX_WEST:,} westbound vehicles; "
                             "lower the horizon or the westbound density")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("message distance (km)", "average speed (m/s)", "share of time carried")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        le, lw, R = c["east"] / 1000.0, c["west"] / 1000.0, c["range"]
        n = int(c["vehicles"])
        x = np.concatenate([[0.0], np.cumsum(rng.exponential(1.0 / le, n))])
        horizon = c["horizon"] * 1000.0
        span = x[-1] + horizon + 2 * R
        w = np.sort(rng.uniform(-R, span, rng.poisson(lw * (span + R))))
        lo, hi = clusters(w, R)
        state.data.update(x=x, lo=lo, hi=hi, k=0, s=0.0, d1=0.0, d2=0.0, cut=False,
                          horizon=horizon)

    def _row(self, state: SteppedState) -> list[float]:
        d, c = state.data, state.compiled.data
        vavg = average_speed(d["d1"], d["d2"], c["speed"], c["radio"])
        t1 = d["d1"] / c["speed"]
        t = t1 + (d["d2"] / c["radio"] if c["radio"] else 0.0)
        return [(d["d1"] + d["d2"]) / 1000.0, min(vavg, 1e12), t1 / t if t > 0 else 0.0]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d, c = state.data, state.compiled.data
        n = len(d["x"]) - 1
        k1 = min(n, d["k"] + max(1, -(-n // STEPS)))
        k, s, d1, d2, cut = propagate(d["x"], d["lo"], d["hi"], c["range"], d["s"], d["k"], k1,
                                      c["speed"], c["radio"], d["horizon"])
        d.update(k=k, s=s, d1=d["d1"] + d1, d2=d["d2"] + d2, cut=cut)
        state.time = float(k)
        if cut:
            return "time-limit"
        return "absorbed" if k >= n else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d, c = state.data, state.compiled.data
        le, lw, R, v = c["east"] / 1000.0, c["west"] / 1000.0, c["range"], c["speed"]
        return {"average_speed": average_speed(d["d1"], d["d2"], v, c["radio"]),
                "vehicle_speed": v, "radio_speed": c["radio"],
                "distance_carried_m": d["d1"], "distance_hopped_m": d["d2"],
                "vehicles_reached": d["k"], "horizon_reached": d["cut"],
                "regime": dtn_regime(le, lw, R),
                "upper_bound": dtn_speed_bound(le, lw, R, v, "upper"),
                "lower_bound": dtn_speed_bound(le, lw, R, v, "lower")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
