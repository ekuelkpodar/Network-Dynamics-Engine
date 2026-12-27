"""Coulomb stress transfer between faults as run by engine E7 (R. S. Stein,
'The role of stress transfer in earthquake occurrence', Nature 402 (1999)
605-609).

Executes :class:`~unde.spec.CoulombStressRule`.  Faults are vertical
strike-slip segments seen in map view.  In the random layout their centres
are spread over a square of side sqrt(N) times twice the fault length, at
least one fault length apart, with strikes within 30 degrees of the x axis;
in the chain layout they lie end to end along the x axis with a gap of half
a fault length, like the North Anatolian fault's 'falling
dominoes'.  Every fault gains shear stress at the stressing rate and fails
when its Coulomb stress reaches the stress drop, which it then loses.  Its
slip, stress drop times length over the shear modulus, changes the Coulomb
stress of every other fault by Eq. 1 applied to the plane-strain field of
the slip (averaged over eleven points along the receiving fault), times
the coupling.  Faults pushed to failure fail in the same cascade.

Small shocks: every fault has its own population of nucleation sites with
Dieterich's state gamma, so its small-shock rate is R = r / (stressing rate
x gamma).  Steady loading relaxes gamma towards 1 / stressing rate over
t_a = A sigma_n / stressing rate; a Coulomb step Delta sigma_f multiplies
gamma by exp(-Delta sigma_f / A sigma_n), which gives Eq. 2 after one step.
The expected number of small shocks in a step is integrated exactly and a
Poisson count drawn.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_coulomb import SHEAR_MODULUS, fault_stress, resolved_coulomb
from ..run.config import InitSpec, StopSpec
from ..spec import CoulombStressRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("faults", "length", "stressing_rate", "stress_drop", "friction", "coupling",
         "background", "a_sigma", "dt", "duration")
#: a cascade longer than this many failures per fault ends the run ('size-limit')
MAX_CASCADE_PER_FAULT = 50


def place_faults(layout: str, n: int, length: float, rng: np.random.Generator
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Centres (n x 2, km) and strikes (radians)."""
    if layout == "chain":
        step = 1.5 * length
        return np.stack([np.arange(n) * step, np.zeros(n)], axis=1), np.zeros(n)
    side = 2.0 * length * math.sqrt(n)
    centres: list[NDArray[np.float64]] = []
    while len(centres) < n:
        c = rng.uniform(0.0, side, 2)
        if all(np.hypot(*(c - d)) >= length for d in centres):
            centres.append(c)
    return np.array(centres), rng.uniform(-math.pi / 6, math.pi / 6, n)


def transfer_matrix(centres: NDArray[np.float64], strikes: NDArray[np.float64], length: float,
                    slip: float, friction: float) -> NDArray[np.float64]:
    """K[i, j]: Coulomb change on fault j when fault i slips, averaged along fault j."""
    n = len(strikes)
    a = length / 2.0
    along = np.linspace(-a, a, 11)
    k = np.zeros((n, n))
    for i in range(n):
        ci, si = math.cos(strikes[i]), math.sin(strikes[i])
        for j in range(n):
            if i == j:
                continue
            px = centres[j, 0] + along * math.cos(strikes[j]) - centres[i, 0]
            py = centres[j, 1] + along * math.sin(strikes[j]) - centres[i, 1]
            # into fault i's frame
            x, y = ci * px + si * py, -si * px + ci * py
            sxx, syy, sxy = fault_stress(x, y, a, slip)
            k[i, j] = float(np.mean(resolved_coulomb(sxx, syy, sxy, strikes[j] - strikes[i],
                                                     friction)))
    return k


def gamma_after(gamma: NDArray[np.float64], dt: float, rate: float, a_sigma: float
                ) -> NDArray[np.float64]:
    """Dieterich's state after dt of steady loading: d gamma/dt = (1 - gamma rate)/A sigma."""
    g0 = 1.0 / rate
    return g0 + (gamma - g0) * math.exp(-rate * dt / a_sigma)


def expected_shocks(gamma: NDArray[np.float64], dt: float, rate: float, a_sigma: float,
                    background: float) -> NDArray[np.float64]:
    """int_0^dt r / (rate gamma(t)) dt for steady loading, exactly."""
    ta = a_sigma / rate
    q = gamma * rate  # 1 at steady state
    # gamma(t) rate = 1 + (q - 1) e^(-t/ta); integral of 1 / that
    e = math.exp(-dt / ta)
    return background * ta * (dt / ta + np.log((q - 1.0) * e + 1.0) - np.log(q))


class CoulombStressEngine(SteppedEngine):
    """Engine E7 for Coulomb stress transfer (see the module docstring)."""

    code = "E7"
    default_max_steps = 1_000_000
    time_label = "Years"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: CoulombStressRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CoulombStressRule)
        v = self._values(params, rule)
        if v["faults"] != int(v["faults"]) or v["faults"] < 1:
            raise ValueError(f"{spec.id}: faults must be a whole number of at least one")
        for name in ("length", "stressing_rate", "stress_drop", "a_sigma", "dt", "duration"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "layout": rule.layout, "mainshock": rule.mainshock}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("large ruptures", "small shocks", "small-shock rate where stress rose",
                "small-shock rate in stress shadows", "mean Coulomb stress")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n = int(c["faults"])
        centres, strikes = place_faults(c["layout"], n, c["length"], rng)
        slip = c["stress_drop"] * c["length"] * 1000.0 / SHEAR_MODULUS  # metres
        k = c["coupling"] * transfer_matrix(centres, strikes, c["length"], slip, c["friction"])
        stress = rng.uniform(0.0, c["stress_drop"], n)
        if c["mainshock"]:
            stress = rng.uniform(0.0, 0.5 * c["stress_drop"], n)
            stress[0] = c["stress_drop"]
        state.data.update(
            rng=rng, n=n, centres=centres, strikes=strikes, k=k, slip=slip, stress=stress,
            gamma=np.full(n, 1.0 / c["stressing_rate"]), last_step=np.zeros(n),
            ruptures=np.zeros(n, np.int64), small=np.zeros(n, np.int64), times=[],
            first=np.full(n, np.nan), row=[0.0, 0.0, c["background"], c["background"],
                                           float(stress.mean())], capped=False)
        if c["mainshock"]:
            self._cascade(state, 0.0)

    def _cascade(self, state: SteppedState, t: float) -> int:
        """Fail every fault at or above the failure stress, with the transfers, until none
        is; returns the number of ruptures."""
        c, d = state.compiled.data, state.data
        stress, k = d["stress"], d["k"]
        count = 0
        limit = MAX_CASCADE_PER_FAULT * d["n"]
        while True:
            over = np.flatnonzero(stress >= c["stress_drop"] - 1e-9)
            if over.size == 0 or count >= limit:
                d["capped"] = count >= limit and over.size > 0
                return count
            i = int(over[np.argmax(stress[over])])
            stress[i] -= c["stress_drop"]
            step = k[i].copy()  # the ruptured fault's own small shocks are left alone:
            stress += k[i]      # its stress drop is not felt by its nucleation sites
            d["gamma"] *= np.exp(-step / c["a_sigma"])
            d["last_step"] = step
            d["ruptures"][i] += 1
            if math.isnan(d["first"][i]):
                d["first"][i] = t
            d["times"].append((t, i))
            count += 1

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        dt, rate = c["dt"], c["stressing_rate"]
        t0 = state.step * dt
        # small shocks over the step, then loading; a fault reaching failure inside the
        # step fails at its crossing time, in order
        expected = expected_shocks(d["gamma"], dt, rate, c["a_sigma"], c["background"])
        counts = d["rng"].poisson(np.maximum(expected, 0.0))
        d["small"] += counts
        raised = d["last_step"] > 0
        shadow = d["last_step"] < 0
        d["gamma"] = gamma_after(d["gamma"], dt, rate, c["a_sigma"])
        ruptures = 0
        remaining = dt
        while True:
            gap = (c["stress_drop"] - d["stress"].max()) / rate
            if gap > remaining:
                d["stress"] += rate * remaining
                break
            gap = max(gap, 0.0)
            d["stress"] += rate * gap
            remaining -= gap
            ruptures += self._cascade(state, t0 + dt - remaining)
            if d["capped"]:
                break
        r = c["background"]
        d["row"] = [float(ruptures), float(counts.sum()),
                    float(counts[raised].sum() / (raised.sum() * dt)) if raised.any() else r,
                    float(counts[shadow].sum() / (shadow.sum() * dt)) if shadow.any() else r,
                    float(d["stress"].mean())]
        state.time = t0 + dt
        if d["capped"]:
            return "size-limit"
        return "time-limit" if state.time >= c["duration"] - 1e-9 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        k = d["k"]
        off = ~np.eye(d["n"], dtype=bool)
        return {"faults": d["n"], "slip_m": d["slip"], "ruptures": int(d["ruptures"].sum()),
                "small_shocks": int(d["small"].sum()),
                "aftershock_time": c["a_sigma"] / c["stressing_rate"],
                "share_of_transfers_positive": float(np.mean(k[off] > 0)) if d["n"] > 1 else 0.0,
                "largest_transfer": float(np.abs(k[off]).max()) if d["n"] > 1 else 0.0,
                "transfers_from_fault_0": k[0].tolist(),
                "first_rupture_times": d["first"].tolist(),
                "rupture_sequence": [i for _, i in d["times"]],
                "rupture_times": [t for t, _ in d["times"]]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"coulomb_stress": d["stress"].copy(), "ruptures": d["ruptures"].astype(float),
                "small_shocks": d["small"].astype(float), "x": d["centres"][:, 0].copy(),
                "y": d["centres"][:, 1].copy(), "last_step": d["last_step"].copy()}
