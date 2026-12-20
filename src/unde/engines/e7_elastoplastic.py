"""Elastoplastic flow driven by the plastic-event propagator, as run by engine
E7 (G. Picard, A. Ajdari, F. Lequeux and L. Bocquet, 'Elastic consequences
of a single plastic event: a step towards the microscopic modeling of the
flow of yield stress fluids', Eur. Phys. J. E 15 (2004) 371-381).

Executes :class:`~unde.spec.ElastoplasticRule`.  The material is a periodic
L x L lattice of sites of area a^2 = 1 carrying a local shear stress
sigma = 2 mu (eps_xy - eps_pl) (Eqs. 1-3 with eps_xy = gamma / 2, Fig. 1).
Shear at rate gamma_dot adds mu gamma_dot dt to every site per step.  A site
whose stress reaches its yield threshold takes a plastic strain eps0, and
the stress field changes by 2 mu eps0 G(r - r_i) (Eq. 15).  G is the
propagator of Eq. 16 on the lattice: -4 qx^2 qy^2 / q^4 with the lattice
wave numbers q = 2 sin(k / 2), so that its far field is cos(4 theta) /
(pi r^2) (Eq. 17), and its q = 0 term is -1, so that one event lowers the
mean stress by 2 mu eps0 / L^2 wherever it happens, the drop delta F / L of
Eq. 28 with H = L.  The source studies one event and runs no collective
flow; the yield rule, the threshold disorder (uniform, redrawn after each
event) and the periodic box are the registry's mechanism, chosen here.
All sites at or over threshold yield together in a round; rounds repeat
within the step until none is, so an avalanche is the set of events of one
step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ElastoplasticRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("size", "shear_modulus", "yield_stress", "disorder", "plastic_strain", "shear_rate",
         "dt", "duration")
#: rounds per step beyond this many per site end the run ('size-limit')
MAX_ROUNDS_PER_SITE = 20


def lattice_propagator(size: int) -> NDArray[np.float64]:
    """Fourier-space propagator on an L x L periodic lattice (Eq. 16 with lattice wave
    numbers); index [ky, kx] as numpy's fft2 of an array indexed [y, x]."""
    q = 2.0 * np.sin(np.pi * np.fft.fftfreq(size))
    qx, qy = np.meshgrid(q, q, indexing="xy")
    q2 = qx * qx + qy * qy
    with np.errstate(invalid="ignore", divide="ignore"):
        g = -4.0 * qx * qx * qy * qy / (q2 * q2)
    g[0, 0] = -1.0
    return np.asarray(g, dtype=float)


def uniform_propagator(size: int) -> NDArray[np.float64]:
    """Mean-field comparison: the same local drop and the same total, spread evenly over
    every other site."""
    n = size * size
    self_term = float(np.real(np.fft.ifft2(lattice_propagator(size)))[0, 0])
    real = np.full((size, size), (-1.0 - self_term) / (n - 1))
    real[0, 0] = self_term
    return np.asarray(np.real(np.fft.fft2(real)), dtype=float)


def real_kernel(g: NDArray[np.float64]) -> NDArray[np.float64]:
    """Stress change per unit 2 mu eps0 at every site, for an event at site (0, 0);
    index [y, x]."""
    return np.asarray(np.real(np.fft.ifft2(g)), dtype=float)


class ElastoplasticEngine(SteppedEngine):
    """Engine E7 for elastoplastic flow (see the module docstring)."""

    code = "E7"
    default_max_steps = 10_000_000
    time_label = "Time"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: ElastoplasticRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ElastoplasticRule)
        v = self._values(params, rule)
        if v["size"] != int(v["size"]) or v["size"] < 2:
            raise ValueError(f"{spec.id}: size must be a whole number of at least two")
        for name in ("shear_modulus", "yield_stress", "plastic_strain", "shear_rate", "dt",
                     "duration"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        if not 0 <= v["disorder"] < 1:
            raise ValueError(f"{spec.id}: disorder must be at least 0 and below 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "redistribution": rule.redistribution}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("mean shear stress", "shear strain", "plastic events", "triggered events",
                "plastic strain")

    def _thresholds(self, state: SteppedState, count: int) -> NDArray[np.float64]:
        c = state.compiled.data
        lo, hi = c["yield_stress"] * (1 - c["disorder"]), c["yield_stress"] * (1 + c["disorder"])
        return np.asarray(state.data["rng"].uniform(lo, hi, count), dtype=float)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        size = int(c["size"])
        g = (lattice_propagator(size) if c["redistribution"] == "quadrupolar"
             else uniform_propagator(size))
        state.data.update(rng=generator(state.seed), size=size, g=g,
                          stress=np.zeros((size, size)), plastic=np.zeros((size, size)),
                          avalanches=[], events=0, triggered=0, capped=False,
                          history=[], row=[0.0, 0.0, 0.0, 0.0, 0.0])
        state.data["threshold"] = self._thresholds(state, size * size).reshape(size, size)

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        mu, eps0 = c["shear_modulus"], c["plastic_strain"]
        stress, threshold, plastic = d["stress"], d["threshold"], d["plastic"]
        stress += mu * c["shear_rate"] * c["dt"]
        events = triggered = rounds = 0
        limit = MAX_ROUNDS_PER_SITE * d["size"] ** 2
        while True:
            unstable = stress >= threshold
            n = int(unstable.sum())
            if n == 0:
                break
            if rounds >= limit:
                d["capped"] = True
                break
            if rounds > 0:
                triggered += n
            events += n
            rounds += 1
            field = unstable.astype(float)
            stress += 2.0 * mu * eps0 * np.real(np.fft.ifft2(d["g"] * np.fft.fft2(field)))
            plastic += eps0 * field
            threshold[unstable] = self._thresholds(state, n)
        if events:
            d["avalanches"].append(events)
        d["events"] += events
        d["triggered"] += triggered
        state.time = (state.step + 1) * c["dt"]
        strain = c["shear_rate"] * state.time
        d["row"] = [float(stress.mean()), strain, float(events), float(triggered),
                    float(plastic.mean())]
        d["history"].append(float(stress.mean()))
        if d["capped"]:
            return "size-limit"
        return "time-limit" if state.time >= c["duration"] - 1e-9 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        size = d["size"]
        kick = 2.0 * c["shear_modulus"] * c["plastic_strain"] * real_kernel(d["g"])
        others = np.delete(kick.ravel(), 0)
        history = np.array(d["history"]) if d["history"] else np.zeros(1)
        late = history[len(history) // 2:]
        aval = np.array(d["avalanches"], dtype=float)
        return {
            "sites": size * size,
            "self_kick": float(kick[0, 0]),
            "axis_neighbour_kick": float(kick[0, 1]),
            "diagonal_neighbour_kick": float(kick[1, 1]),
            "share_of_kicks_positive": float(np.mean(others > 0)),
            "mean_stress_drop_per_event": float(-kick.mean()),
            "layer_sums": kick.sum(axis=1).tolist(),
            "flow_stress": float(late.mean()),
            "flow_stress_spread": float(late.std()),
            "plastic_events": int(d["events"]),
            "triggered_share": float(d["triggered"] / d["events"]) if d["events"] else 0.0,
            "largest_avalanche": int(aval.max()) if aval.size else 0,
            "mean_avalanche": float(aval.mean()) if aval.size else 0.0,
            "avalanche_sizes": [int(a) for a in d["avalanches"]],
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        size = d["size"]
        y, x = np.divmod(np.arange(size * size), size)
        return {"shear_stress": d["stress"].ravel().copy(),
                "yield_threshold": d["threshold"].ravel().copy(),
                "plastic_strain": d["plastic"].ravel().copy(),
                "x": x.astype(float), "y": y.astype(float)}
