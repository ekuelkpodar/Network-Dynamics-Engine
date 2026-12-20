"""Engine E4, the spiking network with dynamical synapses of A. Levina,
J. M. Herrmann and T. Geisel (Nature Physics 3 (2007) 857-860).

Executes :class:`~unde.spec.DynamicalSynapseRule` with no network: the
source studies the fully connected case for analytical tractability.
``neurons`` integrate-and-fire units hold a membrane potential
0 < h_i < theta = 1.  One step of the clock is the external drive
interval tau: a neuron drawn at random gains ``external_input``, and
whenever a potential passes threshold the neuron spikes, is reset by
h -> h - theta, and delivers u J_ij / N to every neuron (Eq. 1).  The
spike delay tau_d is far below tau, so the avalanche it starts is run
out within the step, and no external input arrives while it runs.

Between spikes each synapse recovers towards alpha / u on the slow
scale tau_J = nu N steps, and a spike of the presynaptic neuron j takes
a fraction u of what is left (Eq. 2).  Since Eq. 2 depends on the
presynaptic neuron alone, every synapse out of j carries the same
strength, and the engine keeps one strength per neuron rather than N^2
of them; that is exact, not an approximation, for the uniform start the
source describes.

The size of an avalanche is the number of neurons that take part in it,
as the source defines it.  With ``static`` set the synapses do not move
at all and every connection carries the uniform strength ``alpha``,
which is the a0 of Eq. 11 and of Fig. 3.

The leaky generalisation of Eq. 5 is not built: that equation carries a
compensatory current C which the source describes only as depending on
the leak time, and the behaviour of the network turns on its value,
since any current large enough to carry a neuron to threshold carries
every neuron there at once.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_dynsyn import mean_avalanche_size, power_law_fit
from ..run.config import InitSpec, StopSpec
from ..spec import DynamicalSynapseRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("neurons", "alpha", "usage", "recovery", "external_input", "settle")


class DynamicalSynapseEngine(SteppedEngine):
    """Engine E4 for the network with depressive synapses (see the module docstring)."""

    code = "E4"
    default_max_steps = 60000
    substrate_kinds = ("none",)
    time_label = "Drive interval"

    def _values(self, params: dict[str, Any], rule: DynamicalSynapseRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DynamicalSynapseRule)
        v = self._values(params, rule)
        if v["neurons"] < 2 or v["neurons"] != int(v["neurons"]):
            raise ValueError(f"{spec.id}: the network needs at least two whole neurons")
        if not 0 < v["usage"] <= 1:
            raise ValueError(f"{spec.id}: u is the fraction of transmitter a spike uses, so it "
                             "lies in (0, 1]")
        if v["alpha"] <= 0:
            raise ValueError(f"{spec.id}: alpha, the fully recovered strength, must be positive")
        if rule.static and v["alpha"] >= 1:
            raise ValueError(f"{spec.id}: a static network with a0 >= 1 never stops firing")
        if not 1 < v["recovery"] < v["neurons"]:
            raise ValueError(f"{spec.id}: the source takes 1 < nu << N, so nu lies between one "
                             "and the number of neurons")
        if not 0 < v["external_input"] < 1:
            raise ValueError(f"{spec.id}: the external input must move a neuron part of the way "
                             "to the threshold theta = 1")
        if v["settle"] < 0 or v["settle"] != int(v["settle"]):
            raise ValueError(f"{spec.id}: the settling steps must be a whole number, zero or more")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DynamicalSynapseRule)
        v = self._values(params, rule)
        n = int(v["neurons"])
        return {**v, "neurons": n, "settle": int(v["settle"]),
                "tau_j": v["recovery"] * n, "static": rule.static}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("avalanche size", "mean synaptic strength", "mean potential", "firing neurons")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n = c["neurons"]
        strength = np.full(n, c["alpha"] / c["usage"], dtype=np.float64)
        state.data.update(rng=rng, strength=strength,
                          potential=rng.random(n), steps=0, size=0, sizes=[],
                          spikes=0, all_spikes=0, strength_sum=0.0, strength_count=0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        mean = c["alpha"] if c["static"] else float(np.mean(d["strength"]))
        return [float(d["size"]), mean, float(np.mean(d["potential"])), float(d["spikes"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n, u = c["neurons"], c["usage"]
        rng, potential, strength = d["rng"], d["potential"], d["strength"]
        if not c["static"]:
            top = c["alpha"] / u
            strength += (top - strength) * -np.expm1(-1.0 / c["tau_j"])
        potential[rng.integers(n)] += c["external_input"]

        took_part = np.zeros(n, dtype=bool)
        spikes = 0
        firing = np.flatnonzero(potential > 1.0)
        while firing.size:
            spikes += int(firing.size)
            took_part[firing] = True
            if c["static"]:
                potential += c["alpha"] * firing.size / n
            else:
                if d["steps"] >= c["settle"]:
                    d["strength_sum"] += float(np.sum(strength[firing]))
                    d["strength_count"] += int(firing.size)
                potential += u * float(np.sum(strength[firing])) / n
                strength[firing] *= 1.0 - u
            potential[firing] -= 1.0
            firing = np.flatnonzero(potential > 1.0)

        size = int(np.count_nonzero(took_part))
        d["steps"] += 1
        d["all_spikes"] += spikes
        d.update(size=size, spikes=spikes)
        if size and d["steps"] > c["settle"]:
            d["sizes"].append(size)
        state.time = float(d["steps"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = c["neurons"]
        sizes = np.asarray(d["sizes"], dtype=np.int64)
        exponent, deviation = power_law_fit(sizes, n) if sizes.size else (float("nan"),
                                                                         float("nan"))
        if c["static"]:
            a0 = float(c["alpha"])
        elif d["strength_count"]:
            a0 = float(c["usage"] * d["strength_sum"] / d["strength_count"])
        else:
            a0 = float("nan")
        mean_size = float(np.mean(sizes)) if sizes.size else float("nan")
        whole = float(np.mean(sizes >= 0.9 * n)) if sizes.size else float("nan")
        return {"avalanches": int(sizes.size),
                "mean_avalanche_size": mean_size,
                "largest_avalanche": int(sizes.max()) if sizes.size else 0,
                "share_spanning_the_network": whole,
                "mean_strength_times_u": a0,
                "predicted_mean_size": mean_avalanche_size(min(a0, 1.0 - 1e-12), n)
                if np.isfinite(a0) else float("nan"),
                "power_law_exponent": exponent,
                "deviation_from_power_law": deviation,
                "mean_interspike_interval": (float(d["steps"] * n / d["all_spikes"])
                                             if d["all_spikes"] else float("nan"))}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The avalanche-size distribution, to compare with Eq. 11."""
        sizes = np.asarray(state.data["sizes"], dtype=np.int64)
        n = state.compiled.data["neurons"]
        counts = (np.bincount(sizes, minlength=n + 1)[1:n + 1] if sizes.size
                  else np.zeros(n, dtype=np.int64))
        total = counts.sum() or 1
        return {"avalanche_size": np.arange(1, n + 1, dtype=np.float64),
                "probability": np.asarray(counts / total, dtype=np.float64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"potential": np.asarray(state.data["potential"], dtype=np.float64),
                "synaptic_strength": np.asarray(state.data["strength"], dtype=np.float64)}
