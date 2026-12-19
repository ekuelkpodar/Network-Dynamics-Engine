"""Engine E4, spike-timing-dependent plasticity (S. Song, K. D. Miller
and L. F. Abbott, Nature Neuroscience 3 (2000) 919-926).

Executes :class:`~unde.spec.StdpRule` with no network.  One
integrate-and-fire neuron receives ``n_exc`` excitatory and ``n_inh``
inhibitory Poisson inputs and modifies its excitatory synapses by the
rule of Methods: a trace P_a rises by A+ at each presynaptic spike and a
trace M falls by A- at each postsynaptic spike, each decaying with
``tau_stdp``; a presynaptic spike adds M g_max to its own peak
conductance and a postsynaptic spike adds P_a g_max to every one, with
the conductances held inside [0, g_max].

The membrane and synaptic constants are the ones Methods gives (tau_m =
20 ms, V_rest = -70 mV, threshold -54 mV, reset -60 mV, E_ex = 0 mV,
E_in = -70 mV, both synaptic decays 5 ms) and are not parameters.  The
membrane equation is integrated with an exponential step over ``dt``,
holding the conductances fixed across the step; the source gives no step
size, and the step matters: a coarser step leaves the neuron firing
faster.  One engine step covers ``block`` of simulated time, so the
recorded series are block averages rather than single spikes.

With ``correlated`` set, the input rates fluctuate as in Methods for
Fig. 5: every exponentially distributed interval of mean ``tau_c`` the
rate of synapse a becomes r(1 + x_a + c_a y) with a shared y, so that
inputs with larger correlation parameters c_a fluctuate together.  With
``rate_spread`` set the synapses instead keep fixed rates spread evenly
from ``rate_exc`` to ``rate_high`` (Fig. 5c).  With ``frozen`` set the
conductances never change, which is the fixed-synapse comparison of
Section 2.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_stdp import (
    E_EXCITATORY,
    E_INHIBITORY,
    TAU_M,
    TAU_SYNAPSE,
    V_RESET,
    V_REST,
    V_THRESHOLD,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, StdpRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("n_exc", "n_inh", "rate_exc", "rate_inh", "rate_high", "g_max", "g_inh", "a_plus",
         "ratio", "tau_stdp", "correlation", "tau_c", "start_fraction", "dt", "block")
SPREAD = 0.5  # the sigma of the rate distribution of Methods, used by the Fig. 5 inputs


class StdpEngine(SteppedEngine):
    """Engine E4 for spike-timing-dependent plasticity (see the module docstring)."""

    code = "E4"
    default_max_steps = 10000
    substrate_kinds = ("none",)
    time_label = "Time (s)"

    def _values(self, params: dict[str, Any], rule: StdpRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, StdpRule)
        v = self._values(params, rule)
        for name in ("n_exc", "n_inh"):
            if v[name] < 0 or v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number of synapses")
        if v["n_exc"] < 1:
            raise ValueError(f"{spec.id}: there must be excitatory synapses to modify")
        if v["rate_exc"] <= 0 or v["rate_inh"] < 0:
            raise ValueError(f"{spec.id}: the input rates must be positive")
        if rule.rate_spread and v["rate_high"] < v["rate_exc"]:
            raise ValueError(f"{spec.id}: the top of the spread of rates must not be below "
                             "the bottom of it")
        if v["g_max"] <= 0 or v["g_inh"] < 0:
            raise ValueError(f"{spec.id}: the peak conductances must be positive")
        if v["a_plus"] <= 0 or v["ratio"] <= 0:
            raise ValueError(f"{spec.id}: the amounts of modification must be positive")
        if v["tau_stdp"] <= 0 or v["tau_c"] <= 0:
            raise ValueError(f"{spec.id}: the time constants must be positive")
        if not 0 <= v["correlation"] < SPREAD:
            raise ValueError(f"{spec.id}: the correlation parameter must lie in [0, 0.5), since "
                             "sigma_a^2 = sigma^2 - c_a^2 has to stay positive")
        if not 0 <= v["start_fraction"] <= 1:
            raise ValueError(f"{spec.id}: the starting conductances are a fraction of g_max")
        if not 0 < v["dt"] <= 0.001:
            raise ValueError(f"{spec.id}: the integration step must be positive and no longer than "
                             "a millisecond, which is already coarse for a 20 ms membrane")
        if v["block"] < v["dt"]:
            raise ValueError(f"{spec.id}: a recorded block must hold at least one step")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, StdpRule)
        v = self._values(params, rule)
        n = int(v["n_exc"])
        if rule.rate_spread and n > 1:
            rates = np.linspace(v["rate_exc"], v["rate_high"], n)
        else:
            rates = np.full(n, v["rate_exc"], dtype=np.float64)
        corr = (np.linspace(0.0, v["correlation"], n) if rule.correlated and n > 1
                else np.zeros(n, dtype=np.float64))
        return {**v, "n": n, "n_inh": int(v["n_inh"]), "rates": rates, "corr": corr,
                "a_minus": v["a_plus"] * v["ratio"], "substeps": max(1, round(v["block"] / v["dt"])),
                "correlated": rule.correlated, "frozen": rule.frozen,
                "rate_spread": rule.rate_spread}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("output rate (Hz)", "mean conductance", "strong synapses", "excitatory conductance")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        state.data.update(
            rng=rng,
            g=np.full(c["n"], c["start_fraction"] * c["g_max"], dtype=np.float64),
            trace=np.zeros(c["n"], dtype=np.float64), scale=1.0, depress=0.0,
            v=V_REST, g_ex=0.0, g_in=0.0, t=0.0, spikes=0, block_spikes=0,
            last_spike=float("nan"), intervals=[], mean_ex=0.0, rates=c["rates"].copy(),
            until=0.0, ex_sum=0.0, ex_steps=0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        g = d["g"]
        return [d["block_spikes"] / c["block"], float(g.mean()) / c["g_max"],
                float((g >= 0.8 * c["g_max"]).mean()), d["mean_ex"]]

    def _draw_rates(self, state: SteppedState) -> None:
        """New input rates for the next interval (Methods, Fig. 5)."""
        c, d = state.compiled.data, state.data
        rng = d["rng"]
        shared = float(rng.normal())
        sigma = np.sqrt(np.maximum(SPREAD ** 2 - c["corr"] ** 2, 0.0))
        own = rng.normal(0.0, 1.0, size=c["n"]) * sigma
        d["rates"] = np.maximum(c["rates"] * (1.0 + own + c["corr"] * shared), 0.0)
        d["until"] = d["t"] + float(rng.exponential(c["tau_c"]))

    def _chunk(self, state: SteppedState, steps: int) -> int:
        """Run ``steps`` substeps at fixed input rates; returns the spikes fired."""
        c, d = state.compiled.data, state.data
        rng = d["rng"]
        dt, n, g_max = c["dt"], c["n"], c["g_max"]
        decay_syn = math.exp(-dt / TAU_SYNAPSE)
        decay_trace = math.exp(-dt / c["tau_stdp"])
        uniform = not (c["correlated"] or c["rate_spread"])
        g, trace = d["g"], d["trace"]
        v, g_ex, g_in = d["v"], d["g_ex"], d["g_in"]
        scale, depress = d["scale"], d["depress"]
        weights = np.cumsum(d["rates"])
        lam_ex = float(weights[-1]) * dt
        lam_in = c["n_inh"] * c["rate_inh"] * dt
        counts = rng.poisson(lam_ex, size=steps)
        counts_in = (rng.poisson(lam_in, size=steps) if lam_in > 0
                     else np.zeros(steps, dtype=np.int64))
        total = int(counts.sum())
        if uniform:
            picks = rng.integers(0, n, size=total)
        else:
            picks = np.searchsorted(weights, rng.random(total) * float(weights[-1]))
        edges = np.concatenate(([0], np.cumsum(counts)))
        fired, ex_sum, t0 = 0, 0.0, d["t"]
        for j in range(steps):
            if counts[j]:
                idx = picks[edges[j]:edges[j + 1]]
                g_ex += float(g[idx].sum())
                if not c["frozen"]:
                    trace[idx] += c["a_plus"] / scale
                    if depress < 0.0:  # weaken on the presynaptic spike (Methods)
                        g[idx] = np.maximum(g[idx] + depress * g_max, 0.0)
            if counts_in[j]:
                g_in += counts_in[j] * c["g_inh"]
            total_g = 1.0 + g_ex + g_in
            v_inf = (V_REST + g_ex * E_EXCITATORY + g_in * E_INHIBITORY) / total_g
            v = v_inf + (v - v_inf) * math.exp(-dt * total_g / TAU_M)
            ex_sum += g_ex
            if v >= V_THRESHOLD:
                v = V_RESET
                fired += 1
                now = t0 + (j + 1) * dt
                if not math.isnan(d["last_spike"]):
                    d["intervals"].append(now - d["last_spike"])
                d["last_spike"] = now
                if not c["frozen"]:
                    depress -= c["a_minus"]
                    g = np.minimum(g + trace * (scale * g_max), g_max)
            g_ex *= decay_syn
            g_in *= decay_syn
            depress *= decay_trace
            scale *= decay_trace
        trace *= scale  # the trace is kept scaled, and brought back at the end of a chunk
        d.update(g=g, trace=trace, scale=1.0, depress=depress, v=v, g_ex=g_ex, g_in=g_in,
                 t=t0 + steps * dt)
        d["ex_sum"] = d["ex_sum"] + ex_sum
        d["ex_steps"] = d["ex_steps"] + steps
        return fired

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        left, fired = c["substeps"], 0
        d["ex_sum"], d["ex_steps"] = 0.0, 0
        while left > 0:
            if c["correlated"]:
                if d["t"] >= d["until"]:
                    self._draw_rates(state)
                # the rates hold until the end of their interval, and no longer
                here = max(1, min(left, round((d["until"] - d["t"]) / c["dt"])))
            else:
                here = left
            fired += self._chunk(state, here)
            left -= here
        d["block_spikes"] = fired
        d["spikes"] += fired
        d["mean_ex"] = d["ex_sum"] / max(d["ex_steps"], 1)
        state.time = d["t"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        g = d["g"] / c["g_max"]
        rows = state.rows
        late = rows[len(rows) // 2:] if len(rows) > 3 else rows
        intervals = np.asarray(d["intervals"], dtype=np.float64)
        half = intervals[len(intervals) // 2:]
        cv = float(half.std() / half.mean()) if len(half) > 3 and half.mean() > 0 else float("nan")
        excitatory = float(np.mean([r[3] for r in late]))
        ratio = ((c["n_inh"] * c["rate_inh"] * c["g_inh"] * TAU_SYNAPSE
                  * (V_THRESHOLD - E_INHIBITORY) + (V_THRESHOLD - V_REST))
                 / (excitatory * (E_EXCITATORY - V_THRESHOLD))) if excitatory > 0 else float("nan")
        gradient = float("nan")
        marker = c["corr"] if c["correlated"] else (c["rates"] if c["rate_spread"] else None)
        if marker is not None and float(np.std(marker)) > 0:
            gradient = float(np.corrcoef(marker, g)[0, 1])
        return {"output_rate": float(np.mean([r[0] for r in late])),
                "coefficient_of_variation": cv,
                "mean_conductance": float(g.mean()),
                "strong_synapses": float((g >= 0.8).mean()),
                "weak_synapses": float((g <= 0.2).mean()),
                "middling_synapses": float(((g > 0.2) & (g < 0.8)).mean()),
                "excitatory_conductance": excitatory,
                "inhibition_excitation_ratio": ratio,
                "input_gradient": gradient,
                "spikes": d["spikes"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c = state.compiled.data
        out: dict[str, NDArray[Any]] = {"conductance": state.data["g"] / c["g_max"]}
        if c["correlated"]:
            out["correlation_parameter"] = np.asarray(c["corr"], dtype=np.float64)
        if c["rate_spread"]:
            out["input_rate"] = np.asarray(c["rates"], dtype=np.float64)
        return out
