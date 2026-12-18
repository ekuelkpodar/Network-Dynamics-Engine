"""Engine E1, the nested purification protocol of the quantum repeater
(H.-J. Briegel, W. Dür, J. I. Cirac, P. Zoller, Phys. Rev. Lett. 81, 5932
(1998); read as arXiv quant-ph/9803056v1).

Executes :class:`~unde.spec.QuantumRepeaterRule` with no given network.
The channel is cut into N = L^n segments, each holding an elementary pair
of fidelity F1 (a Werner state).  One step is one nesting level: L pairs
of the current fidelity F are connected (Eq. 5), and the resulting L-pair
is purified by repeated recurrence steps (Eq. 6), each of which takes two
pairs and succeeds with probability p_succ, until the fidelity is at least
F1 again.  M = prod over steps of 2 / p_succ is the mean number of L-pairs
used per purified pair, and the run counts R = prod over levels of L M
elementary pairs (Eq. 1).  It also draws, at each level, how many L-pairs
one purified pair actually used (failed steps are repeated with fresh
pairs).  The run stops after n levels, or when a level cannot be purified
(F_L at or below F_min, or the target above F_max).

With ``purify=False`` all N pairs are connected at once (Eq. 5 with L = N).
"""

from __future__ import annotations

from math import log10
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_repeater import qr_connection_fidelity, qr_purification
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, QuantumRepeaterRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

SAMPLE_LIMIT = 100_000


def _consumed(rng: np.random.Generator, probs: list[float], m: int) -> int:
    """L-pairs used to obtain one pair after m purification steps."""
    if m == 0:
        return 1
    total = 0
    while True:
        total += _consumed(rng, probs, m - 1) + _consumed(rng, probs, m - 1)
        if rng.random() < probs[m - 1]:
            return total


class QuantumRepeaterEngine(SteppedEngine):
    """Engine E1 for the nested purification protocol (see the module docstring)."""

    code = "E1"
    default_max_steps = 1_000
    substrate_kinds = ("none",)
    time_label = "Level"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, QuantumRepeaterRule)
        for name, low in ((rule.segments_param, 2), (rule.levels_param, 1)):
            x = float(params[name])
            if x != int(x) or x < low:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least {low}")
        if not 0.25 < float(params[rule.fidelity_param]) <= 1:
            raise ValueError(f"{spec.id}: {rule.fidelity_param} must be in (1/4, 1]")
        for name in (rule.p1_param, rule.p2_param, rule.eta_param):
            if not 0.5 < float(params[name]) <= 1:
                raise ValueError(f"{spec.id}: {name} must be in (1/2, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, QuantumRepeaterRule)
        return {"L": int(float(params[rule.segments_param])), "n": int(float(params[rule.levels_param])),
                "F1": float(params[rule.fidelity_param]), "p1": float(params[rule.p1_param]),
                "p2": float(params[rule.p2_param]), "eta": float(params[rule.eta_param]), "purify": rule.purify}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("fidelity", "fidelity after connection", "purification steps", "log10 elementary pairs")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        d.update(rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 557]))),
                 F=c["F1"], FL=c["F1"], m=0, log_r=0.0, length=1, ok=True, M=[], sampled=[], steps=[],
                 connected=[])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["F"], d["FL"], float(d["m"]), d["log_r"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        L, F1 = c["L"], c["F1"]
        state.time = float(state.step + 1)
        if not c["purify"]:
            n_seg = L ** c["n"]
            d["FL"] = d["F"] = qr_connection_fidelity(F1, n_seg, c["p1"], c["p2"], c["eta"])
            d["length"], d["log_r"] = n_seg, log10(n_seg)
            d["connected"].append(d["FL"])
            return "absorbed"
        f = qr_connection_fidelity(d["F"], L, c["p1"], c["p2"], c["eta"])
        d["FL"] = f
        d["connected"].append(f)
        probs: list[float] = []
        copies = 1.0
        while f < F1:
            new, ps = qr_purification(f, c["p2"], c["eta"])
            if new <= f or len(probs) >= 200:
                d["ok"] = False
                break
            probs.append(ps)
            copies *= 2 / ps
            f = new
        d["m"] = len(probs)
        d["steps"].append(len(probs))
        if not d["ok"]:
            return "absorbed"
        d["F"] = f
        d["M"].append(copies)
        # Sampling the consumption costs about `copies` draws: skip it (-1)
        # when a level needs more than SAMPLE_LIMIT pairs.
        d["sampled"].append(_consumed(d["rng"], probs, len(probs)) if copies <= SAMPLE_LIMIT else -1)
        d["log_r"] += log10(L * copies)
        d["length"] *= L
        return "absorbed" if state.step + 1 >= c["n"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        return {"success": bool(d["ok"]), "final_fidelity": float(d["F"]), "segments_spanned": int(d["length"]),
                "levels_done": len(d["M"]), "log10_elementary_pairs": float(d["log_r"]),
                "mean_copies": float(np.exp(np.mean(np.log(d["M"])))) if d["M"] else float("nan")}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"copies": np.asarray(d["M"], np.float64), "sampled_copies": np.asarray(d["sampled"], np.int64),
                "purification_steps": np.asarray(d["steps"], np.int64),
                "connected_fidelity": np.asarray(d["connected"], np.float64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
