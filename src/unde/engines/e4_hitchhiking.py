"""Engine E4, the hitch-hiking effect of a favourable gene (J. Maynard
Smith and J. Haigh, Genet. Res. Camb. 23 (1974)).

Executes :class:`~unde.spec.HitchhikingRule` with no network.  One step
is one generation of the deterministic map: the haploid Eqs. 1-4, or
Eqs. 15-17 with dominance h in the ``diploid`` variant.  The sweep is
taken to have finished when the favourable allele reaches 1 - p0, the
point the source uses for the dominant case.
"""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import HitchhikingRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("s", "c", "h", "p0", "r0")


class HitchhikingEngine(SteppedEngine):
    """Engine E4 for the hitch-hiking effect (see the module docstring)."""

    code = "E4"
    default_max_steps = 5000
    substrate_kinds = ("none",)
    time_label = "Generation"

    def _values(self, params: dict[str, Any], rule: HitchhikingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, HitchhikingRule)
        v = self._values(params, rule)
        if v["s"] <= 0:
            raise ValueError(f"{spec.id}: the source takes the substituted allele to be favourable, s > 0")
        if not 0 <= v["c"] <= 0.5:
            raise ValueError(f"{spec.id}: the recombination fraction must be between 0 and 1/2")
        if not 0 < v["p0"] < 1 or not 0 <= v["r0"] <= 1:
            raise ValueError(f"{spec.id}: 0 < p0 < 1 and 0 <= R0 <= 1")
        if not 0 <= v["h"] <= 1:
            raise ValueError(f"{spec.id}: the dominance of the favourable allele must be between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, HitchhikingRule)
        return {**self._values(params, rule), "diploid": rule.diploid}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("favourable allele B", "A among B chromosomes", "A among b chromosomes",
                "neutral allele A", "heterozygosity")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(p=c["p0"], q=0.0, r=c["r0"])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        a = d["p"] * d["q"] + (1 - d["p"]) * d["r"]
        return [d["p"], d["q"], d["r"], a, 2 * a * (1 - a)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        p, q, r, s, rec, h = d["p"], d["q"], d["r"], c["s"], c["c"], c["h"]
        if c["diploid"]:  # Eqs. 15-17
            mean = 1 + s * p * (2 * h + p * (1 - 2 * h))
            dp = s * p * (1 - p) * (h + p * (1 - 2 * h)) / mean
            dq = rec * (1 + h * s) * (1 - p) * (r - q) / (1 + s * (h + p * (1 - h)))
            dr = rec * (1 + h * s) * p * (q - r) / (1 + s * h * p)
            p, q, r = p + dp, q + dq, r + dr
        else:  # Eqs. 1-4
            w = 1 + p * s
            p, q, r = (p * (1 + s) / w, q + rec * (1 - p) * (r - q) / w,
                       r + rec * (1 + s) * p * (q - r) / w)
        d["p"], d["q"], d["r"] = p, min(max(q, 0.0), 1.0), min(max(r, 0.0), 1.0)
        state.time = float(state.step + 1)
        return "absorbed" if p >= 1 - c["p0"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        a = d["p"] * d["q"] + (1 - d["p"]) * d["r"]
        return {"generations": state.step, "final_p": d["p"], "q_final": d["q"],
                "q_over_r0": d["q"] / c["r0"] if c["r0"] > 0 else float("nan"),
                "neutral_allele_frequency": a, "final_heterozygosity": 2 * a * (1 - a)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
