"""Engine E3, market scoring rule (R. Hanson, 'Logarithmic market scoring
rules for modular combinatorial information aggregation', J. Prediction
Markets 1 (2007)).

Executes :class:`~unde.spec.MarketScoringRule` with no network.  The source
gives the rule and its costs but no trader model; here each trader holds
the current report as its prior, sees one private signal of the true
event, and reports its posterior, the report that maximises its expected
payment under a proper scoring rule (p. 5).  Each report is paid
s_i(r_t) - s_i(r_(t-1)) in the true event i, so the patron's total is
s_i(r_T) - s_i(r_0) (p. 7).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_lmsr import msr_entropy, msr_score
from ..run.config import InitSpec, StopSpec
from ..spec import MarketScoringRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

MAX_BASE = 12


class MarketScoringEngine(SteppedEngine):
    """Engine E3 for the market scoring rule (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    substrate_kinds = ("none",)
    time_label = "Trader"

    def _values(self, params: dict[str, Any], rule: MarketScoringRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in
                ("base", "liquidity", "traders", "accuracy")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, MarketScoringRule)
        v = self._values(params, rule)
        if v["base"] != int(v["base"]) or not 1 <= v["base"] <= MAX_BASE:
            raise ValueError(f"{spec.id}: {rule.base_param} must be a whole number from 1 to {MAX_BASE}")
        if v["traders"] != int(v["traders"]) or v["traders"] < 1:
            raise ValueError(f"{spec.id}: {rule.traders_param} must be a whole number of at least 1")
        if v["liquidity"] <= 0 or not 0 <= v["accuracy"] <= 1:
            raise ValueError(f"{spec.id}: the liquidity must be positive and the accuracy in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, MarketScoringRule)
        v = self._values(params, rule)
        return {**v, "I": 2 ** int(v["base"]), "T": int(v["traders"]), "scoring": rule.scoring}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("price of the true event", "entropy of the report", "patron's payments so far")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 347])))
        r0 = rng.dirichlet(np.ones(c["I"]))
        true = int(rng.choice(c["I"], p=r0))
        state.data.update(rng=rng, r0=r0, r=r0.copy(), true=true, paid=0.0, pay=[], gain=[], signals=[])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["r"][d["true"]]), msr_entropy(d["r"]), d["paid"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n, q, b = c["I"], c["accuracy"], c["liquidity"]
        sig = d["true"] if d["rng"].random() < q else int(d["rng"].integers(n))
        like = np.full(n, (1.0 - q) / n)
        like[sig] += q
        old = d["r"]
        new = old * like
        new = new / new.sum()
        ds = msr_score(new, b, c["scoring"]) - msr_score(old, b, c["scoring"])
        d["pay"].append(float(ds[d["true"]]))
        d["gain"].append(float(new @ ds))  # the trader's expected gain under its own belief
        d["signals"].append(sig)
        d["paid"] += float(ds[d["true"]])
        d["r"] = new
        state.time = float(state.step + 1)
        return "absorbed" if state.step + 1 >= c["T"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        b, s = c["liquidity"], c["scoring"]
        final = msr_score(d["r"], b, s) - msr_score(d["r0"], b, s)
        sure = msr_score(np.eye(c["I"])[d["true"]], b, s) if s == "quadratic" else None
        out: dict[str, Any] = {
            "events": c["I"], "true_event": d["true"], "final_true_price": float(d["r"][d["true"]]),
            "initial_true_price": float(d["r0"][d["true"]]), "patron_cost": d["paid"],
            "cost_from_reports": float(final[d["true"]]),
            "initial_entropy": msr_entropy(d["r0"]), "final_entropy": msr_entropy(d["r"]),
            "smallest_expected_gain": float(min(d["gain"])) if d["gain"] else float("nan"),
        }
        if s == "log":
            out["log_cost_bound"] = b * msr_entropy(d["r0"])
        elif sure is not None:
            out["cost_if_sure"] = float(sure[d["true"]] - msr_score(d["r0"], b, s)[d["true"]])
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"initial_price": d["r0"].copy(), "final_price": d["r"].copy(),
                "is_true_event": (np.arange(len(d["r"])) == d["true"]).astype(np.float64)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"signal": np.array(d["signals"], np.int64), "payment": np.array(d["pay"]),
                "expected_gain": np.array(d["gain"])}
