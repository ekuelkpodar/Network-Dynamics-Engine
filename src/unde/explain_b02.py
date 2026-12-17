"""Explanations for the models of batch B02 on engine E1.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b01`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from .spec import CoherentNoiseRule, HerdingClusterRule, ModelSpec


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HerdingClusterRule):
        n, a, lam = (_sym(spec, rule.agents_param), _sym(spec, rule.activation_param),
                     _sym(spec, rule.liquidity_param))
        return [
            f"There is no given network: {n} traders start alone, with no links between them.",
            "At every iteration one trader is picked at random.",
            f"With probability {a} the trader decides to trade, buying or selling with equal chance. "
            "Every trader in its cluster (all traders it is joined to through links) places the same "
            "order at once, and then all links in that cluster are removed.",
            "Otherwise the trader makes a link to another trader picked at random, which can join "
            "two clusters into one.",
            f"The log price moves by the signed order size divided by {lam}.",
            f"A small {a} means many links per order, so clusters grow large and some orders are "
            "huge: the returns get fat tails.",
        ]
    if isinstance(rule, CoherentNoiseRule):
        n, f, sig, m = (_sym(spec, rule.agents_param), _sym(spec, rule.renewal_param),
                        _sym(spec, rule.stress_param), _sym(spec, rule.types_param))
        shape = ("proportional to exp(-(η/σ)^2), a Gaussian cut at 0" if rule.stress == "gaussian"
                 else "exponential, exp(-η/σ)/σ")
        return [
            f"There is no given network: {n} agents each hold {m} thresholds between 0 and 1, the "
            "stress they withstand before giving way. They start uniformly at random.",
            f"At every step a fixed share {f} of the agents, picked at random, get new random "
            "thresholds (ageing).",
            f"Then a common stress level is drawn for each of the {m} types of stress; its "
            f"distribution is {shape}, with scale {sig}.",
            "Every agent with a threshold below the stress of its type gives way and gets all its "
            "thresholds renewed. The number that give way together is the avalanche size.",
            "The agents never interact: an avalanche is many agents hit by the same stress at once.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, in words, or ``None``."""
    if isinstance(rule, HerdingClusterRule):
        return [
            "One row per order; the time axis counts iterations.",
            "order size: the signed number of traders who traded together (positive for a buy).",
            "log price: the logarithm of the price, which moves by the order size over lambda.",
            "connectivity: the mean number of links per trader; largest cluster: the size of the "
            "biggest group of linked traders.",
            "Over a long run the order sizes fall off as a power law with exponent about 1.5 when "
            "a is small (Eguíluz, Zimmermann 2000, Fig. 2).",
        ]
    if isinstance(rule, CoherentNoiseRule):
        return [
            "avalanche size: how many agents gave way to the stress at this step.",
            "mean threshold: the average threshold, which rises as weak agents are removed; "
            "lowest threshold: the weakest agent left.",
            "Over a long run the avalanche sizes are flat up to about N sigma f and then fall off as "
            "a power law with exponent near 2 (Newman, Sneppen 1996, Fig. 1); large avalanches are "
            "followed by aftershocks.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> list[str]:
    """Remarks on particular parameter values."""
    out: list[str] = []
    rule = spec.rule
    if isinstance(rule, HerdingClusterRule):
        a = float(params[rule.activation_param])
        if a >= 1.0:
            out.append("With a = 1 no links are ever made: every order is placed by a single trader.")
        elif a > 0.0:
            out.append(f"The herding parameter h = 1/a - 1 is {1.0 / a - 1.0:.3g}: the expected "
                       "number of links made per order.")
    if isinstance(rule, CoherentNoiseRule):
        n, f = float(params[rule.agents_param]), float(params[rule.renewal_param])
        sigma = float(params[rule.stress_param])
        if round(f * n) == 0 and f > 0:
            out.append("f N rounds to 0 agents: no thresholds are renewed by ageing.")
        if sigma > 0 and f < math.exp(-1.0 / sigma):
            out.append("With f below e^(-1/sigma) the source finds that the power law breaks down.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, params: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons a run cannot start, in words."""
    out: list[str] = []
    if isinstance(rule, HerdingClusterRule):
        if float(params[rule.activation_param]) <= 0.0:
            out.append(f"{spec.name} needs a above 0: with a = 0 no trader ever places an order.")
        if float(params[rule.liquidity_param]) <= 0.0:
            out.append(f"{spec.name} needs lambda above 0.")
    return out
