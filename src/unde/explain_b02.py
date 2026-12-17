"""Explanations for the models of batch B02 on engine E1.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b01`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import HerdingClusterRule, ModelSpec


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
