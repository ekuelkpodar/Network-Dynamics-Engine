"""Explanations for three cascade models: the fibre bundle and the efficiency
cascade (engine E7) and default contagion between banks (engine E2).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import ActivationRule, EfficiencyRule, FiberBundleRule, ModelSpec


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def _is_default_contagion(rule: Any) -> bool:
    return isinstance(rule, ActivationRule) and rule.threshold_denominator_param is not None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if _is_default_contagion(rule):
        k, a = _sym(spec, rule.threshold_param), _sym(spec, rule.threshold_denominator_param)
        return [
            "Every node is a bank. A link from one bank to another means that the first owes the "
            "second money. On a network without directions every link stands for two debts, one each way.",
            f"What the other banks owe a bank, {a} in total, is spread evenly over the banks that owe it. "
            f"A bank also has a capital buffer {k}: the loss it can take.",
            "When a bank defaults, every bank it owes loses that claim completely. A bank defaults when "
            "its losses exceed its buffer, which is when the share of its debtors that have defaulted "
            f"is larger than {k} / {a}. A default is permanent.",
            "A loss exactly equal to the buffer is a special case that the source's own equations "
            f"decide in two ways; the parameter '{rule.threshold_tie_param}' says which applies.",
            "The run starts with the chosen bank or banks in default. Time advances in rounds: all "
            "banks brought down by the defaults so far default together in the next round. The run "
            "ends in the first round without a new default.",
            "A bank's other assets keep their full value and nothing is recovered from a defaulted "
            "bank. A bank that nobody owes anything cannot be brought down by others.",
            "In the lists and charts a bank in default is shown as 'active'.",
        ]
    if isinstance(rule, FiberBundleRule):
        s, xr, rho = _sym(spec, rule.stress), _sym(spec, rule.scale), _sym(spec, rule.index)
        return [
            f"Every node is a fibre. Together the fibres carry a fixed load: {s} per fibre, counting "
            "all fibres, broken or not.",
            "Each fibre has its own breaking threshold, drawn at random at the start of every run: "
            f"uniformly between 0 and {xr}, or from a Weibull distribution with reference value {xr} "
            f"and index {rho}.",
            "A fibre whose stress reaches its threshold breaks. It stays broken and carries nothing.",
            "With equal sharing the whole load is carried in equal parts by the fibres still intact; "
            "the links of the network play no part. With local sharing the load of a broken fibre "
            "goes to the intact fibres linked to it; a connected group of broken fibres passes its "
            "whole load, in equal parts, to the intact fibres on its border.",
            "Each step works out the stress on every intact fibre and breaks every fibre that has "
            "reached its threshold, all at once. Breaking raises the stress on the others, so more "
            "may break in the next step.",
            "The run ends with the first step in which nothing breaks, or when no fibre is left.",
        ]
    if isinstance(rule, EfficiencyRule):
        al = _sym(spec, rule.tolerance)
        return [
            "Every link has an efficiency: 1 at the start (or the link weight, if the network has "
            "weights). The cost of a path is the sum of 1 / efficiency over its links.",
            "One unit of traffic travels between every pair of connected nodes along the cheapest "
            "path (split equally if several are equally cheap). A node's load is the amount of "
            "traffic passing through it.",
            f"Each node's capacity is {al} times its load in the intact network.",
            "The chosen node or nodes are removed and traffic finds new paths.",
            "At every step each node whose load is above its capacity is congested. It is not "
            "removed: all its links work at (capacity / load) times their initial efficiency, and a "
            "link between two congested nodes is reduced by both. All other links are back at their "
            "initial efficiency. Then paths and loads are worked out again.",
            "The efficiency of the network is the average, over all pairs of nodes, of 1 / (cost of "
            "their cheapest path); a pair with no path counts 0.",
            "Links recover as soon as their nodes are no longer congested, so the network often does "
            "not come to rest but swings between a few states. The run ends when a state repeats "
            "exactly; the efficiency reported is the average over the repeating cycle.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if _is_default_contagion(rule):
        return [
            "Cascade size: how many banks are in default at the end, the first ones included.",
            "Rounds until no further bank defaulted.",
            "Across many runs, separate two questions: how often a large outbreak happens (the "
            "source counts runs in which more than 5% of banks default) and how large those "
            "outbreaks are. On well-connected networks large outbreaks are rare, but when one "
            "happens nearly every bank defaults.",
        ]
    if isinstance(rule, FiberBundleRule):
        return [
            "Surviving fraction: the share of fibres still intact at the end. 0 means the bundle "
            "has failed completely.",
            "The number of steps in which fibres broke, and the largest stress on an intact fibre "
            "at the end.",
            "Vary the load: below a critical load the bundle loses some fibres and holds; above it "
            "everything breaks. Close to the critical load breaking takes many steps.",
            "Across many runs near the critical load some bundles hold and some fail, because the "
            "thresholds are drawn afresh each time.",
        ]
    if isinstance(rule, EfficiencyRule):
        return [
            "Efficiency of the network before the removal and at the end (the average over the "
            "repeating cycle), and their ratio. A ratio near 1 means the removal was absorbed.",
            "The lowest and highest efficiency within the cycle, and its length (1 means the "
            "network came to rest; 0 means the step limit was reached before any state repeated).",
            "How many nodes are congested at the end.",
            "Compare removing a random node with removing the node with the largest load: on "
            "networks with hubs most random removals do nothing, while the largest-load node can "
            "bring the efficiency of the whole network down.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if _is_default_contagion(rule) and getattr(graph, "kind", "none") == "static":
        assert isinstance(rule, ActivationRule)
        assert rule.threshold_param is not None and rule.threshold_denominator_param is not None
        k, a = p[rule.threshold_param], p[rule.threshold_denominator_param]
        if np.isscalar(k) and np.isscalar(a) and float(k) > 0 and float(a) > 0:  # type: ignore[arg-type]
            ratio = float(k) / float(a)  # type: ignore[arg-type]
            z = float(np.mean(graph.in_degree))
            ties = (rule.threshold_tie_param is None
                    or p[rule.threshold_tie_param] == rule.threshold_tie_activates)
            most = analytic.gai_kapadia_most_debtors(ratio, ties)
            if most < 1:
                out.append(f"The buffer covers the loss of all interbank assets (K / A = {ratio:.3g}): no "
                           "bank can be brought down by the default of others.")
            else:
                out.append(f"K / A = {ratio:.3g}: one defaulting debtor brings down a bank with at most "
                           f"{most} debtor{'s' if most != 1 else ''}; a bank with more debtors needs "
                           "several of them to default.")
                if abs(round(1.0 / ratio) - 1.0 / ratio) < 1e-9:
                    out.append(f"A bank with exactly {round(1.0 / ratio)} debtors loses exactly its buffer "
                               f"when one of them defaults. Here such a bank "
                               f"{'defaults' if ties else 'survives'} ('{rule.threshold_tie_param}'); the "
                               "other setting gives clearly different results on networks where such "
                               "banks are common.")
                window = analytic.gai_kapadia_window_poisson(ratio, ties)
                if window is None:
                    out.append("For a random network with Poisson degrees no connectivity allows "
                               "system-wide contagion from one default (the source's Eq. 18).")
                else:
                    inside = window[0] < z < window[1]
                    out.append("For a large random network with Poisson degrees the source's condition "
                               f"(Eq. 18) allows system-wide contagion for a mean degree between "
                               f"{window[0]:.2f} and {window[1]:.2f}. This network's mean degree is "
                               f"{z:.2f}: {'inside' if inside else 'outside'} that window. Networks of a "
                               "thousand banks show outbreaks somewhat beyond the upper end as well.")
    if isinstance(rule, FiberBundleRule):
        dist, scale, index = str(p[rule.thresholds]), float(p[rule.scale]), float(p[rule.index])
        stress = float(p[rule.stress])
        crit = analytic.fiber_bundle_critical_stress(dist, scale, index)
        left = analytic.fiber_bundle_surviving_fraction(stress, dist, scale, index)
        if stress <= crit:
            text = (f"With equal sharing a large bundle with these thresholds holds a load of up to "
                    f"{crit:.4g} per fibre. At {stress:.4g} it is expected to keep {100 * left:.1f}% of "
                    "its fibres.")
        else:
            text = (f"With equal sharing a large bundle with these thresholds holds a load of up to "
                    f"{crit:.4g} per fibre. {stress:.4g} is above that: it is expected to fail completely.")
        out.append(text)
        if p[rule.sharing] == "local":
            out.append("With local sharing the bundle is weaker than that, because the load of broken "
                       "fibres is concentrated on their neighbours. On a ring the load a bundle can "
                       "hold per fibre shrinks as the ring grows, roughly as 1 / ln(number of fibres).")
    return out
