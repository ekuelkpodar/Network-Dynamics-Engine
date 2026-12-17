"""Explanations for the banking package: Allen-Gale interbank contagion
(PM-254, engine E11) and the leverage cycle (PM-252, engine E4).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_banking as closed
from .spec import DepositRunRule, LeverageCycleRule, ModelSpec


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, DepositRunRule):
        big_r, r, gamma, y, eps, z = (_sym(spec, n) for n in (
            rule.long_return, rule.scrap_value, rule.early_fraction, rule.short_asset, rule.shock,
            rule.deposit))
        return [
            "Every node is a bank (in the source: the banks of one region). It has taken one unit "
            f"of deposits from its own consumers. It keeps {y} in a short asset that is as good as "
            f"cash and puts the rest in a long asset that returns {big_r} per unit at the last "
            f"date, but only {r} per unit if it is sold early.",
            f"A consumer may withdraw early or late. The bank has promised {y} / {gamma} to each "
            f"early consumer and more to each late one, which it can just pay if the share "
            f"{gamma} of its consumers withdraws early.",
            "A link is a deposit that one bank holds in another: an arrow from u to v means that "
            f"v holds a deposit in u. Without link weights every deposit has the size {z}; with "
            "weights, the weight is the size. An undirected link is a deposit in each direction. "
            "Every bank must hold as much in others as others hold in it.",
            f"The run looks at one bad day: in the banks where it starts, the share {gamma} + "
            f"{eps} of consumers withdraws early, in all others the share {gamma}. There is then "
            "too little cash in the system as a whole, so every bank calls in all the deposits it "
            "holds in other banks.",
            "A bank pays out of its cash first, then out of the deposits it called in, and sells "
            "the long asset only as a last resort. It is solvent if it needs to sell nothing, and "
            "insolvent if it must sell some but can still leave its late consumers as much as "
            "the early ones get; the most it can raise that way is its buffer. If it needs more "
            "than its buffer, its late consumers run too and the bank is bankrupt.",
            "A bankrupt bank sells everything and pays every depositor, consumer or bank, the "
            "same reduced amount per unit. The banks that hold deposits in it lose the "
            "difference, which they must cover from their own buffers.",
            "One round: all banks that the present losses bankrupt are marked, and the value of "
            "a deposit in each bankrupt bank is worked out again, all at once, because bankrupt "
            "banks may hold deposits in each other. The run ends when a round bankrupts nobody. "
            "Apart from the choice of the starting banks there is no randomness.",
        ]
    if isinstance(rule, LeverageCycleRule):
        s = {f: _sym(spec, getattr(rule, f)) for f in (
            "riskiness", "memory", "cyclicality", "risk_offset", "equity_target", "bank_weight",
            "equity_adjustment", "reversion", "noise", "policy_strength", "policy_relaxation",
            "policy_memory")}
        return [
            "There is no network to supply: the model has one bank, one other investor (the "
            "noise trader) and one asset, of which the two together own everything.",
            f"The bank keeps the share {s['bank_weight']} of its assets in the asset and the rest "
            "in cash, and it borrows. Each step it estimates how risky the asset is: its "
            "estimate of the variance is a running average of squared price changes, in which "
            f"the latest change has the weight {s['memory']}.",
            f"From that estimate it sets a target for its leverage (assets divided by equity): "
            f"{s['riskiness']} times (variance + {s['risk_offset']}) to the power "
            f"{s['cyclicality']}. With a negative power, low perceived risk means a high target. "
            "The bank then borrows and buys, or sells and repays, by the amount that brings its "
            "assets to the target.",
            "The noise trader does not borrow. It keeps a share of its wealth in the asset that "
            f"is pulled towards one half at the rate {s['reversion']} and jolted at random each "
            f"step, by {s['noise']} times a standard normal number in relative terms.",
            "The price each step is the one at which what the two want to hold in the asset "
            "adds up to the whole asset. Both decide before they know that price.",
            f"So that neither investor takes over in a long run, each step the bank receives from "
            f"the noise trader {s['equity_adjustment']} times the gap between {s['equity_target']} "
            "and its equity (or pays, if its equity is above).",
            f"If {s['policy_strength']} is above 0 a regulator moves the bank's riskiness against "
            f"the recent price trend (a running average of price changes with weight "
            f"{s['policy_memory']}): down while prices have been rising, up while they have been "
            f"falling, and back towards {s['riskiness']} at the rate {s['policy_relaxation']}.",
            "The model has no end of its own. A run stops at the step limit (5000 steps unless "
            "you set another; no time limit is needed), or earlier if the bank's equity is used "
            "up or the price explodes.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, DepositRunRule):
        return [
            "The number of solvent, insolvent and bankrupt banks after each round. Bankruptcy "
            "moves one step along the deposits per round, so on a ring it travels around; where "
            "every bank holds small deposits in many others the loss is spread thin and may "
            "stop at the first bank.",
            "The lowest value of a deposit. A deposit in a bankrupt bank is worth less than was "
            "promised; when all banks are bankrupt every deposit is worth what the bank's own "
            "assets fetch.",
            "The amount of the long asset sold early, the real cost of the run: each unit sold "
            "returns the scrap value instead of the long return.",
            "Whether any bank other than the starting ones went bankrupt (contagion), and how "
            "many.",
            "Per bank: its final state, the value of a deposit in it, how much it needed against "
            "its buffer, how much of the long asset it sold, what its late consumers get, and the "
            "round in which it went bankrupt.",
        ]
    if isinstance(rule, LeverageCycleRule):
        return [
            "The price and the bank's target leverage against time. With the default values they "
            "rise together slowly and then fall within a few steps, again and again: the leverage "
            "cycle. The fall comes when the perceived risk is at its lowest.",
            "The perceived variance: it decays while the price moves smoothly and jumps at a "
            "crash.",
            "The bank's equity, the share of the asset it owns, the noise trader's weight in the "
            "asset and the bank's riskiness (constant unless the policy rule is on).",
            "price_variation: the standard deviation of the price divided by its mean, leaving "
            "out the first fifth of the run. Near 0 the price has settled; with noise, a value "
            "that does not grow with the riskiness means the noise trader dominates.",
            "Whether the run ended because the bank's equity was used up (bankrupt) or because "
            "the price exploded (unstable), and the highest leverage reached.",
        ]
    return None


def _deposit_hints(graph: Any, p: dict[str, Any]) -> list[str]:
    try:
        big_r, r = float(p["long_return"]), float(p["scrap_value"])
        gamma, y = float(p["early_fraction"]), float(p["short_asset"])
        eps, z = float(p["shock"]), float(p["deposit"])
    except (ValueError, TypeError, KeyError):
        return []
    if not (0.0 < gamma < 1.0 and 0.0 < y < 1.0 and big_r > 1.0 and 0.0 <= r <= 1.0):
        return []
    c1, c2 = closed.deposit_run_contract(gamma, y, big_r)
    if c1 > c2 or big_r * c1 <= r * c2:
        return []
    limit = closed.deposit_run_shock_threshold(gamma, y, big_r, r)
    buffer = closed.deposit_run_buffer(gamma, gamma, y, big_r, r)
    out = [f"The contract pays {c1:.3g} early and {c2:.3g} late. A bank on its own survives a "
           f"shock of up to {limit:.3g}; the shock of {eps:.3g} "
           f"{'bankrupts' if eps > limit else 'does not bankrupt'} the bank it hits (the source's "
           "conditions 8 and 9)."]
    if getattr(graph, "kind", "none") != "static" or not graph.n_nodes:
        return out
    if not _balanced(graph):
        return out
    a = graph.to_scipy()
    if graph.weights is None:
        a = a * z
    if a.nnz and eps > limit:
        largest = float(a.data.max())
        # the loss a holder of the largest single deposit takes when the bank it is held in
        # fails alone and has that deposit as its only claim (the source's Eqs. 10 and 11)
        q = closed.deposit_run_liquidation_value(largest, gamma, y, r, big_r)
        loss = largest * (c1 - q)
        out.append(
            f"A bank that is not hit can lose up to {buffer:.3g} (its buffer) before it goes "
            f"bankrupt too. If a failed bank's only link is a deposit of {largest:.3g}, the "
            f"holder of that deposit loses {loss:.3g}: "
            f"{'more' if loss > buffer else 'not more'} than the buffer (the source's condition "
            "11). Banks with deposits in several others lose less on each and spread the loss.")
    return out


def _leverage_hints(p: dict[str, Any]) -> list[str]:
    try:
        alpha, b, sigma0 = float(p["alpha"]), float(p["b"]), float(p["sigma0"])
        start = closed.leverage_cycle_initial_price(float(p["lambda0"]), float(p["E0"]),
                                                    float(p["w_B"]), float(p["n0"]))
        variance = float(p["variance0"])
        eta, theta = float(p["eta"]), float(p["theta"])
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return []
    out = [f"The run starts at a price of {start:.4g}."]
    if variance + sigma0 > 0.0 and alpha > 0.0:
        first = closed.leverage_cycle_target(alpha, variance, b, sigma0)
        out[0] += (f" The first leverage target is {first:.3g}, against a starting leverage of "
                   f"{float(p['lambda0']):g}; a target several times the starting leverage makes "
                   "the bank buy so much at once that the run can end in bankruptcy after a few "
                   "steps.")
    if b < 0.0:
        out.append("The power is negative: leverage rises when perceived risk falls "
                   "(pro-cyclical), the case in which the source finds leverage cycles."
                   + (f" Leverage is capped at {alpha * sigma0 ** b:.3g}." if sigma0 > 0.0 else ""))
    elif b > 0.0:
        out.append("The power is positive: leverage rises with perceived risk (counter-cyclical). "
                   "In the source this widens the range of riskiness without crashes but does not "
                   "remove instability.")
    else:
        out.append("With a power of 0 the leverage target is constant.")
    out.append("Without randomness (noise 0) every run with the same settings is the same."
               if eta == 0.0 else
               "With noise the cycles are less regular and, for the default values, smaller than "
               "without.")
    if theta > 0.0:
        out.append("The policy rule is on. In the source a moderate strength lowers the "
                   "variation of the price, and a strong and fast rule raises it again.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to results of the sources."""
    rule: Any = spec.rule
    if isinstance(rule, DepositRunRule):
        return _deposit_hints(graph, p)
    if isinstance(rule, LeverageCycleRule):
        return _leverage_hints(p)
    return []


_UNBALANCED = ("This network cannot be used: some bank holds more or less in other banks than they "
               "hold in it. Use an undirected network, or a directed one with equal weight in and "
               "out at every node.")


def _balanced(graph: Any) -> bool:
    """Whether every node has as much weight coming in as going out."""
    a = graph.to_scipy()
    issued = np.asarray(a.sum(axis=1), np.float64).ravel()
    holds = np.asarray(a.sum(axis=0), np.float64).ravel()
    return bool(np.allclose(issued, holds, rtol=1e-9, atol=1e-12))


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of one of these models before it starts, as sentences
    for the check an interface makes.  Empty for every other model."""
    if (isinstance(rule, DepositRunRule) and getattr(graph, "kind", "none") == "static"
            and graph.n_nodes and not _balanced(graph)):
        return [_UNBALANCED]
    return []
