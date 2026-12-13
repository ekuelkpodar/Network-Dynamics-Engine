"""Explanations for three models of financial contagion: cross-holdings
(PM-091, engine E11), fire-sale clearing (PM-135, engine E11) and deleveraging
through common assets (PM-137, engine E3).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .spec import ClearingRule, LinearRule, ModelSpec


def _sym(spec: ModelSpec, name: str | None) -> str:
    return (spec.param(name).symbol or name) if name else ""


def _kind(rule: Any) -> str | None:
    if isinstance(rule, ClearingRule) and rule.process in ("cross-holdings", "fire-sale"):
        return rule.process
    if isinstance(rule, LinearRule) and rule.operator == "holdings":
        return "holdings"
    return None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences."""
    kind = _kind(rule)
    if kind == "cross-holdings":
        c, theta = _sym(spec, rule.integration), _sym(spec, rule.threshold)
        return [
            "The network records who holds whom: a link from u to v with weight w means that v holds "
            "the share w of u. What is not held by other nodes belongs to u's outside owners.",
            f"Either the link weights are these shares, or (the default) a share {c} of every "
            "organisation that has holders is split evenly among them and the weights are ignored.",
            f"Every organisation owns one asset of value {_sym(spec, rule.asset)}. The book value of an "
            "organisation is its asset plus its shares of the book values of the organisations it "
            "holds; its value is the part of that book value that belongs to its outside owners. "
            "Because holdings can run in circles, all values are found together from one set of "
            "linear equations.",
            f"The starting organisations lose the share {_sym(spec, rule.shock)} of their asset. "
            "Thresholds are set before that loss: by default each organisation's threshold is "
            f"{theta} times its value before the shock.",
            "An organisation whose value is below its threshold fails. Failing costs it a further "
            f"amount {_sym(spec, rule.failure_cost)} (by default its whole remaining asset), which is "
            "taken off its asset and so lowers the value of every organisation that holds it, "
            "directly or through others.",
            "The run starts with nobody failed. In each round, values are computed with the costs of "
            "all failures so far, and every organisation now below its threshold fails. The run ends "
            "in the first round without a new failure. This gives the outcome with the fewest "
            "failures; an organisation that fails in a later round failed only because others did.",
            "There is no randomness once the starting organisations are chosen.",
        ]
    if kind == "fire-sale":
        r, a = _sym(spec, rule.capital_ratio), _sym(spec, rule.price_impact)
        return [
            "The network records who owes what: a link from u to v with weight w means that u owes v "
            "the amount w. Deposits and other debts to outsiders are links to a node that owes "
            "nothing and holds nothing.",
            f"Every node holds cash ({_sym(spec, rule.liquid)}) and units of one illiquid asset "
            f"({_sym(spec, rule.illiquid)}), which all nodes value at its current market price. The "
            "price is 1 as long as nobody sells.",
            "At a given price, every node pays what it owes if it can, and otherwise pays out all it "
            "has, to its creditors in proportion to what it owes them. What it has is its cash, its "
            "units at the market price and what other nodes actually pay it.",
            f"A node's equity (what it has minus what it owes) must be at least {r} times its assets. "
            "Assets sold for cash no longer count, so a node below the requirement sells: first its "
            "cash holdings, then just as many units of the illiquid asset as are needed. A node that "
            "cannot meet the requirement, or cannot pay its debts, sells all its units.",
            f"Sales lower the price: price = exp(−{a} × units sold by all nodes together).",
            f"The run starts with all balance sheets valued at the price {_sym(spec, rule.initial_price)}. "
            "Each round takes the sales that follow from the current price, computes the price they "
            "lead to, and values everything again at that price. A lower price means less equity "
            "everywhere and more sales. The run ends when the price no longer changes.",
            "There is no randomness.",
        ]
    if kind == "holdings":
        b, liq = _sym(spec, rule.leverage), _sym(spec, rule.impact)
        return [
            "The network has two kinds of node: banks and assets. A link from a bank to an asset with "
            "weight h means that the bank holds h units of money of that asset. A bank's total assets "
            "are the sum of its links; cash is an asset like any other.",
            "The numbers on the nodes are returns: for an asset its price change, for a bank the "
            "change in the value of its portfolio as a share of its total assets.",
            "The start values are the shock: a price change for each asset (for example −0.5 for a "
            "write-down by half) and, if wanted, a loss on a single bank. Each bank's direct return is "
            "the average of the shocks to its assets, weighted by its holdings, plus its own.",
            f"A bank keeps its ratio of debt to equity at {b}. After a return r on total assets a it "
            f"therefore trades the amount {b} × a × r: it sells after a loss and buys after a gain.",
            "It trades all its assets in proportion to its holdings, so its portfolio keeps the same "
            "composition.",
            f"Every unit of money sold moves the price of that asset by {liq}. The price changes "
            "caused by all banks' sales are the assets' new values, and each bank's new value is the "
            "return these price changes give its portfolio.",
            "That is one round, and by default the run is one round. More rounds repeat the same "
            "step on the returns of the round before.",
            "There is no randomness.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, in words."""
    kind = _kind(rule)
    if kind == "cross-holdings":
        return [
            "How many organisations fail, and in which round: round 1 failures are caused by the "
            "shock alone, later ones by earlier failures.",
            "Whether the organisation that was hit fails at all. With high integration it depends "
            "little on its own asset and can survive.",
            "Total value: the sum of all values equals the sum of all assets minus the failure costs "
            "paid so far.",
            "Across many networks: more links per organisation first make cascades larger (the "
            "network becomes connected) and then smaller (each holding is too small to bring its "
            "holder down).",
        ]
    if kind == "fire-sale":
        return [
            "The price of the illiquid asset round by round, and how many units have been sold.",
            "How many nodes are selling and how many are in default. A node can end in default "
            "although it could pay everything at the starting price.",
            "The shortfall: what is owed minus what is paid.",
            "With price impact 0 the price stays at 1 and the result is plain payment clearing.",
            "More cash relative to the illiquid asset lets nodes adjust without moving the price.",
        ]
    if kind == "holdings":
        return [
            "The end value of each bank: the return on its assets caused by the sales of all banks "
            "(not counting the direct effect of the shock, which is its start value).",
            "The end value of each asset: the price change caused by the sales.",
            "Aggregate vulnerability: the banks' end values weighted by their total assets, added up "
            "and divided by total equity. The function fire_sale_measures of unde.analytic returns "
            "it, together with each bank's vulnerability and its contribution (systemicness).",
            "Everything is proportional to the shock, to leverage and to price impact.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule: Any = spec.rule
    kind = _kind(rule)
    out: list[str] = []
    if getattr(graph, "kind", "none") != "static":
        return out
    if kind == "cross-holdings" and p[rule.holdings] == "equal-shares":
        c = float(p[rule.integration])
        theta = p[rule.threshold]
        d = float(np.mean(graph.out_degree))
        if (np.isscalar(theta) and 0.0 < float(theta) < 1.0  # type: ignore[arg-type]
                and p[rule.threshold_rule] == "share-of-initial-value" and c > 0.0):
            limit = c * (1.0 - c) / (1.0 - float(theta))  # type: ignore[arg-type]
            out.append(
                f"On a network in which every organisation has the same number of holders, one failure "
                f"can bring down a holder only below about c(1 − c) / (1 − θ) = {limit:.3g} holders per "
                f"organisation (Elliott, Golub & Jackson, Proposition 3, for large networks, unit "
                f"assets and a failure that wipes out the asset). This network has {d:.3g} on average.")
    if kind == "fire-sale":
        held = float(np.sum(np.broadcast_to(np.asarray(p[rule.illiquid], float), (graph.n_nodes,))))
        alpha = float(p[rule.price_impact])
        out.append(f"If every unit of the illiquid asset were sold, the price would fall to "
                   f"exp(−α × {held:.4g}) = {float(np.exp(-alpha * held)):.3g}.")
    return out
