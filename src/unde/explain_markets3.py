"""Explanations for the network coordination game (PM-056) and liquidity
hoarding (PM-138).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import analytic_markets3 as closed
from .spec import FundingWithdrawalRule, ModelSpec, ThresholdPlayRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, ThresholdPlayRule):
        q = _sym(spec, rule.threshold)
        zero, one = rule.states
        return [
            f"Every node plays one of two actions, {zero} or {one}, and plays the same action "
            "with all its neighbours. Matching a neighbour pays; the two actions pay differently.",
            f"{one.capitalize()} is the better choice for a node when at least a share {q} of its "
            f"neighbours play it. A node for which the two are exactly equally good takes {one}.",
            "One period: every node looks at what its neighbours did in the period before and "
            "takes the better choice. All nodes do this at the same moment. A node can therefore "
            f"go back to {zero} if too few of its neighbours play {one}.",
            f"The run starts with the starting nodes on {one} and everybody else on {zero}. "
            "Nothing is random apart from the choice of starting nodes.",
            f"With the setting 'keep-action-1' a node that has taken {one} stays with it. This "
            "is the monotone version of the same rule; the source shows that it allows spreading "
            f"to everybody from a small group for exactly the same values of {q}.",
            "The run ends when a period changes nothing: then nobody wants to change given what "
            "the neighbours do. It also ends when it comes back to the configuration of two "
            "periods before, because the two configurations would then alternate for ever; this "
            "is reported as period 2. Otherwise it stops at the step limit (100,000 periods if "
            "none is set).",
            "A node without neighbours keeps its action. The network must be undirected and "
            "without link weights.",
        ]
    if isinstance(rule, FundingWithdrawalRule):
        liquid, hoarding = rule.states
        lam, h = _sym(spec, rule.withdrawn), _sym(spec, rule.haircut)
        return [
            "Every node is a bank. A link from one bank to another means that the first lends to "
            "the second without security (on an undirected network every link is a loan in both "
            "directions). What a bank has borrowed from other banks is spread evenly over its "
            "lenders.",
            "A bank can raise cash from its liquid assets in full and from its collateral less "
            f"the haircut {h}. Before the run it has already borrowed against all its collateral "
            "at the initial haircut. What is left after that is its buffer; with the default "
            "values it is the liquid assets, 2% of the balance sheet.",
            "A higher haircut during the run than before it is a shock to all banks at once: each "
            "must post more collateral for the same borrowing, which uses up part of the buffer.",
            f"A bank that hoards withdraws the fraction {lam} of what it has lent to each of its "
            "borrowers. A bank stays liquid while its buffer is larger than what its hoarding "
            "lenders have withdrawn from it. Once it is not, it hoards too, for the rest of the "
            "run.",
            f"The run starts with the starting banks {hoarding} (they stand for banks hit by a "
            "shock of their own large enough to make them hoard), together with any bank whose "
            "buffer is used up before anybody has withdrawn anything.",
            "One round: the banks that began to hoard in the round before withdraw, and every "
            f"{liquid} bank that this leaves short begins to hoard. The run ends when a round "
            "adds nobody. Nothing is random apart from the choice of starting banks.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, ThresholdPlayRule):
        one = rule.states[1]
        return [
            f"The number of nodes on {one} period by period, and how many nodes changed in the "
            "last period.",
            f"contagion: 1 if every node ends on {one}. share_action_1 and n_action_1 give the "
            "final share and number; ever_action_1 counts the nodes that played it at any time.",
            "equilibrium and period: 1 and 1 if the run ended where nobody wants to change; "
            "period 2 if it ended alternating between two configurations (the final numbers then "
            "describe one of the two); period 0 if it stopped at the step limit.",
            "cohesion_action_1 and cohesion_action_0: for each group, the smallest share of a "
            "member's neighbours that belong to the same group. The final configuration is an "
            "equilibrium exactly when the first is at least q and the second at least 1 - q. A "
            "group on action 0 with cohesion above 1 - q can never be converted.",
            "Per node, a single run stores the first and last action and whether the node ever "
            f"played {one}.",
        ]
    if isinstance(rule, FundingWithdrawalRule):
        return [
            "The number of hoarding banks round by round, and how many began in each round.",
            "share_hoarding and n_hoarding: how much of the system ends up hoarding. systemic: "
            "1 if it is at least 10% of the banks, the source's definition of a systemic "
            "liquidity crisis. Over an ensemble, the mean of 'systemic' is the frequency of such "
            "crises for starting banks picked at random on this one network; the source's "
            "frequencies also draw a new network each time.",
            "duration: the number of rounds until hoarding stopped spreading.",
            "n_short_at_start: banks that were short of liquidity before anybody withdrew "
            "(above 0 only after a haircut shock or with shocks of their own).",
            "Per bank, a single run stores the round in which it began to hoard and its buffer.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to results of the sources."""
    rule: Any = spec.rule
    out: list[str] = []
    if isinstance(rule, ThresholdPlayRule):
        try:
            q = float(p[rule.threshold])
        except (KeyError, TypeError, ValueError):
            return out
        if not 0.0 < q < 1.0:
            return out
        if q > 0.5:
            out.append("With q above 1/2 action 1 cannot spread from a small group to everybody "
                       "on any network: the source proves that the largest q that allows it is "
                       "never above 1/2 (for infinite networks).")
        else:
            most = int(np.diff(graph.indptr).max()) if getattr(graph, "n_nodes", 0) else 0
            text = ("The source gives, for infinite networks, the largest q at which action 1 can "
                    "spread from a small group to everybody: 1/2 on a line, 1/4 on a square "
                    "lattice with 4 neighbours, 3/8 with 8 neighbours, and never above 1/2.")
            if most >= 1:
                low = closed.coordination_threshold_bounds(most)[0]
                text += (f" It is at least 1 divided by the largest number of neighbours, here "
                         f"{float(low):.3g}: at or below that, one neighbour on action 1 is enough for "
                         "every node.")
            out.append(text)
        if p[rule.revision] == "best-reply":
            out.append("All nodes react at once and a node can go back to action 0, so a group "
                       "that is too small or too thin can die out or blink instead of spreading; "
                       "on a line a single starting node only blinks, two neighbouring ones spread.")
    if isinstance(rule, FundingWithdrawalRule):
        try:
            v = {k: p[getattr(rule, k)] for k in ("liquid", "collateral", "reverse_repo", "interbank",
                                                  "own_haircut", "shock")}
            h0, h, lam = (float(p[x]) for x in (rule.initial_haircut, rule.haircut, rule.withdrawn))
        except (KeyError, TypeError, ValueError):
            return out
        if any(np.asarray(x).ndim for x in v.values()) or not (0.0 <= h0 < 1.0 and 0.0 <= h < 1.0):
            out.append("With values given per bank there is no single tipping point; the run "
                       "applies each bank's own liquidity condition.")
            return out
        buffer = closed.hoarding_liquidity_buffer(float(v["liquid"]), float(v["collateral"]),
                                                  float(v["reverse_repo"]), h0, h,
                                                  float(v["own_haircut"]), float(v["shock"]))
        tip = (lam * float(v["interbank"]) / buffer) if buffer > 1e-12 else math.inf
        if math.isinf(tip):
            out.append("With these values every bank is short of liquidity before anybody "
                       "withdraws: all banks hoard from the start.")
            return out
        out.append(f"Each bank can lose {100 * buffer:.3g}% of its balance sheet in funding before "
                   f"it hoards. If every bank had the same number of lenders, one hoarding lender "
                   f"would be enough up to {tip:.3g} lenders per bank and not above (the source's "
                   "tipping point, Eq. 3; 7.5 for its baseline, 15 after its haircut shock).")
        n = getattr(graph, "n_nodes", 0)
        if n:
            mean = float(np.mean(graph.in_degree))
            side = "below" if mean < tip else "above"
            out.append(f"On this network a bank has {mean:.3g} lenders on average, {side} that "
                       "point. Networks are not regular, so hoarding can still spread above it "
                       "and die out below it; the bank with the most borrowers is node "
                       f"{int(np.argmax(graph.out_degree))}.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """Reasons a run on this network would be refused before it starts."""
    if getattr(graph, "kind", "") != "static":
        return []
    if isinstance(rule, ThresholdPlayRule) and graph.weights is not None:
        return [f"{spec.name} is defined for networks without link weights: every neighbour "
                "counts the same."]
    if isinstance(rule, FundingWithdrawalRule):
        for name in ("liquid", "collateral", "reverse_repo", "interbank", "own_haircut", "shock"):
            value = np.asarray(p.get(getattr(rule, name), 0.0))
            if value.ndim and value.size != graph.n_nodes:
                return [f"{getattr(rule, name)} must be one number or one per bank "
                        f"({graph.n_nodes} on this network)."]
    return []
