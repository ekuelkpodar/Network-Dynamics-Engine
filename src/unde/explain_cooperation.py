"""Explanations for the independent cascade with negative opinions (PM-102),
the local public goods game (PM-305) and tag-based cooperation (PM-273).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_cooperation as closed
from .spec import BestResponseRule, ModelSpec, SignedCascadeRule, TagDonationRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, SignedCascadeRule):
        q = _sym(spec, rule.quality)
        return [
            "Every node is neutral, positive or negative. Positive means it took up the product "
            "and likes it; negative means it holds a bad opinion of it. Once positive or "
            "negative, a node never changes again.",
            f"The run starts from the starting nodes. Each of them is positive with probability "
            f"{q} (the quality of the product) and negative otherwise.",
            "Each round, every node that was activated in the round before tries once to activate "
            "each neutral node it points to. An attempt succeeds with the probability of that "
            "link: 1 / (number of links into the target), one fixed probability, or the link's "
            "weight, as chosen.",
            "If several nodes try to activate the same target in a round, they try in a random "
            "order and the first success counts.",
            f"A node activated by a negative node becomes negative. A node activated by a "
            f"positive node becomes positive with probability {q} and negative otherwise. So a "
            "bad opinion is passed on unchanged, while a good one can turn bad at every step.",
            "The run ends when a round activates nobody. On a directed network the cascade "
            "follows the direction of the links.",
        ]
    if isinstance(rule, BestResponseRule):
        target, delta = _sym(spec, rule.target), _sym(spec, rule.substitutability)
        eps = _sym(spec, rule.perturbation)
        return [
            "Every node chooses how much to contribute to a good that it and its neighbours can "
            f"all use. A node wants the amount {target} to be available to it: its own "
            f"contribution plus {delta} times the total of its neighbours'.",
            f"One step: every node sets its contribution to what its neighbours' contributions of "
            f"the step before leave short of {target}, or to nothing if they already supply "
            "enough. All nodes do this at the same moment.",
            f"The run starts with the starting nodes contributing {target} and the others "
            f"nothing. With {eps} above 0 every starting contribution is then shifted by a "
            f"random amount of at most {eps}, to test whether the profile comes back.",
            "A profile that a step leaves unchanged is an equilibrium: nobody wants to change "
            "given what the others do. The run ends there.",
            "The steps need not settle. Because everybody reacts at once, the network can end "
            "up alternating between two profiles for ever (if nobody contributes, everybody "
            "starts to; then everybody stops). The run also ends when it detects this, and "
            "reports it as period 2.",
            "Nothing is random apart from the choice of starting nodes and the disturbance. If "
            "a run neither settles nor alternates it stops at the step limit (100,000 steps if "
            "none is set).",
        ]
    if isinstance(rule, TagDonationRule):
        n, pairings = _sym(spec, rule.agents), _sym(spec, rule.pairings)
        cost, benefit = _sym(spec, rule.cost), _sym(spec, rule.benefit)
        return [
            f"There is no network to supply: {n} agents meet at random. Every agent has a tag, a "
            "number between 0 and 1 with no meaning of its own, and a tolerance. At the start "
            "both are drawn at random between 0 and 1.",
            f"One step is one generation. Every agent meets {pairings} other agents picked at "
            "random. At each meeting it donates if the other's tag differs from its own by no "
            f"more than its own tolerance. A donation costs the donor {cost} and gives the other "
            f"{benefit}. The other does not give anything back at that meeting.",
            "Then every agent is compared with one other agent picked at random. Its place in "
            "the next generation is taken by a copy of whichever of the two scored higher (its "
            "own copy if they scored the same).",
            "Each copy can mutate: with a small probability it gets a completely new tag, and "
            "with a small probability its tolerance is shifted by a small random amount (never "
            "below 0).",
            "No agent remembers whom it met or what anyone did: donating depends on the two tags "
            "only. Agents with exactly the same tag always donate to each other, even at "
            "tolerance 0.",
            "The process has no end of its own: the run lasts for the number of generations set "
            "as the step limit (30,000 if none is set, the length of a run in the source).",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, SignedCascadeRule):
        return [
            "The numbers of positive, negative and neutral nodes round by round.",
            "n_positive: how many nodes end positive. Its average over an ensemble is the "
            "positive influence spread, the quantity the source sets out to maximise.",
            "positive_share_of_active: the share of the activated nodes that are positive. It is "
            "below the quality factor, and the further the cascade travels the lower it gets, "
            "because every step from the starting nodes is another chance to turn negative.",
            "cascade_size and duration: how many nodes were activated in all, and in how many "
            "rounds. The size does not depend on the quality factor.",
            "Per node, a single run stores the final state and the round of activation.",
        ]
    if isinstance(rule, BestResponseRule):
        return [
            "The total contribution and the numbers of full and partial contributors, step by "
            "step, and the largest change of any node in the last step.",
            "equilibrium: 1 if the final profile is one that a step leaves unchanged. period: 1 "
            "for an equilibrium, 2 if the run ended alternating between two profiles, 0 if it "
            "stopped at the step limit without either.",
            "specialised: 1 if every node contributes either the full target or nothing. In an "
            "equilibrium of this kind the full contributors are never neighbours and every "
            "other node has at least one of them as a neighbour.",
            "stable: 1 if the final profile is a specialised equilibrium in which every "
            "non-contributor has at least two full contributors as neighbours. The source "
            "proves that these, and only these, come back after a small disturbance (for "
            "perfect substitutes).",
            "neighbour_weighted_contribution: the sum over nodes of contribution times number "
            "of neighbours. Among equilibria, the source shows that a higher value means higher "
            "total welfare when extra supply beyond the target is still worth almost its cost.",
            "Per node, a single run stores the contribution and the amount available to the "
            "node (its own plus its neighbours').",
        ]
    if isinstance(rule, TagDonationRule):
        return [
            "The donation rate against generations: the share of pairs of different agents in "
            "which the first would donate to the second. It starts near 2/3, falls as "
            "intolerant agents take over, and rises again once most agents share one tag.",
            "The average tolerance. It stays small, and drifts up while one tag dominates.",
            "The share of the most common tag. A high share is a dominant cluster. A sudden "
            "drop of the donation rate marks the invasion by a less tolerant mutant whose tag "
            "is close to the cluster's; its descendants become the next dominant cluster.",
            "donation_rate (in the summary): donations made divided by meetings, over the whole "
            "run. mean_tolerance: the average tolerance over all generations. These are the two "
            "numbers of the source's tables.",
            "In the results of a single run: the tag and tolerance of every agent at the end.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to results of the sources."""
    rule: Any = spec.rule
    out: list[str] = []
    if isinstance(rule, SignedCascadeRule):
        q = float(p[rule.quality])
        if not 0.0 <= q <= 1.0:
            return out
        if q == 1.0:
            out.append("With a quality factor of 1 nobody turns negative: this is the ordinary "
                       "independent cascade.")
        else:
            near, far = (closed.signed_cascade_positive_probability(d, q) for d in (1, 3))
            out.append(f"A starting node is positive with probability {q:.3g}. A node reached in "
                       f"one step along a single path is positive with probability {near:.3g}, one "
                       f"reached in three steps with {far:.3g}: q to the power (steps + 1). These "
                       "are exact when every attempt succeeds, whatever the number of paths.")
        if p[rule.probability_source] == "inverse-in-degree":
            out.append("With probabilities of 1 / in-degree every node receives one successful "
                       "attempt on average if all the nodes pointing to it are activated.")
        elif p[rule.probability_source] == "edge-weights" and getattr(graph, "weights", 1) is None:
            out.append("Edge weights are asked for as probabilities, but this network has no weights.")
    if isinstance(rule, BestResponseRule):
        delta = float(p[rule.substitutability])
        if not 0.0 < delta <= 1.0:
            return out
        order = closed.public_good_specialist_order(delta)
        text = ("A profile in which some nodes contribute the full target and the others nothing "
                "is an equilibrium exactly when no two contributors are neighbours and every "
                f"other node has at least {order} contributor{'s' if order > 1 else ''} among "
                "its neighbours.")
        if delta == 1.0:
            text += (" It survives small disturbances exactly when every other node has at "
                     "least two.")
        out.append(text)
        out.append("All nodes react at once, so a run can end alternating between two profiles "
                   "instead of settling; the summary says which happened.")
    if isinstance(rule, TagDonationRule):
        cost, benefit, pairings = float(p[rule.cost]), float(p[rule.benefit]), float(p[rule.pairings])
        out.append(f"At the start, with random tags and tolerances, an agent donates in "
                   f"{100 * closed.tag_uniform_donation_rate():.0f}% of its meetings.")
        if benefit > 0.0 and pairings >= 1.0:
            ratio = cost / benefit
            if pairings < 3.0:
                where = ("With fewer than three pairings per generation the source finds donation "
                         "rates below 5%: clusters of similar agents do not find each other often "
                         "enough.")
            elif ratio <= 0.3:
                where = (f"With a cost of {ratio:.3g} of the benefit and three pairings or more, "
                         "the source finds donation rates of about 74% to 79%.")
            elif ratio <= 0.5:
                where = (f"A cost of {ratio:.3g} of the benefit is where donation breaks down in "
                         "the source: 60% at 0.4, 25% at 0.5 (three pairings).")
            else:
                where = (f"With a cost of {ratio:.3g} of the benefit the source finds almost no "
                         "donation (2% at 0.6, three pairings).")
            out.append(where)
        out.append("A run lasts for the step limit: 30,000 generations if none is set.")
    return out
