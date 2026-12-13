"""Explanations for the second markets package: the connections model of
network formation (PM-271), the job-contact network (PM-317) and the
rate-control fluid model (PM-200).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_markets2 as am
from .spec import AgentRule, JobContactRule, ModelSpec, OdeRule


def _kind(rule: Any) -> str | None:
    if isinstance(rule, AgentRule) and rule.model == "pairwise-link-formation":
        return "connections"
    if isinstance(rule, JobContactRule):
        return "jobs"
    if isinstance(rule, OdeRule) and rule.system in ("rate-control-primal", "rate-control-dual"):
        return "primal" if rule.system == "rate-control-primal" else "dual"
    return None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    kind = _kind(rule)
    if kind == "connections":
        return [
            "Nodes are players; the network you choose is the starting set of links. A link "
            "stands for a relationship both players keep up.",
            "Each player gets δ from every player it is linked to, δ² from every player two "
            "links away, δ³ from three links away and so on along the shortest path, and nothing "
            "from players it cannot reach. It pays the cost c for each of its own links. With a "
            "reach D above 0, players more than D links away are worth nothing (the source's "
            "truncated model).",
            "A link can be cut by either of its two players alone. A new link needs both: it is "
            "added when one of the two gains and the other does not lose.",
            "Each step looks at one pair of players. If they are linked and at least one of them "
            "would be strictly better off without the link, it is cut. If they are not linked "
            "and the link would make one strictly better off and the other no worse off, it is "
            "added. Otherwise nothing happens.",
            "The run ends by itself when every pair has been looked at since the last change: "
            "no single link can then be added or cut by the players concerned, which is what the "
            "source calls a pairwise stable network.",
            "The source defines the payoffs and this test of stability, but no process: it says "
            "that it has not modelled how a network forms. Looking at one pair per step, and the "
            "order of the pairs (in turn, or at random), are choices made here. Which stable "
            "network a run ends in can depend on the order and on the starting network.",
            "Nothing is random with the order 'sweep'. A run that keeps changing stops at the "
            "step limit and says so.",
        ]
    if kind == "jobs":
        return [
            "Nodes are agents; a link joins two agents who pass each other news of jobs. Every "
            "agent is either employed or unemployed. Time runs in periods.",
            f"At the start of a period each agent hears of a job opening with probability "
            f"{_sym(spec, 'arrival')}, independently of the others.",
            "An unemployed agent who hears of a job takes it. An employed agent who hears of one "
            "passes it to one of its unemployed acquaintances, chosen at random with equal "
            "chances; if all its acquaintances are employed the news is lost. Who counts as "
            "unemployed is decided from the state at the start of the period, so news is passed "
            "on once and not further.",
            "An agent who receives several offers in a period takes one job.",
            f"At the end of the period every employed agent, those just hired included, loses "
            f"the job with probability {_sym(spec, 'breakup')}.",
            "All jobs are the same; wages and the decision to leave the labour market, which the "
            "source adds in a later section, are not part of this model.",
            "A run has no end of its own. Without a limit it stops after 100 periods, the length "
            "of the source's figures on spells of unemployment; long-run averages need many more "
            "periods.",
        ]
    if kind in ("primal", "dual"):
        out = [
            "The network has two kinds of node: resources (links or switches of a communication "
            "network) and routes (users). A link between a route and a resource means the route "
            "passes through that resource. Every link must join a route to a resource.",
            "Which nodes are resources: the first |J| nodes if resources is set; with 0 the two "
            "sides are found from the links, the side of the lowest-numbered node being the "
            "resources. A ring of 8 nodes is then the source's example of four resources and "
            "four routes, each route through two neighbouring resources.",
            "Every route r has a rate x_r and a willingness to pay w_r per unit of time. The "
            "load of a resource is the sum of the rates of the routes through it.",
        ]
        if kind == "primal":
            out += [
                "Each resource charges a price per unit of flow that grows with its load: the "
                "probability that it marks a packet as congested. 'threshold' is the source's "
                "example, the chance that more than N packets arrive in a slot of length τ; "
                "'capacity' is a price that is zero up to the capacity C and then rises with "
                "the slope 1/ε².",
                f"The rate of a route changes at the speed {_sym(spec, 'gain')} × (w_r − x_r × "
                "the sum of the prices of the resources it passes): a steady increase in "
                "proportion to what the user pays, and a decrease in proportion to the stream "
                "of congestion signals it receives.",
                "The rates settle where every user is charged exactly what it is willing to pay. "
                "The quantity called objective, Σ w_r log x_r minus the accumulated price of "
                "every resource, never falls during a run and is largest there.",
            ]
        else:
            out += [
                "This is the source's second algorithm. Here the resources adjust and the rates "
                "follow at once: each resource has a shadow price μ_j, and the rate of a route "
                "is its willingness to pay divided by the sum of the prices along it.",
                f"The price of a resource changes at the speed {_sym(spec, 'gain')} × (its load "
                "− the flow q_j(μ_j) it is prepared to carry at its price): it rises while the "
                "load is above that flow and falls while it is below. 'per-route' is the "
                "source's simple example, q_j = μ_j × the number of routes through the resource "
                "/ a; 'capacity' is a flow that reaches the capacity C as the price grows.",
                "The prices settle where every load equals what the resource is prepared to "
                "carry. The quantity called objective never falls during a run.",
            ]
        out += [
            "Nothing is random: these are the source's differential equations for the average "
            "behaviour, without delays and without random signals. The rest point does not "
            "depend on where a run starts.",
            "A run needs a time limit: the equations have no end, they only come to rest. With "
            "the default values on a ring of 8 nodes the rates are at rest by about time "
            "500,000; the approach is slow because the gain κ is small.",
        ]
        return out
    return None


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    kind = _kind(rule)
    if kind == "connections":
        return [
            "links: the number of links after each step.",
            "total value: the sum of all players' payoffs. Changes made by the players can "
            "lower it: a player who cuts a link does not count what the others lose.",
            "share of pairs looked at since the last change: reaches 1 when the network is "
            "stable, and falls back to 0 at every change.",
            "In the summary: whether the run ended in a pairwise stable network, how many links "
            "were added and cut, whether the final network is empty, complete or a star, and "
            "share_of_efficient_value, the total value as a share of the largest total any "
            "network of that many players can give (the source's Proposition 1: the complete "
            "network for c < δ − δ², a star up to c = δ + (N − 2) δ² / 2, no links above). The "
            "share is not given with reach D = 1 and has no value when the best network has "
            "no links.",
            "Per node: the number of links and the payoff at the end. The links at the end are "
            "returned as two lists, link_from and link_to.",
        ]
    if kind == "jobs":
        return [
            "unemployed and employed: how many agents are in each state after each period.",
            "mean_unemployment_rate (in the summary): the average share unemployed over all "
            "periods of the run; late_mean_unemployment_rate is the same over the second half, "
            "which leaves out the approach from the starting state.",
            "Per node, share_of_periods_unemployed: how much of the run each agent spent without "
            "a job. Agents with more acquaintances, and with acquaintances who are themselves "
            "well connected, spend less.",
            "share_of_periods_with_full_employment and highest_unemployment_rate: unemployment "
            "comes in bursts, because agents whose acquaintances are out of work lose their "
            "source of news.",
            "A single run is one random history. Compare several runs, or one long run, before "
            "reading anything into a difference of half a percentage point.",
        ]
    if kind in ("primal", "dual"):
        gap = ("charge_gap: the largest relative difference between what a user is charged and "
               "what it is willing to pay; 0 at rest." if kind == "primal" else
               "supply_gap: the largest relative difference between the load of a resource and "
               "the flow it is prepared to carry at its price; 0 at rest.")
        return [
            "total_rate, lowest_rate and highest_rate: the rates of the routes.",
            "highest_price: the largest price (or shadow price) of a resource.",
            "objective: the quantity the algorithm increases; it never falls "
            "(objective_never_fell in the summary is 1 when the recorded values confirm that).",
            gap,
            "Per node, at the end: for a route its rate and what it is charged per unit of "
            "time; for a resource its load and price.",
            "Every run with the same values is the same; an ensemble adds nothing.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' analyses say about the chosen parameters and network."""
    kind = _kind(spec.rule)
    if kind is None or getattr(graph, "kind", "none") != "static":
        return []
    n = int(graph.n_nodes)
    if kind == "connections":
        delta, cost = float(p["delta"]), float(p["cost"])
        if not 0.0 < delta < 1.0 or n < 2:
            return []
        low, top = delta - delta * delta, delta + (n - 2) * delta * delta / 2
        if cost < low:
            out = [f"c is below δ − δ² = {low:.4g}: the complete network is the only stable one and "
                   "also the one with the largest total value. Every run ends there."]
        elif cost < delta:
            out = [f"c lies between δ − δ² = {low:.4g} and δ = {delta:g}: a star around one player has "
                   "the largest total value and is stable, but other networks are stable too, so "
                   "a run need not end in a star."]
        else:
            best = "a star still has the largest total value" if cost < top else "no links at all is best"
            out = [f"c is above δ = {delta:g}: no player keeps a link to someone who brings no one "
                   f"else, so in any stable network every player has at least two links or none; "
                   f"{best} (the star is best up to c = δ + (N − 2) δ² / 2 = {top:.4g})."]
        if int(float(p["reach"])) > 0:
            out.append(f"With reach D = {int(float(p['reach']))}, players in a stable network are at "
                       f"most 2 D − 1 = {2 * int(float(p['reach'])) - 1} links apart (the source's "
                       "Proposition 3).")
        return out
    if kind == "jobs":
        a, b = float(p["arrival"]), float(p["breakup"])
        if not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0) or a + b == 0.0:
            return []
        alone = am.job_contact_isolated_unemployment(a, b)
        out = [f"An agent without acquaintances is unemployed {100 * alone:.1f}% of the time in the "
               f"long run, b / (b + a (1 − b)). Every link lowers that, with a shrinking effect."]
        isolated = int(np.sum(np.asarray(graph.out_degree) == 0))
        if isolated:
            out.append(f"{isolated} node{'s have' if isolated > 1 else ' has'} no links and "
                       "behave exactly like that.")
        return out
    try:
        _, resources, routes = am.rate_control_incidence(graph, int(float(p["resources"])))
    except (ValueError, TypeError):
        return []
    out = [f"{routes.size} routes share {resources.size} resources."]
    if kind == "primal" and str(p["price"]).startswith("threshold"):
        out.append("With a threshold price nothing is charged until a load comes near N / τ = "
                   f"{float(p['threshold']) / float(p['slot']):.3g} per unit of time; until then the rates "
                   f"climb by κ w per unit of time.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of one of these models before it starts, as sentences
    for the check an interface makes.  Empty for every other model."""
    kind = _kind(rule)
    if kind is None or getattr(graph, "kind", "none") != "static":
        return []
    out: list[str] = []
    if kind in ("primal", "dual"):
        try:
            am.rate_control_incidence(graph, int(float(p["resources"])))
        except (ValueError, TypeError) as err:
            out.append(f"This network cannot be used: {err}. Every link must join a route to a "
                       "resource (a ring with an even number of nodes is the simplest example).")
    elif graph.weights is not None:
        out.append(f"{spec.name} is defined for networks without link weights.")
    elif kind == "connections" and not graph.directed:
        from .engines.e12_formation import MAX_PLAYERS

        if graph.n_nodes > MAX_PLAYERS:
            out.append(f"{spec.name} takes at most {MAX_PLAYERS} players: every step searches the "
                       "whole network from both players of a pair.")
    return out
