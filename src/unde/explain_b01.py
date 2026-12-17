"""Explanations for the models of batch B01 on engine E1: the node2vec walk
(PM-389), the elephant random walk (PM-390), limited imitation (PM-386),
social balance (PM-352), target-centred gossip (PM-415), synergistic
contagion (PM-384), the Emperor's dilemma (PM-417) and multilevel selection
(PM-516).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .spec import (
    ElephantWalkRule,
    FalseEnforcementRule,
    GroupSplittingRule,
    LimitedImitationRule,
    ModelSpec,
    SecondOrderWalkRule,
    SynergyRule,
    TargetGossipRule,
    TriadBalanceRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, SecondOrderWalkRule):
        p, q = _sym(spec, rule.return_param), _sym(spec, rule.inout_param)
        return [
            "A single walker starts on one node and moves along one link at every step.",
            "The first step goes to a neighbour drawn in proportion to the link weights (all equal "
            "on a network without weights).",
            "After that the walker remembers the node t it just came from. Each neighbour x of its "
            f"node gets a weight: 1/{p} if x is t itself, 1 if x is also a neighbour of t, and "
            f"1/{q} if x is two links away from t. The weight is multiplied by the link weight, and "
            "the next node is drawn in proportion.",
            f"A small {p} makes the walker step back often and stay near where it started; a small "
            f"{q} pushes it outward, away from the nodes it has just seen. With {p} = {q} = 1 it is "
            "the ordinary random walk.",
            "A walker on a node without links stops; otherwise the run ends at the step limit.",
        ]
    if isinstance(rule, ElephantWalkRule):
        p, q = _sym(spec, rule.memory_param), _sym(spec, rule.first_param)
        return [
            "A single walker moves along a line of nodes (a ring or a path), one node right or left "
            "at every step.",
            f"The first step goes right with probability {q} and left otherwise.",
            "Every later step looks back at the walker's whole past: one of its earlier steps is "
            f"picked, all equally likely, and repeated with probability {p} or reversed otherwise.",
            f"With {p} below 1/2 the walker tends to undo its past and stays near the start; above "
            f"1/2 it keeps drifting in the direction it first took. Above {p} = 3/4 its spread "
            "grows faster than ordinary diffusion.",
            "On a path the run stops when the next step would leave it; otherwise it ends at the "
            "step limit.",
        ]
    if isinstance(rule, LimitedImitationRule):
        a, b = rule.states
        common = [
            f"Every node is {a} or {b}. At every step all nodes update at the same time from phi, "
            f"the share of their neighbours that were {b} at the previous step.",
        ]
        if rule.response == "deterministic":
            common += [
                "Each node has an 'on' threshold drawn between 0 and 1/2 and an 'off' threshold "
                "drawn between 1/2 and 1, once at the start of the run.",
                f"A node is {b} after the update exactly when phi is at least its on threshold and "
                "below its off threshold: it imitates its neighbours, but not when nearly all of "
                "them have done the same.",
                "Averaged over the random thresholds, the chance of being on is the tent map: 2 phi "
                "up to phi = 1/2, then 2 (1 - phi).",
            ]
        else:
            common += [
                f"A node is {b} after the update with probability 2 phi when phi is at most 1/2, "
                "and 2 (1 - phi) above (the tent map), drawn afresh at every step.",
            ]
        common += [
            "A node without neighbours keeps its state.",
            "The run ends when an update changes nothing; a cycle or chaotic motion runs to the "
            "step limit.",
        ]
        return common
    if isinstance(rule, TriadBalanceRule):
        p, r0 = _sym(spec, rule.friendly_param), _sym(spec, rule.initial_param)
        out = [
            f"Every link is friendly or hostile; each starts friendly with probability {r0}.",
            "A triangle of three linked nodes is balanced when it has no hostile link or two "
            "(the enemy of my enemy is my friend), and imbalanced when it has one or three.",
        ]
        if rule.dynamics == "local":
            out += [
                "At each event a triangle is picked at random. If it is balanced nothing happens.",
                f"If it has one hostile link, that link becomes friendly with probability {p}; "
                "otherwise one of its two friendly links, picked at random, becomes hostile.",
                "If it has three hostile links, one of them, picked at random, becomes friendly.",
            ]
        else:
            out += [
                "At each event a link is picked at random. It changes sign if that lowers the number "
                "of imbalanced triangles in the whole network, with probability 1/2 if the number "
                "stays the same, and never if it would rise.",
            ]
        out += [
            "One unit of time is as many events as there are links. The run ends when no "
            "imbalanced triangle is left: then everyone is friends, or the nodes form two camps, "
            "friendly inside and hostile between."
            + (" It also ends if the state is jammed: imbalanced triangles remain, but every "
               "change would make more." if rule.dynamics == "constrained" else ""),
        ]
        return out
    if isinstance(rule, TargetGossipRule):
        q = _sym(spec, rule.spread_param)
        where = ("the victim's friends (nodes one link away)" if rule.reach == 1 else
                 "the nodes one or two links away from the victim")
        out = [
            "The gossip is about one node, the victim (the first initial node, or one picked at "
            "random). One of its neighbours, the originator (the second initial node, or one picked "
            "at random), knows it at the start.",
            f"It passes only between {where}, along links between them; the victim itself never "
            "passes it on.",
        ]
        if rule.attempts == "repeated":
            out.append(f"At every step each node that knows it, with probability {q}, tells all its "
                       "neighbours there who do not know yet; a node that fails tries again at the "
                       "next step.")
        else:
            out.append(f"A node tries only once, at the step after it heard the gossip: with "
                       f"probability {q} it tells all its neighbours there who do not know yet, and "
                       "otherwise it never passes it on.")
        out.append("The run ends when nobody who can still pass it on has anyone left to tell. "
                   "The spread factor f is the share of the neighbourhood that heard it; the "
                   "spreading time is the step at which the last of them did.")
        return out
    if isinstance(rule, SynergyRule):
        a, b, t = (_sym(spec, x) for x in (rule.rate_param, rule.synergy_param, rule.period_param))
        out = [
            f"Every host is S (susceptible), I (infected) or R (removed). An infected host stays "
            f"infected for exactly {t}, then is removed for good.",
            f"An infected host (the donor) infects each susceptible neighbour (the recipient) at a "
            f"rate {a} + extra, or 0 if that is negative. The extra term is the synergy, of "
            f"strength {b}:",
        ]
        if rule.synergy == "recipient":
            out.append(f"Recipient synergy: the extra is {b} x (the number of infected neighbours "
                       "attacking the recipient, minus 1). Several attackers together help each "
                       f"other when {b} > 0 and get in each other's way when {b} < 0.")
        else:
            out.append(f"Donor synergy: the extra is {b} x (the number of infected hosts joined to "
                       "the donor by a transmission: the host that infected it and those it has "
                       "infected). Connected donors are stronger when "
                       f"{b} > 0 and weaker when {b} < 0; with {a} at most -{b} a donor stops once it "
                       "has passed infection on, and the outbreak becomes a single winding path.")
        out.append("The rates change at every infection and removal; the run ends when no host is "
                   "infected.")
        return out
    if isinstance(rule, FalseEnforcementRule):
        k, smax = _sym(spec, rule.cost_param), _sym(spec, rule.conviction_param)
        return [
            "The initial nodes are true believers in a norm, with full conviction (S = 1). Everyone "
            f"else privately rejects it, with a conviction S drawn between 0 and {smax}.",
            "At the start everyone acts on their belief and nobody enforces anything.",
            "Pressure on an agent is the share of its neighbours enforcing against its belief minus "
            "the share enforcing for it. If the pressure is above S the agent complies against its "
            f"belief; if it is also above S + {k} (the extra cost of enforcing) it enforces the norm "
            "on others too, to look sincere.",
            "An agent acting on its belief enforces it when S times the share of neighbours "
            f"behaving against its belief is above {k}.",
            "Agents decide one at a time in a random order at every step" if rule.updating
            == "asynchronous" else "All agents decide at the same time at every step",
            "The run ends when a step changes nothing.",
        ]
    if isinstance(rule, GroupSplittingRule):
        return [
            "The population is split into m groups of at most n. Everyone is a cooperator or a "
            "defector. A cooperator pays a cost c so that the other members of its group share a "
            "benefit b; a defector pays nothing.",
            "Fitness is 1 - w + w x payoff. At every step one individual of the whole population is "
            "picked in proportion to fitness and has an offspring of its own type, who joins the "
            "same group (or, with probability lambda, another group).",
            "If the group now has more than n members it splits in two with probability q, and "
            "another group, picked at random, disappears; otherwise a random member of the group "
            "dies.",
            "Inside a group defectors do better, but groups of cooperators grow faster and split "
            "more often. The run ends when one type has taken over.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, SecondOrderWalkRule):
        return [
            "node: the walker's node after each step.",
            "distinct nodes visited: how many different nodes the walk has reached so far.",
            "distance from start: the number of links between the walker and its starting node.",
            "The node data gives each node's number of visits, and the events give the walk itself.",
        ]
    if isinstance(rule, ElephantWalkRule):
        return [
            "displacement: the walker's distance from its start, counted along the line (right "
            "positive), without wrapping round a ring.",
            "node: the node the walker is on.",
            "Over many runs the mean displacement and the mean squared displacement follow exact "
            "formulas (see the analytic results); the events give every step.",
        ]
    if isinstance(rule, LimitedImitationRule):
        return [
            "active fraction: the share of nodes in S1 after each update. Depending on the "
            "network's mean degree it settles, alternates between two values, or moves "
            "chaotically (period doubling, as in the source's Fig. 2).",
            "nodes that changed: how many nodes switched at that update.",
            "The node data gives each node's thresholds and its first and last state.",
        ]
    if isinstance(rule, TriadBalanceRule):
        return [
            "friendly link density: the share of links that are friendly.",
            "type k triangles: the share of triangles with k hostile links (types 1 and 3 are "
            "imbalanced); imbalanced triangles: how many are left.",
            "At the end, the node data gives the camp of every node when the network is balanced, "
            "and the events list every link with its first and last sign.",
        ]
    if isinstance(rule, TargetGossipRule):
        return [
            "informed: how many nodes know the gossip; informed share: their share of the "
            "neighbourhood, which ends at the spread factor f.",
            "The scalars give the victim, the originator, the victim's degree k, f and the spreading "
            "time; the node data gives the step at which each node heard it (-1: never or outside "
            "the neighbourhood).",
            "Over many victims, the source finds the spreading time growing like log k and f lowest "
            "at a middle degree on scale-free and school friendship networks.",
        ]
    if isinstance(rule, SynergyRule):
        return [
            "S, I, R: how many hosts are in each state; ever infected: how many have been infected "
            "so far.",
            "At the end, the node data gives each host's infection time and the host that infected "
            "it, which draws the tree of transmissions (dense with helping synergy, sparse and "
            "branching with interfering synergy, as in the source's Fig. 3).",
        ]
    if isinstance(rule, FalseEnforcementRule):
        return [
            "disbelievers complying: the share of agents who reject the norm but follow it in "
            "public; near 1 means the unpopular norm has taken over (the source's Fig. 1).",
            "enforcing compliance / enforcing deviance: shares of agents pressuring others each way; "
            "false enforcers: agents enforcing a norm they privately reject.",
            "The node data gives each agent's belief, conviction, choice and enforcement.",
        ]
    if isinstance(rule, GroupSplittingRule):
        return [
            "cooperator fraction: the share of cooperators in the whole population.",
            "cooperator groups / defector groups / mixed groups: how many groups are pure or "
            "mixed; population: the total number of individuals.",
            "Over many runs, the share that end with cooperators is their fixation probability; "
            "compare it with 1 / (n m), the value without selection.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> list[str]:
    """Remarks on a particular network and parameter values."""
    out: list[str] = []
    rule = spec.rule
    if isinstance(rule, SecondOrderWalkRule):
        p, q = float(params[rule.return_param]), float(params[rule.inout_param])
        if p == 1.0 and q == 1.0:
            out.append("With p = q = 1 this is the ordinary random walk.")
    if isinstance(rule, ElephantWalkRule):
        p = float(params[rule.memory_param])
        if p == 0.5:
            out.append("With p = 1/2 the memory has no effect: this is the ordinary random walk.")
        elif p > 0.75:
            out.append("With p above 3/4 the spread grows faster than ordinary diffusion "
                       "(mean squared displacement about t^(4p-2)).")
        out.append("The displacement is counted on the unrolled line: on a ring the steps are the "
                   "source's walk for any number of steps, and only the node wraps round.")
    if isinstance(rule, TriadBalanceRule) and rule.dynamics == "local":
        from .analytic_balance import balance_stationary_density

        p = float(params[rule.friendly_param])
        if p < 0.5:
            out.append("On a large complete graph the friendly density settles near "
                       f"{balance_stationary_density(p):.3f} (Antal et al. 2005, Eq. 8); a small "
                       "network eventually splits into two camps.")
        else:
            out.append("With p at least 1/2 a complete graph ends with everyone friends (Antal et al. "
                       "2005, Sec. III).")
    if isinstance(rule, TargetGossipRule) and float(params[rule.spread_param]) == 0.0:
        out.append("With q = 0 only the originator knows: f = 1/k and the spreading time is 0.")
    if isinstance(rule, SynergyRule) and float(params[rule.synergy_param]) == 0.0:
        out.append("With beta = 0 there is no synergy: each infected host passes infection to each "
                   "neighbour with probability 1 - exp(-alpha tau), and on a square lattice "
                   "outbreaks become large above alpha tau = ln 2 (about 0.69).")
    if isinstance(rule, FalseEnforcementRule):
        out.append("Choose the true believers as initial nodes: a few placed close together can "
                   "start a cascade on a lattice where the same number scattered at random "
                   "usually cannot.")
    if isinstance(rule, GroupSplittingRule):
        n, m = int(float(params[rule.group_size])), int(float(params[rule.groups]))
        if m > 2:
            from .analytic_multilevel import multilevel_critical_ratio

            out.append(f"With weak selection and rare splitting, cooperation is favoured when b/c is "
                       f"above 1 + n/(m - 2) = {multilevel_critical_ratio(n, m):.3g} (Traulsen, Nowak "
                       "2006); larger q lowers that bar.")
        else:
            out.append("With fewer than 3 groups, rare splitting cannot favour cooperation (Traulsen, "
                       "Nowak 2006); frequent splitting (q near 1) can.")
    if spec.id == "PM-534":
        from .analytic_chase import escape_lambda_c

        lam = float(params.get("lambda", 0.0))
        out.append("On an infinite tree whose nodes all have d + 1 neighbours, type 1 can survive "
                   "only if λ is below λc = (2d - 1) + sqrt((2d - 1)^2 - 1) (Kordzakhia 2005, "
                   f"Theorem 1): λc = {escape_lambda_c(2):.2f} for d = 2 and "
                   f"{escape_lambda_c(3):.2f} for d = 3; here λ = {lam:g}.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, params: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons a run cannot start on this network, in words."""
    out: list[str] = []
    if isinstance(rule, ElephantWalkRule) and getattr(graph, "kind", "") == "static":
        from .engines.e1_memorywalk import _line

        try:
            _line(graph)
        except ValueError as exc:
            out.append(str(exc).capitalize() + ".")
        if graph.weights is not None:
            out.append(f"{spec.name} is defined for networks without link weights.")
    if isinstance(rule, TriadBalanceRule) and getattr(graph, "kind", "") == "static":
        if graph.weights is not None:
            out.append(f"{spec.name} is defined for networks without link weights.")
        else:
            a = graph.to_scipy()
            a = ((a + a.T) > 0).astype(np.float64)
            a.setdiag(0)
            if float((a @ a).multiply(a).sum()) == 0.0:
                out.append(f"{spec.name} needs a network with triangles: they are the triads it "
                           "balances.")
    if (isinstance(rule, SecondOrderWalkRule) and getattr(graph, "kind", "") == "static"
            and graph.weights is not None and graph.weights.min(initial=1.0) <= 0):
        out.append(f"{spec.name} needs positive link weights.")
    if isinstance(rule, TargetGossipRule) and getattr(graph, "kind", "") == "static":
        if graph.weights is not None:
            out.append(f"{spec.name} is defined for networks without link weights.")
        elif graph.n_edges == 0:
            out.append(f"{spec.name} needs a network with links: the originator is a neighbour of "
                       "the victim.")
    if isinstance(rule, SynergyRule) and getattr(graph, "kind", "") == "static" and graph.weights is not None:
        out.append(f"{spec.name} is defined for networks without link weights.")
    if (isinstance(rule, FalseEnforcementRule) and getattr(graph, "kind", "") == "static"
            and graph.weights is not None):
        out.append(f"{spec.name} is defined for networks without link weights.")
    return out
