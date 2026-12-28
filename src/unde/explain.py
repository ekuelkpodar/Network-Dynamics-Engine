"""Plain-language explanations of a model, generated from its specification.

Nothing here is free text about a particular model: the steps are derived
from the same rule the engine runs, so the explanation cannot drift from the
simulation.  Threshold statements come from :mod:`unde.analytic` and each says
which approximation it rests on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import (
    analytic,
    explain_cascade,
    explain_neural,
    explain_spins,
    explain_structure,
    explain_transport,
    models,
)
from . import explain_activity as explain_activity
from . import explain_aggregates as explain_aggregates
from . import explain_automata as explain_automata
from . import explain_b01 as explain_b01
from . import explain_b02 as explain_b02
from . import explain_b03 as explain_b03
from . import explain_b04 as explain_b04
from . import explain_b05 as explain_b05
from . import explain_b06 as explain_b06
from . import explain_b07 as explain_b07
from . import explain_b08 as explain_b08
from . import explain_b09 as explain_b09
from . import explain_b10 as explain_b10
from . import explain_b11 as explain_b11
from . import explain_b12 as explain_b12
from . import explain_b13 as explain_b13
from . import explain_b14 as explain_b14
from . import explain_b15 as explain_b15
from . import explain_banking as explain_banking
from . import explain_biology as explain_biology
from . import explain_biology2 as explain_biology2
from . import explain_bistable as explain_bistable
from . import explain_boxes as explain_boxes
from . import explain_bursts as explain_bursts
from . import explain_cascades3 as explain_cascades3
from . import explain_chains as explain_chains
from . import explain_circuits as explain_circuits
from . import explain_consensus as explain_consensus
from . import explain_contagion as explain_contagion
from . import explain_cooperation as explain_cooperation
from . import explain_criticality as explain_criticality
from . import explain_crowd as explain_crowd
from . import explain_culture as explain_culture
from . import explain_ecology as explain_ecology
from . import explain_ecology2 as explain_ecology2
from . import explain_economy as explain_economy
from . import explain_editwar as explain_editwar
from . import explain_epidemic2 as explain_epidemic2
from . import explain_evolution as explain_evolution
from . import explain_evolution2 as explain_evolution2
from . import explain_exchange as explain_exchange
from . import explain_finance as explain_finance
from . import explain_finance2 as explain_finance2
from . import explain_flows2 as explain_flows2
from . import explain_foodwebs as explain_foodwebs
from . import explain_fronts as explain_fronts
from . import explain_games2 as explain_games2
from . import explain_grid as explain_grid
from . import explain_growth as explain_growth
from . import explain_growthflow as explain_growthflow
from . import explain_influence as explain_influence
from . import explain_insects as explain_insects
from . import explain_intensity as explain_intensity
from . import explain_lattices as explain_lattices
from . import explain_learning as explain_learning
from . import explain_markets as explain_markets
from . import explain_markets2 as explain_markets2
from . import explain_markets3 as explain_markets3
from . import explain_mobility as explain_mobility
from . import explain_neurons2 as explain_neurons2
from . import explain_opinion2 as explain_opinion2
from . import explain_organisations as explain_organisations
from . import explain_oscillators as explain_oscillators
from . import explain_oscillators3 as explain_oscillators3
from . import explain_overload as explain_overload
from . import explain_points as explain_points
from . import explain_points2 as explain_points2
from . import explain_popularity as explain_popularity
from . import explain_queues as explain_queues
from . import explain_roadflow as explain_roadflow
from . import explain_rumours as explain_rumours
from . import explain_social as explain_social
from . import explain_social2 as explain_social2
from . import explain_spatial as explain_spatial
from . import explain_spatialgames as explain_spatialgames
from . import explain_streams as explain_streams
from . import explain_supply as explain_supply
from . import explain_swarms as explain_swarms
from . import explain_transients as explain_transients
from . import explain_transport2 as explain_transport2
from . import explain_walks2 as explain_walks2
from . import explain_walks3 as explain_walks3
from . import explain_wireless as explain_wireless
from .explain_control import hints as _control_hints
from .explain_control import how as _control_how
from .explain_control import watch as _control_watch
from .explain_navigation import hints as _navigation_hints
from .explain_navigation import how as _navigation_how
from .explain_navigation import watch as _navigation_watch
from .explain_protocols import hints as _protocols_hints
from .explain_protocols import how as _protocols_how
from .explain_protocols import watch as _protocols_watch
from .explain_traffic import hints as _traffic_hints
from .explain_traffic import how as _traffic_how
from .explain_traffic import watch as _traffic_watch
from .registry import load_registry
from .spec import (
    ActivationRule,
    AgentRule,
    AssignmentRule,
    BranchingRule,
    ClearingRule,
    CompartmentalRule,
    Contact,
    DirectedPercolationRule,
    GroupUpdateRule,
    ImitationRule,
    InvasionRule,
    LinearRule,
    LoadRule,
    ModelSpec,
    NetworkSolveRule,
    OdeRule,
    PairInfluenceRule,
    PointProcessRule,
    QueueRule,
    SandpileRule,
    StepContagionRule,
    StructuralRule,
    TemporalOdeRule,
)
from .substrates import metrics

STATE_NAMES = {"S": "susceptible", "I": "infected", "R": "removed", "E": "exposed"}
#: states of the two-disease model PM-013: capital letters are current infections, lower case past ones
STATE_NAMES.update({
    "A": "A-infected", "B": "B-infected", "AB": "doubly infected",
    "a": "A-recovered", "b": "B-recovered", "aB": "A-recovered and B-infected",
    "Ab": "A-infected and B-recovered", "ab": "doubly recovered",
})


def _state(code: str) -> str:
    return STATE_NAMES.get(code, code)


def _sym(spec: ModelSpec, name: str | None) -> str:
    if name is None:
        return ""
    if name.startswith("1-"):
        return f"1 − {_sym(spec, name[2:])}"
    if "*" in name:
        return " × ".join(_sym(spec, part.strip()) for part in name.split("*"))
    try:
        return spec.param(name).symbol or name
    except KeyError:
        return name


def _a(word: str) -> str:
    return ("An " if word[0].lower() in "aeiou" else "A ") + word


def how_it_works(spec: ModelSpec, variant: str | None = None) -> list[str]:
    """The model's rule as a list of plain sentences."""
    rule = spec.rule_for(variant)
    if (b01 := explain_b01.how(spec, rule)) is not None:
        return b01
    if (b02 := explain_b02.how(spec, rule)) is not None:
        return b02
    if (b03 := explain_b03.how(spec, rule)) is not None:
        return b03
    if (b04 := explain_b04.how(spec, rule)) is not None:
        return b04
    if (b05 := explain_b05.how(spec, rule)) is not None:
        return b05
    if (b06 := explain_b06.how(spec, rule)) is not None:
        return b06
    if (b07 := explain_b07.how(spec, rule)) is not None:
        return b07
    if (b08 := explain_b08.how(spec, rule)) is not None:
        return b08
    if (b09 := explain_b09.how(spec, rule)) is not None:
        return b09
    if (b10 := explain_b10.how(spec, rule)) is not None:
        return b10
    if (b11 := explain_b11.how(spec, rule)) is not None:
        return b11
    if (b12 := explain_b12.how(spec, rule)) is not None:
        return b12
    if (b13 := explain_b13.how(spec, rule)) is not None:
        return b13
    if (b14 := explain_b14.how(spec, rule)) is not None:
        return b14
    if (b15 := explain_b15.how(spec, rule)) is not None:
        return b15
    if (streams := explain_streams.how(spec, rule)) is not None:
        return streams
    if (culture := explain_culture.how(spec, rule)) is not None:
        return culture
    if (influence := explain_influence.how(spec, rule)) is not None:
        return influence
    if (bursts := explain_bursts.how(spec, rule)) is not None:
        return bursts
    if (neurons2 := explain_neurons2.how(spec, rule)) is not None:
        return neurons2
    if (navigation := _navigation_how(spec, rule)) is not None:
        return navigation
    if (ecology := explain_ecology.how(spec, rule)) is not None:
        return ecology
    if (ecology2 := explain_ecology2.how(spec, rule)) is not None:
        return ecology2
    if (foodwebs := explain_foodwebs.how(spec, rule)) is not None:
        return foodwebs
    if (markets3 := explain_markets3.how(spec, rule)) is not None:
        return markets3
    if (protocols := _protocols_how(spec, rule)) is not None:
        return protocols
    if (transport2 := explain_transport2.how(spec, rule)) is not None:
        return transport2
    if (wireless := explain_wireless.how(spec, rule)) is not None:
        return wireless
    if (roadflow := explain_roadflow.how(spec, rule)) is not None:
        return roadflow
    if (supply := explain_supply.how(spec, rule)) is not None:
        return supply
    if (control := _control_how(spec, rule)) is not None:
        return control
    if (evolution2 := explain_evolution2.how(spec, rule)) is not None:
        return evolution2
    if (cascades3 := explain_cascades3.how(spec, rule)) is not None:
        return cascades3
    if (automata := explain_automata.how(spec, rule)) is not None:
        return automata
    if (criticality := explain_criticality.how(spec, rule)) is not None:
        return criticality
    if (fronts := explain_fronts.how(spec, rule)) is not None:
        return fronts
    if (intensity := explain_intensity.how(spec, rule)) is not None:
        return intensity
    if (banking := explain_banking.how(spec, rule)) is not None:
        return banking
    if (biology2 := explain_biology2.how(spec, rule)) is not None:
        return biology2
    if (finance2 := explain_finance2.how(spec, rule)) is not None:
        return finance2
    if (flows2 := explain_flows2.how(spec, rule)) is not None:
        return flows2
    if (growthflow := explain_growthflow.how(spec, rule)) is not None:
        return growthflow
    if (grid := explain_grid.how(spec, rule)) is not None:
        return grid
    if (spatial := explain_spatial.how(spec, rule)) is not None:
        return spatial
    if (boxes := explain_boxes.how(spec, rule)) is not None:
        return boxes
    if (walks3 := explain_walks3.how(spec, rule)) is not None:
        return walks3
    if (markets := explain_markets.how(spec, rule)) is not None:
        return markets
    if (markets2 := explain_markets2.how(spec, rule)) is not None:
        return markets2
    if (evolution := explain_evolution.how(spec, rule)) is not None:
        return evolution
    if (cooperation := explain_cooperation.how(spec, rule)) is not None:
        return cooperation
    if (activity := explain_activity.how(spec, rule)) is not None:
        return activity
    if (bistable := explain_bistable.how(spec, rule)) is not None:
        return bistable
    if (circuits := explain_circuits.how(spec, rule)) is not None:
        return circuits
    if (transients := explain_transients.how(spec, rule)) is not None:
        return transients
    if (chains := explain_chains.how(spec, rule)) is not None:
        return chains
    if (popularity := explain_popularity.how(spec, rule)) is not None:
        return popularity
    if (oscillators3 := explain_oscillators3.how(spec, rule)) is not None:
        return oscillators3
    if (oscillators := explain_oscillators.how(spec, rule)) is not None:
        return oscillators
    walks2 = explain_walks2.how(spec, rule)
    if walks2 is not None:
        return walks2
    structure = explain_structure.how(spec, rule)
    if structure is not None:
        return structure
    cascade = explain_cascade.how(spec, rule)
    if cascade is not None:
        return cascade
    spins = explain_spins.how(spec, rule)
    if spins is not None:
        return spins
    transport = explain_transport.how(spec, rule)
    if transport is not None:
        return transport
    neural = explain_neural.how(spec, rule)
    if neural is not None:
        return neural
    growth = explain_growth.how(spec, rule)
    if growth is not None:
        return growth
    finance = explain_finance.how(spec, rule)
    if finance is not None:
        return finance
    exchange = explain_exchange.how(spec, rule)
    if exchange is not None:
        return exchange
    contagion = explain_contagion.how(spec, rule)
    if contagion is not None:
        return contagion
    traffic = _traffic_how(spec, rule)
    if traffic is not None:
        return traffic
    overload = explain_overload.how(spec, rule)
    if overload is not None:
        return overload
    if (epidemic2 := explain_epidemic2.how(spec, rule)) is not None:
        return epidemic2
    mobility = explain_mobility.how(spec, rule)
    if mobility is not None:
        return mobility
    biology = explain_biology.how(spec, rule)
    if biology is not None:
        return biology
    social = explain_social.how(spec, rule)
    if social is not None:
        return social
    opinion2 = explain_opinion2.how(spec, rule)
    if opinion2 is not None:
        return opinion2
    if (social2 := explain_social2.how(spec, rule)) is not None:
        return social2
    if (editwar := explain_editwar.how(spec, rule)) is not None:
        return editwar
    if (crowd := explain_crowd.how(spec, rule)) is not None:
        return crowd
    if (lattices := explain_lattices.how(spec, rule)) is not None:
        return lattices
    if (rumours := explain_rumours.how(spec, rule)) is not None:
        return rumours
    if (aggregates := explain_aggregates.how(spec, rule)) is not None:
        return aggregates
    if (learning := explain_learning.how(spec, rule)) is not None:
        return learning
    if (organisations := explain_organisations.how(spec, rule)) is not None:
        return organisations
    if (swarms := explain_swarms.how(spec, rule)) is not None:
        return swarms
    if (insects := explain_insects.how(spec, rule)) is not None:
        return insects
    if (spatialgames := explain_spatialgames.how(spec, rule)) is not None:
        return spatialgames
    if (games2 := explain_games2.how(spec, rule)) is not None:
        return games2
    if (economy := explain_economy.how(spec, rule)) is not None:
        return economy
    if (points := explain_points.how(spec, rule)) is not None:
        return points
    if (points2 := explain_points2.how(spec, rule)) is not None:
        return points2
    if (queues := explain_queues.how(spec, rule)) is not None:
        return queues
    if (consensus := explain_consensus.how(spec, rule)) is not None:
        return consensus
    out: list[str] = []
    if isinstance(rule, CompartmentalRule):
        names = ", ".join(f"{_state(s)} ({s})" for s in rule.states)
        out.append(f"Every node is in one of {len(rule.states)} states: {names}.")
        told: set[tuple[str, str, str]] = set()
        for t in rule.transitions:
            if isinstance(t, Contact):
                key = (t.src, t.dst, t.rate)
                by = [_state(c.by) for c in rule.transitions
                      if isinstance(c, Contact) and (c.src, c.dst, c.rate) == key]
                if len(by) > 1:  # one sentence for all neighbour states with the same effect
                    if key not in told:
                        told.add(key)
                        out.append(
                            f"{_a(_state(t.src))} node becomes {_state(t.dst)} at rate "
                            f"{_sym(spec, t.rate)} for each neighbour it has that is "
                            f"{', '.join(by[:-1])} or {by[-1]} (times the link weight, on a "
                            "weighted network).")
                    continue
                out.append(
                    f"{_a(_state(t.src))} node becomes {_state(t.dst)} at rate {_sym(spec, t.rate)} "
                    f"for each {_state(t.by)} neighbour it has (times the link weight, on a "
                    "weighted network).")
            else:
                out.append(f"{_a(_state(t.src))} node becomes {_state(t.dst)} at rate "
                           f"{_sym(spec, t.rate)}, whatever its neighbours are doing.")
        out.append("Time is continuous. A rate r means the waiting time is random with mean 1/r "
                   "(exponentially distributed), so events happen one at a time, in random order.")
        if len(rule.seed_states) > 1:
            turn = ", ".join(_state(s) for s in rule.seed_states)
            start = f"the chosen nodes taking these states in turn: {turn}; all"
        else:
            start = f"the chosen nodes {_state(rule.seed_state)} and all"
        out.append(f"The run starts with {start} "
                   f"others {_state(rule.states[0])}. It ends when no further change is possible "
                   "or a limit is reached.")
    elif isinstance(rule, ActivationRule):
        out.append("Every node is either inactive or active. An active node stays active.")
        if rule.mechanism == "edge-probability":
            src = (f" The choice parameter '{rule.probability_source_param}' selects one "
                   "probability for all links or the link weights as probabilities."
                   if rule.probability_source_param else "")
            out.append(
                "When a node becomes active it gets exactly one chance to activate each inactive "
                f"neighbour it points to, succeeding with probability {_sym(spec, rule.probability)}, "
                f"independently for each link.{src}")
        else:
            if rule.influence == "inverse-in-degree":
                infl = "the fraction of its neighbours that are active"
            elif rule.influence == "edge-weight":
                infl = "the total weight of the links from its active neighbours"
            else:
                infl = ("the influence of its active neighbours (their fraction, or the total "
                        f"weight of their links, selected by '{rule.influence_param}')")
            if rule.thresholds == "uniform01":
                thr = ("its threshold, a number drawn uniformly between 0 and 1 for each node at "
                       "the start of each run")
            else:
                thr = f"its threshold {_sym(spec, rule.threshold_param)}"
            out.append(f"An inactive node becomes active as soon as {infl} is at least {thr}.")
        out.append("Time advances in rounds: all nodes that can activate in a round do so together. "
                   "The run ends in the first round in which nothing changes.")
    elif isinstance(rule, OdeRule | PointProcessRule | BranchingRule | LoadRule | StructuralRule
                    | TemporalOdeRule | GroupUpdateRule | AssignmentRule | NetworkSolveRule
                    | ClearingRule | QueueRule | SandpileRule | DirectedPercolationRule
                    | InvasionRule | PairInfluenceRule):
        out.extend(_how_phase4(spec, rule))
    elif isinstance(rule, ImitationRule):
        out.extend(_how_imitation(spec, rule))
    elif isinstance(rule, AgentRule):
        out.extend(_how_agents(spec, rule))
    elif isinstance(rule, StepContagionRule):
        out.extend(_how_step_contagion(spec, rule))
    else:
        assert isinstance(rule, LinearRule)
        op = {
            "T-left": "moves along a link chosen in proportion to its weight (each node passes "
                      "its content to its neighbours in equal shares on an unweighted network)",
            "W-row": "replaces each node's value by the weighted average of its neighbours' values",
            "W-sym": "mixes each node's value with its neighbours', using the symmetric "
                     "normalisation D^-1/2 A D^-1/2",
            "L-left": "moves content along every link in proportion to the difference between "
                      "its two ends",
            "parameter": f"mixes values between neighbours, normalised as selected by "
                         f"'{rule.operator_param}'",
            "A-left": "adds to each node the content of its neighbours (the adjacency matrix "
                      "applied to the node values), so that content multiplies along walks",
        }[rule.operator]
        if rule.reweight == "leading-eigenvector":
            out.append("The links are first given weights: the link between i and j gets "
                       "ψ_i ψ_j, where ψ is the eigenvector of the largest eigenvalue λ of the "
                       "adjacency matrix. A step from i to a neighbour j then has probability "
                       "ψ_j / (λ ψ_i), which makes all walks of the same length between the same "
                       "two nodes equally likely.")
        elif rule.reweight == "distance-power":
            out.append("Steps are not limited to links: from node i any other node j can be "
                       "reached in one step, with probability proportional to d_ij to the power "
                       f"−{_sym(spec, rule.reweight_param)}, where d_ij is the number of links on "
                       "the shortest path between them. In what follows these distance weights "
                       "play the role of link weights.")
        if rule.mode == "walker":
            out.append(f"A single walker sits on one node and at every step {op.split(' (')[0]}.")
            if rule.restart:
                out.append(f"Before each step, with probability {_sym(spec, rule.restart)} it jumps "
                           "back to its start node instead.")
            out.append("The run records where the walker has been.")
        elif rule.mode == "flow":
            out.append("Every node holds a number. In continuous time the dynamics "
                       f"{op}, at rate {_sym(spec, rule.rate)}.")
            if rule.horizon is not None:
                out.append(f"The run ends at time {rule.horizon:g} unless another time limit is "
                           "given.")
            if rule.growth and rule.operator == "A-left":
                out.append("Started from one unit on a single node, the values at the end of the "
                           "run count the walks from that node to every node, a walk of k links "
                           f"with weight {_sym(spec, rule.rate)}^k / k!.")
            out.append("There is no randomness: the same start always gives the same result. "
                       "The solution is computed exactly at the requested times, not by small "
                       "time steps.")
        else:
            gain = "" if rule.gain == "1" else f", scaled by {_sym(spec, rule.gain) or rule.gain}"
            out.append(f"Every node holds a number. Each iteration {op}{gain}.")
            if rule.source_gain != "0":
                out.append(f"Then a share {_sym(spec, rule.source_gain)} of each node's starting value is added back.")
            out.append("There is no randomness. The run ends when the values stop changing "
                       "(to within numerical precision) or at the iteration limit.")
        if rule.conserves_sum:
            out.append("The total over all nodes stays constant.")
    return out


def _how_step_contagion(spec: ModelSpec, rule: StepContagionRule) -> list[str]:
    """Sentences for one-step contagion (Reed-Frost epidemics, excitable networks)."""
    sus = rule.susceptible
    cons = rule.contagions
    names = [sus] + [x for c in cons for x in (c.name, c.after)]
    out = [f"Every node is in one of {len(names)} states: {', '.join(names)}.",
           "Time advances in steps. Everything that happens at a step is decided from the states "
           "just before it, for all nodes at once."]
    for c in cons:
        step = "one time step" if c.period is None else f"a time step of length {_sym(spec, c.period)}"
        if rule.strength_is == "link-probability":
            chance = f"with probability {_sym(spec, c.strength)}, independently for each neighbour"
        else:
            chance = (f"independently for each neighbour, with a probability attached to the link; the "
                      f"link probabilities average {_sym(spec, c.strength)} divided by the network's mean "
                      f"degree, so that {_a(c.name).lower()} node surrounded by {sus} nodes reaches "
                      f"{_sym(spec, c.strength)} of them on average")
        out.append(f"{_a(c.name)} node stays {c.name} for exactly {step}. At the end of it, "
                   f"it makes each {sus} neighbour {c.name} {chance}; then it becomes {c.after}.")
    if rule.links is not None:
        out.append(f"The link probabilities are set by '{rule.links}': either the same on every link, or "
                   "drawn once at the start of the run, one per link and the same in both directions, "
                   "uniformly between zero and twice the average.")
    if rule.drive is not None:
        out.append(f"At every step each {sus} node also becomes {cons[0].name} on its own, with "
                   f"probability 1 − exp(−{_sym(spec, rule.drive)}): the outside stimulus, independent "
                   "for every node.")
    if rule.cycle is not None:
        out.append(f"A node cycles through {_sym(spec, rule.cycle)} states, one per step: {sus}, "
                   f"{cons[0].name}, then {_sym(spec, rule.cycle)} − 2 steps {cons[0].after}, during which "
                   f"nothing can make it {cons[0].name}, then {sus} again.")
    else:
        after = " or ".join(c.after for c in cons)
        out.append(f"A node that is {after} never changes again"
                   + (": having had one makes it immune to all." if len(cons) > 1 else "."))
    if len(cons) > 1:
        out.append("The steps of the different kinds need not have the same length, so one can move "
                   "more often than another. When several reach the same node at the same instant, "
                   f"'{rule.tie}' decides which it takes: a fair draw, or always the one named.")
    turn = (cons[0].name if len(cons) == 1
            else "taking these states in turn: " + ", ".join(c.name for c in cons))
    end = (f"With no outside stimulus the run ends when every node is {sus}; with one it has no end and "
           "stops at the step limit." if rule.cycle is not None or rule.drive is not None
           else "The run ends when no node can pass anything on.")
    out.append(f"The run starts with the chosen nodes {turn}, and all others {sus}. {end}")
    return out


def _how_phase4(spec: ModelSpec, rule: Any) -> list[str]:
    """Sentences for the rules of engines E4-E8, E10 and E13, and for group updates."""
    if isinstance(rule, GroupUpdateRule):
        lose, win = rule.states
        return [
            f"Every node is a seat in a meeting place and holds one of two opinions: {lose} or {win}. "
            "The network is a set of groups (meeting places); every seat belongs to exactly one group.",
            "One cycle: first everyone moves. The opinions are dealt out again over all seats "
            "completely at random, so each cycle people meet different people in groups of the same sizes.",
            "Then every group discusses, all groups at the same time. Each group counts its members: "
            "if more than half hold one opinion, every member of the group adopts it.",
            f"A group split exactly in half (possible only in groups of even size) turns entirely {rule.tie}. "
            "This is the only asymmetry between the two opinions.",
            "Groups of one member never change. The run ends when everyone holds the same opinion, "
            "or at the cycle limit.",
            f"The run starts with the chosen nodes {win} and all others {lose}.",
        ]
    if isinstance(rule, PairInfluenceRule):
        a, b = rule.states
        unlike = ("If the two disagree, the neighbour on each side takes the opinion of the member of the "
                  "pair that is further from it, so that it disagrees with the member next to it."
                  if rule.disagreement == "oppose" else
                  "If the two disagree, nothing happens.")
        ends = ("everyone holds the same opinion, or neighbours disagree all along the chain (a stalemate)"
                if rule.disagreement == "oppose" else "everyone holds the same opinion")
        return [
            f"The network is a chain: every node is a person with a neighbour on each side, except the two "
            f"at the ends. Each person holds one of two opinions, {a} or {b}.",
            "One update: a pair of neighbours is picked at random. If the two agree, the person on each side "
            "of the pair takes their opinion.",
            unlike,
            "At an end of the chain the pair has a neighbour on one side only. One Monte Carlo step is as "
            "many updates as there are people.",
            f"The run starts with the chosen nodes holding {b} and all others {a}. It ends when no update "
            f"can change anything: {ends}.",
        ]
    if isinstance(rule, OdeRule) and rule.system == "kuramoto":
        return [
            "Every node is an oscillator. Its state is a phase, an angle that keeps turning.",
            "Left alone, each oscillator turns at its own natural frequency. The natural "
            "frequencies are drawn at random from the chosen distribution "
            f"({_sym(spec, 'frequencies')}, centred on 0, width {_sym(spec, 'frequency_width')}), "
            "or are the values you give.",
            "Every link pulls the two oscillators it joins towards each other: an oscillator's "
            f"speed is its natural frequency plus {_sym(spec, 'coupling')} times the sum, over "
            "its neighbours, of the sine of (the neighbour's phase minus its own phase), times "
            "the weight of the link if links have weights. The coupling can be divided by the "
            "number of nodes or by the mean degree first.",
            "The run starts from phases drawn uniformly at random around the circle, unless "
            "you give the starting phases.",
            "The order parameter r measures how much the oscillators are in step: it is the "
            "length of the average of all phases seen as points on a circle. 0 means spread "
            "evenly, 1 means all at the same phase.",
            "Once frequencies and starting phases are drawn there is no further randomness. "
            "The equations are integrated numerically to high accuracy up to the time limit you set.",
        ]
    if isinstance(rule, PointProcessRule) and rule.process == "hawkes":
        return [
            "The model produces events in time. Without a network there is one stream of "
            "events; on a network every node has its own stream.",
            f"Every stream has a constant background rate {_sym(spec, 'lam')} of events.",
            f"Each event raises the rate of its own stream by {_sym(spec, 'alpha')}"
            f" and, on a network, the rate of every neighbouring node by {_sym(spec, 'alpha_cross')}"
            " (times the weight of the link if links have weights).",
            f"Every such rise then fades exponentially at rate {_sym(spec, 'beta')}. The rises "
            "from different events add up.",
            "The run starts at time 0 with no earlier events. Event times are sampled exactly, "
            "one event at a time, not on a time grid. For each event the run records whether it "
            "came from the background rate or was triggered by earlier events.",
        ]
    if isinstance(rule, OdeRule) and rule.system == "swing":
        return [
            "Every node is a rotating machine of a power grid: a generator that feeds power in "
            f"(positive {_sym(spec, 'power')}) or a consumer that takes power out (negative). "
            "Its state is a phase, an angle, and the velocity at which that angle turns, "
            "measured relative to the grid's standard frequency.",
            "Every link is a power line. It carries power from the machine that is ahead in "
            f"phase to the one behind: {_sym(spec, 'coupling')} times the sine of the phase "
            "difference (times the weight of the line if lines have weights). A line can never "
            f"carry more than {_sym(spec, 'coupling')}.",
            "A machine speeds up when it gets more power than it loses: its acceleration is its "
            f"own power, minus {_sym(spec, 'damping')} times its velocity (friction), plus the "
            "power arriving over its lines.",
            "When supply, demand and lines are in balance, all machines turn at the same "
            "velocity with fixed phase differences: the grid is in step (phase-locked). By "
            "default the run starts in that state; it can also start from random phases at "
            "zero velocity, or from values you give.",
            f"A fault can be switched on: from time {_sym(spec, 'fault_start')} "
            f"and for a duration {_sym(spec, 'fault_duration')}, node {_sym(spec, 'fault_node')} "
            f"absorbs {_sym(spec, 'fault_power')} more power than usual. The extra energy "
            "comes out of the rotation of the machines.",
            "After the fault the grid either swings back into step, or it stays out of step "
            "for good: because the machines have inertia, both outcomes are possible for the "
            "same grid.",
            "There is no randomness apart from a random start, if you choose one. The "
            "equations are integrated numerically to high accuracy up to the time limit you set.",
        ]
    if isinstance(rule, OdeRule) and rule.system == "replicator":
        return [
            "There is no network: the model follows the shares of a large population that use "
            "each of several strategies. The shares add up to 1.",
            f"The payoff matrix {_sym(spec, 'payoff')} says what a user of one strategy earns "
            "against a user of another. A strategy's fitness is its average payoff against the "
            "current mix of the population.",
            "A strategy's share grows at a rate equal to its share times (its fitness minus the "
            "average fitness of the population). Strategies that do better than average spread; "
            "those that do worse shrink.",
            "A strategy that is absent stays absent: the model has no mutation.",
            "The run starts from shares you give, or from a mix drawn at random (every mix "
            "equally likely).",
            "Once the starting mix is fixed there is no randomness. The equations are integrated "
            "numerically to high accuracy up to the time limit you set.",
        ]
    if isinstance(rule, OdeRule):
        return [
            "There is no network: the model follows one number, the fraction F of eventual "
            "buyers who have already bought.",
            f"Someone who has not bought yet buys at rate {_sym(spec, 'p')} + {_sym(spec, 'q')} × F: "
            f"a constant part ({_sym(spec, 'p')}, innovation) plus a part that grows with the "
            f"share who have already bought ({_sym(spec, 'q')}, imitation).",
            f"Sales at any time are {_sym(spec, 'm')} times the rate at which F grows.",
            "There is no randomness: the same parameters always give the same curve. The "
            "equation is integrated numerically to high accuracy up to the time limit you set.",
        ]
    if isinstance(rule, TemporalOdeRule):
        k, al, be, r = (_sym(spec, x) for x in ("K", "alpha", "beta", "r"))
        return [
            "Every person holds an opinion on a two-sided issue: a number whose sign is the side "
            "taken and whose size is the strength of conviction. At the start the opinions are "
            "spread evenly between −1 and 1.",
            "There are no lasting links. Time advances in short steps of length "
            f"{_sym(spec, 'dt')}. In each step every person becomes active with their own "
            "probability (their activity, fixed by the network) and an active person contacts a "
            "fixed number of others. After the step the contacts are forgotten.",
            f"Whom to contact is chosen by similarity: the chance of picking someone falls with "
            f"the difference d between the two opinions as d^−{be}. With {be} = 0 everyone is "
            "equally likely; the larger it is, the more people talk only to the like-minded.",
            f"A contact lets the active person influence the one contacted. With probability {r} "
            "the influence also goes the other way.",
            "During the step each opinion drifts back towards zero at a rate equal to its size, and "
            f"is pushed by every person currently influencing it by {k} × tanh({al} × their opinion): "
            "in the direction of that person's side, more strongly the more convinced they are, but "
            f"never by more than {k} per unit time. So two people on the same side strengthen each "
            "other and two on opposite sides pull each other back.",
            "The equations are integrated step by step (fourth-order Runge–Kutta) with the "
            "contacts held fixed within a step. Randomness enters only through who is active, "
            "whom they contact and which contacts are returned.",
        ]
    if isinstance(rule, PointProcessRule):
        return [
            "There is no network: the model produces a stream of events in time.",
            f"Events arrive at a rate with two parts: a constant background {_sym(spec, 'mu')}, "
            "and a contribution from every earlier event that starts at "
            f"{_sym(spec, 'kappa')} × {_sym(spec, 'theta')} and decays exponentially at rate "
            f"{_sym(spec, 'theta')}. Each event therefore triggers {_sym(spec, 'kappa')} further "
            "events on average while the population is far from used up.",
            f"The whole rate is multiplied by the share of the population {_sym(spec, 'population')} "
            "that has not yet produced an event, so it falls to zero as the population is exhausted.",
            "Event times are sampled exactly, one event at a time, not on a time grid.",
        ]
    if isinstance(rule, BranchingRule):
        return [
            "There is no network: the model follows the size of successive generations.",
            "Every individual of a generation independently has 0, 1, 2, ... offspring with the "
            f"probabilities given in {_sym(spec, rule.offspring)}; the offspring form the next generation.",
            "The run ends when a generation is empty (the line is extinct) or at the generation limit.",
        ]
    if isinstance(rule, LoadRule):
        return [
            "One unit of traffic travels between every pair of connected nodes along the "
            "shortest path between them (split equally if there are several). A node's load is "
            "the amount passing through it.",
            f"Each node can carry (1 + {_sym(spec, rule.tolerance)}) times the load it has in the intact network.",
            "The chosen node(s) are removed. Paths reroute, loads are recomputed, and every node "
            "now above its capacity fails and is removed, all at once.",
            "This repeats until no node is overloaded. The damage is measured by G: the size of "
            "the largest connected part afterwards divided by its size before.",
        ]
    if isinstance(rule, AssignmentRule):
        eps = _sym(spec, rule.increment)
        return [
            "The network has two kinds of node: persons (the first half of the nodes) and objects "
            "(the second half). A link says that a person may be given an object, and its weight "
            "is what the object is worth to that person. Every object has a price, 0 at the start, "
            "and nobody holds anything.",
            "In each round every person without an object looks at what each object it may have is "
            f"worth to it minus its current price, picks the best, and bids for it: the price at "
            f"which that object would be exactly as good for it as its second-best choice, plus {eps}.",
            "Every object that received bids goes to the highest bidder and its price becomes that "
            "bid. Whoever held it before is without an object again and will bid in the next round.",
            f"The run ends when every person holds an object. The total value is then within N × {eps} "
            f"of the best possible (N persons), and is the best possible if all values are whole "
            f"numbers and {eps} < 1/N.",
        ]
    if isinstance(rule, NetworkSolveRule):
        if rule.problem == "dc-power-flow":
            return [
                "Every node feeds power into the network (supply), draws power from it (demand) or "
                "does neither. Supply and demand must be equal in total.",
                "Every node has an angle. The power flowing along a line from one node to the other is "
                "the line's susceptance (the link weight; 1 if the network has no weights) times the "
                "difference of the two angles.",
                "The angles are found so that at every node the power leaving along its lines equals "
                "what the node feeds in. This is one system of linear equations for the whole "
                "network, solved once; there is no randomness and no time.",
                "This is the usual simplification of the full alternating-current equations: small "
                "angle differences, no losses on the lines, the same voltage magnitude everywhere.",
            ]
        return [
            f"Every link is a fuse with probability {_sym(spec, rule.occupation)} and an insulator "
            "otherwise. All fuses are alike: resistance 1, and a fuse burns out for good when the "
            "voltage across it exceeds 1.",
            "A voltage is applied between two sets of nodes, the positive and the negative bar. The "
            "voltages of all other nodes follow from the rule that the currents into every node "
            "sum to zero; they are solved for the whole network at once.",
            "The fuse with the largest voltage across it (the hottest) is found, and the applied "
            "voltage that would just burn it is recorded, divided by the number of links between "
            "the bars. That fuse is removed and the voltages are solved again.",
            "This repeats, one fuse at a time, until no conducting path joins the two bars.",
        ]
    if isinstance(rule, ClearingRule):
        return _how_clearing(spec, rule)
    if isinstance(rule, QueueRule):
        return _how_queue(spec, rule)
    if isinstance(rule, SandpileRule):
        k, m = _sym(spec, rule.threshold), _sym(spec, rule.initial_excess)
        return [
            "Every site of a square grid holds a whole number. A site is stable while its number "
            f"is at most the critical value {k}.",
            f"A site above {k} topples: it loses 4 and each of its neighbours gains 1. At the edge "
            "of the grid the units that have no neighbour to go to are lost.",
            "All sites that are above the critical value topple together, once per round. The "
            "gains can push neighbours over, so toppling can spread.",
            f"Before the run, a grid is filled with random numbers from {k}+1 to {k}+{m} and left "
            "to topple until every site is stable. This is done once for each of a fixed set of "
            "grids, which depend only on the parameters.",
            "The run takes a copy of one of these grids, adds 1 at a single site and lets the "
            "grid topple until it is stable again. If that site was below the critical value "
            "nothing happens.",
        ]
    if isinstance(rule, DirectedPercolationRule):
        what = "arrow (link with a direction)" if rule.element == "bond" else "node"
        step = ("an open arrow leads to it from an active node" if rule.element == "bond"
                else "it is open and an arrow leads to it from an active node")
        return [
            f"The network is directed. Every {what} is open with probability "
            f"{_sym(spec, rule.occupation)}, independently, and closed otherwise. This is fixed "
            "for the whole run.",
            "The run starts with the chosen nodes active" + (
                "." if rule.element == "bond" else ", whether they are open or not."),
            f"In each time step a node that has not been reached before becomes active if {step}. "
            "The nodes that were active are then no longer active, but stay wet.",
            "The run ends when no node is active. The wet nodes are those that can be reached "
            "from the start along open arrows.",
            "On the directed lattice every row is one time step, and a site can only be "
            "activated from the row before it.",
        ]
    if isinstance(rule, InvasionRule):
        what = "node" if rule.element == "site" else "link"
        take = ("the defender node next to it that has the smallest number"
                if rule.element == "site" else
                "the link with the smallest number among those that lead from it to a defender "
                "node, and with it that node")
        return [
            f"Every {what} gets a random number between 0 and 1 at the start of the run: its "
            "resistance.",
            "The chosen starting nodes belong to the invader, all others to the defender.",
            f"In each step the invader takes {take}. Only one node is taken per step, however "
            "large its number is.",
            "The sink nodes are where the displaced defender leaves. Breakthrough is the step "
            "at which the invader first takes a sink node.",
            "With trapping, defender nodes that are no longer joined to an untaken sink node "
            "through other defender nodes are trapped and cannot be taken any more.",
            "The run ends at breakthrough, or (if chosen) when nothing more can be taken.",
        ]
    assert isinstance(rule, StructuralRule)
    if rule.process == "leaf-removal":
        return ["A leaf is a node with exactly one neighbour. As long as there is a leaf, one is "
                "removed together with its neighbour and all links of that neighbour.",
                "That can turn other nodes into leaves, or leave them without neighbours.",
                "When no leaf is left, the nodes without neighbours are dropped. What remains is "
                "the core. It does not depend on the order in which leaves were taken.",
                "There is no randomness and no parameter: the network decides everything. Each "
                "stage shown goes once through the leaves present at its start."]
    q = _sym(spec, rule.occupation)
    if rule.process == "site-percolation":
        return [f"Every node is kept with probability {q}, independently, and removed otherwise.",
                "What is left falls into connected pieces. The run reports the largest one."]
    if rule.process == "bond-percolation":
        return [f"Every link is kept with probability {q}, independently, and removed otherwise. "
                "All nodes stay.",
                "What is left falls into connected pieces. The run reports the largest one."]
    if rule.process == "k-core":
        return [f"First every node is kept with probability {q} (1 means no damage).",
                f"Then every node with fewer than {_sym(spec, rule.k)} remaining neighbours is "
                "removed. Removing nodes lowers the count for others, so this is repeated until "
                "every remaining node has enough neighbours.",
                "What remains is the k-core. It can be empty."]
    return [
        "There are two networks, A and B, on the same set of nodes. A node works only if it "
        "is connected in both.",
        f"A fraction 1 − {q} of the nodes is removed at the start.",
        "The remaining nodes fall into clusters in network A. Links of B that join different "
        "A-clusters are cut. That splits B's clusters, so links of A that join different "
        "B-clusters are cut, and so on in turn.",
        "The run ends when nothing splits any more. The largest cluster left is connected in "
        "both networks; the run reports its size.",
    ]


def _how_imitation(spec: ModelSpec, rule: ImitationRule) -> list[str]:
    """Sentences for imitation rules (voter-type models)."""
    lose, win = rule.states
    out = [f"Every node holds one of two opinions: {lose} or {win}."]
    if rule.panel is None:
        consult = ("it picks one of its neighbours at random and takes that neighbour's opinion "
                   "(nothing changes if they already agree)")
    else:
        q = _sym(spec, rule.panel)
        split = (f"if they disagree among themselves it changes its opinion with probability "
                 f"{_sym(spec, rule.flip_on_split)}" if rule.flip_on_split else
                 "if they disagree among themselves it keeps its opinion")
        consult = (f"it asks {q} of its neighbours, drawn at random (the same neighbour can be drawn "
                   f"more than once): if they all hold the same opinion it takes that opinion; {split}")
    if rule.clock == "random-sequential":
        out.append(f"One node at a time, chosen at random, is updated: {consult}.")
        out.append("As many updates as there are nodes make one unit of time, so on average every "
                   "node is updated once per unit of time.")
    else:
        rate = f"rate {_sym(spec, rule.copy_rate)}" if rule.copy_rate else "rate 1"
        out.append(f"Each node, at {rate} and independently of the others, does the following: {consult}.")
        if rule.noise:
            out.append(f"Each node also changes to the other opinion at rate {_sym(spec, rule.noise)}, "
                       "whatever its neighbours think.")
        if rule.bias_rate:
            out.append(f"The nodes listed as {rule.biased_nodes} take part like everyone else and can be "
                       f"talked into {lose}; but while one of them holds {lose} it switches back to {win} "
                       f"at rate {_sym(spec, rule.bias_rate)}, whatever its neighbours think.")
        out.append("Time is continuous. A rate r means the waiting time is random with mean 1/r "
                   "(exponentially distributed), so changes happen one at a time, in random order.")
    if rule.panel is not None:
        out.append("With a number of neighbours that is not whole, the probability of changing is "
                   "given by the same formula as for whole numbers: x^q + ε(1 − x^q − (1 − x)^q), "
                   "where x is the share of the node's neighbours that disagree with it.")
    end = ("no link joins two nodes of different opinion" if not rule.bias_rate else
           f"everyone holds {win} (or nobody disagrees and no listed node holds {lose})")
    if rule.noise:
        out.append(f"The run starts with the chosen nodes at {win} and all others at {lose}. With "
                   f"spontaneous changes there is no end state (unless {_sym(spec, rule.noise)} is 0): "
                   "the run ends at the time limit.")
    else:
        out.append(f"The run starts with the chosen nodes at {win} and all others at {lose}. It ends "
                   f"when {end}, since nothing can change after that, or at a limit.")
    return out


def _how_agents(spec: ModelSpec, rule: AgentRule) -> list[str]:
    """Steps of the agent models (engine E12), one branch per rule function."""
    if rule.model == "vicsek":
        eta, v, r, box = (_sym(spec, k) for k in ("eta", "v", "r", "L"))
        return [
            f"There is no network. The particles (as many as you ask for) start at random places in a "
            f"square of side {box}, each heading in a random direction. The square has no walls: a "
            "particle that leaves on one side comes back in on the opposite side.",
            f"Every time step, each particle looks at all particles within distance {r} of it, itself "
            "included, and finds their average heading: it adds up their directions as arrows of equal "
            "length and takes the direction of the total.",
            f"Its new heading is that average plus a random error, drawn evenly between -{eta}/2 and "
            f"+{eta}/2. With {eta} = 0 there is no error; with {eta} = 2π the new heading is completely random.",
            f"All particles do this at the same moment, and each moves a distance {v} along the heading "
            "it had before the update. The speed never changes, only the direction.",
            "The run reports the order parameter: the length of the average of all heading arrows. It is 1 "
            "when every particle moves the same way and close to 0 when directions are scattered. The model "
            "has no end state, so the run stops at the step limit.",
        ]
    if rule.model == "deffuant-weisbuch":
        eps, mu = _sym(spec, "epsilon"), _sym(spec, "mu")
        return [
            "Each agent holds an opinion, a number. By default the opinions start as random numbers "
            "between 0 and 1.",
            "One meeting: two agents are picked at random. Without a network any two agents can meet; on a "
            "network the two ends of a randomly picked link meet, so only linked agents ever talk.",
            f"If their opinions differ by less than {eps}, each moves towards the other by the fraction {mu} "
            f"of the difference (with {mu} = 0.5 both take the midpoint). Otherwise nothing happens.",
            "A meeting never changes the average of the two opinions, so the average opinion of the whole "
            "population stays where it started.",
            "One step of the run is as many meetings as there are agents; the time shown is the number of "
            "meetings.",
            f"The run ends when no pair that can meet has opinions that still differ (by more than a "
            f"billionth) and are less than {eps} apart, or at the step limit.",
        ]
    if rule.model == "naming-game":
        return [
            "There is no network: every agent can talk to every other. The agents want a common word for one "
            "object. Each keeps an inventory of words; all inventories start empty.",
            "One game: a speaker and a hearer are picked at random. The speaker says one of the words in its "
            "inventory, each equally likely; if its inventory is empty it invents a new word.",
            "If the hearer has that word in its inventory the game is a success: both throw away all their "
            "other words and keep only this one.",
            "If the hearer does not have the word the game is a failure: the hearer adds the word to its inventory.",
            "One step of the run is as many games as there are agents; the time shown is the number of games.",
            "The run ends at the game after which every agent holds the same single word.",
        ]
    if rule.model == "minority-game":
        mem, bag = _sym(spec, "M"), _sym(spec, "S")
        return [
            "There is no network. An odd number of players (as many as you ask for) each choose side A or "
            "side B, every round, all at the same moment. The side chosen by fewer players wins the round.",
            f"The only thing players know is which side won each of the last {mem} rounds. A strategy is a "
            f"fixed table that names a side for every possible record of the last {mem} rounds. Each player "
            f"is dealt {bag} strategies at random at the start and keeps them for the whole run.",
            "After every round each strategy that named the winning side gets a point, whether it was used "
            "or not. A player plays the strategy with the most points; it keeps the one in use until another "
            "has strictly more points (among several best ones it picks at random).",
            "A player on the winning side wins the round. Since the winners are the minority, at most just "
            "under half of the players can win a round.",
            "The run starts with a random strategy for each player and a random record of past rounds. The "
            "game has no end state, so the run stops at the step limit; one step is one round.",
        ]
    if rule.model == "coda":
        alpha = _sym(spec, "alpha")
        steps = [
            "Each agent privately holds a degree of belief that option A is better than option B, kept as "
            "log-odds: 0 means undecided, large positive values near-certainty for A, large negative ones "
            "for B. Others see only its choice: A if the log-odds are 0 or more, B otherwise.",
            f"An agent that sees a choice treats it as evidence: with probability {alpha} a person picks "
            f"the better option. By Bayes' rule each observation shifts the log-odds by the fixed amount "
            f"ν = ln({alpha}/(1 − {alpha})), up after seeing A and down after seeing B.",
        ]
        steps += [
            "With voter interactions one random agent observes one random neighbour and shifts its own "
            "log-odds. With Sznajd interactions a random agent and one of its neighbours are compared; if "
            "they make the same choice, all their other neighbours shift towards that choice, and if "
            "they differ nothing happens.",
            "An agent changes its visible choice only when its log-odds cross 0. An agent surrounded by "
            "others who agree with it keeps moving away from 0 and becomes ever harder to turn.",
            "The run starts with beliefs just either side of undecided (probabilities between 0.4 and 0.49 "
            "or between 0.51 and 0.6, as in the source). One step of the run is as many draws as there are "
            "agents; the time shown is the number of draws. There is no end state: the run stops at the "
            "step limit.",
        ]
        return steps
    if rule.model == "kinetic-exchange":
        neg, absent = _sym(spec, "p"), _sym(spec, "q")
        return [
            "There is no network: any two agents can meet. Each agent holds an opinion between −1 and 1 "
            "(−1 fully against, 0 indifferent, 1 fully in favour).",
            f"One meeting: two agents are picked at random and a factor μ is drawn for the meeting. With "
            f"probability {neg} it is negative, otherwise positive (with discrete factors it is −1 or +1, "
            f"or 0 with probability {absent}; with continuous factors its size is a random number between "
            "0 and 1).",
            "Each of the two adds μ times the other's opinion to its own, both using the opinions from "
            "before the meeting. An opinion that would leave the range is set to −1 or 1.",
            "A positive factor pulls the two towards the same side and a negative one pushes them to "
            "opposite sides. An indifferent agent (opinion 0) does not move anyone.",
            "One step of the run is as many meetings as there are agents; the time shown is the number of "
            "meetings. The run reports the order parameter, the size of the average opinion: near 0 when "
            "the two sides balance, near 1 when almost everyone is at the same extreme. It ends at the "
            "step limit (earlier only if nothing can change any more).",
        ]
    eps = _sym(spec, "epsilon")
    return [
        "There is no network: every agent can hear every other. Each agent holds an opinion, a number. "
        "By default the opinions start as random numbers between 0 and 1.",
        f"Every period, each agent looks for all agents whose opinion differs from its own by at most "
        f"{eps} (itself included) and adopts the plain average of those opinions. Opinions further away "
        "are ignored completely.",
        "All agents do this at the same moment, using the opinions of the period before.",
        f"Once two neighbouring opinions are more than {eps} apart they can never influence each other "
        "again, so the population can break into groups. Within a group opinions merge into one value.",
        "The run ends when no opinion changes any more, which always happens after a finite number of periods.",
    ]


def _how_clearing(spec: ModelSpec, rule: ClearingRule) -> list[str]:
    """Sentences for the rules of engine E11."""
    owes = ("The network records who owes what: a link from u to v with weight w means that u "
            "owes v the amount w. A link without a weight is a debt of 1; a link without a "
            "direction is a pair of equal debts, one each way.")
    if rule.process == "payments":
        e = _sym(spec, rule.external)
        costly = rule.recovery_external is not None
        if costly:
            a, b = _sym(spec, rule.recovery_external), _sym(spec, rule.recovery_interbank)
            pays = (f"A node that cannot pay everything is in default. It recovers only a share {a} of "
                    f"its outside assets and a share {b} of what it receives from other nodes, and "
                    "pays out all of that; the rest is lost.")
        else:
            pays = ("A node that cannot pay everything is in default and pays out all it has: its "
                    "outside cash plus what it receives. Nothing is lost on the way.")
        return [
            owes,
            f"Each node also has {e}, money from outside the network. What a node has is {e} plus "
            "what the other nodes actually pay it.",
            "A node that has at least as much as it owes pays in full. " + pays + " A node in default "
            "pays its creditors in proportion to what it owes each of them.",
            "What one node can pay depends on what it receives, so the payments have to be found "
            "together. The run starts by assuming that everybody pays in full. In each round it marks "
            "the nodes that could not pay if the others paid as in the round before, then recomputes "
            "what all the marked nodes pay, assuming every other node pays in full (one set of linear "
            "equations).",
            "The run ends in the first round that marks no new node. The payments are then consistent: "
            "every node pays the smaller of what it owes and what it"
            + (" recovers." if costly else " has.") + " A node marked in a later round failed only "
            "because others failed first.",
            "There is no randomness.",
        ]
    eq, psi = _sym(spec, rule.equity), _sym(spec, rule.shock)
    return [
        owes + " The node that is owed the money (the lender) is the one exposed to a loss.",
        f"Every node has a level of distress between 0 (none) and 1 (default), and a capital buffer {eq}.",
        f"The starting nodes are given distress {psi}; all others start at 0.",
        "In each round, every node that became distressed in the round before passes distress to "
        "each of its lenders: its own distress multiplied by the amount it owes that lender divided "
        f"by the lender's {eq} (the multiplier is at most 1). A lender's distress is the sum of what "
        "it has received, capped at 1.",
        "A node passes distress on only once, in the round after it first became distressed; after "
        "that it is inactive. It can still receive distress later, but does not pass that on. This "
        "stops losses from being counted again and again around a loop.",
        "The run ends when no node became newly distressed. DebtRank is the distress of all nodes "
        "at the end, each weighted by its economic value, minus the same sum at the start: the "
        "share of the system's value affected beyond the initial shock.",
        "There is no randomness once the starting nodes are chosen.",
    ]


def _how_queue(spec: ModelSpec, rule: QueueRule) -> list[str]:
    """Sentences for the rules of engine E9."""
    if rule.process == "supermarket":
        n, lam, d = (_sym(spec, x) for x in ("servers", "arrival_rate", "choices"))
        return [
            f"There is no network: there are {n} servers, each with its own queue, and every "
            "customer can go to any of them. The run starts with all queues empty.",
            f"Customers arrive at random moments, on average {lam} × {n} per unit of time "
            "(a Poisson stream).",
            f"Each arriving customer picks {d} servers at random and joins the one with the fewest "
            "customers (the first one picked, if several are equally short). The parameter "
            "'sampling' says whether the same server may be picked twice.",
            "Each server serves its customers in order of arrival. A service takes a random time "
            "with mean 1 (exponentially distributed), which fixes the unit of time.",
            "Arrivals and departures are simulated one by one at their exact times, not on a time "
            "grid, and the time every customer spends in the system (waiting plus service) is "
            "measured directly.",
            "The run lasts until the time limit you set. Customers who arrive during the warm-up "
            "are left out of the averages.",
        ]
    length, p = _sym(spec, "list_length"), _sym(spec, "p")
    return [
        f"There is no network: the model follows one to-do list that always holds {length} tasks. "
        "Every task has a priority, a random number between 0 and 1.",
        f"At each time step one task is executed. With probability {p} it is the task with the "
        f"highest priority; otherwise (probability 1 − {p}) it is a task picked at random from "
        "the whole list.",
        "The executed task leaves the list and a new task with a fresh random priority takes its place.",
        "A task's waiting time is the number of steps from the step it was added to the step it "
        "is executed; the shortest possible wait is 1. Tasks still on the list at the end of the "
        "run are not counted.",
        "The run lasts for the number of time steps you set as the time limit.",
    ]


def _phase4_hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if spec.id == "PM-064":
        eta = float(p["eta"])
        if eta == 0.0:
            out.append("With no noise, particles that can see each other end up moving the same way: the "
                       "order parameter rises towards 1 (groups that never meet can keep different directions).")
        elif eta >= 2 * np.pi:
            out.append("At η = 2π every new heading is completely random, so nothing is passed on between "
                       "particles. The order parameter stays near 1/√N (root mean square exactly 1/√N), "
                       "which is what N unrelated directions give.")
    if spec.id == "PM-049":
        eps = float(p["epsilon"])
        out.append(f"Agents whose opinions are more than ε = {eps:.3g} apart ignore each other. In the "
                   "source's example runs with 625 agents and random start opinions between 0 and 1, "
                   "38 different opinions survive at ε = 0.01, two camps at ε = 0.15 and a single "
                   "shared opinion at ε = 0.25.")
    if spec.id == "PM-048":
        eps = float(p["epsilon"])
        if eps <= 0:
            pass  # refused by the parameter check; nothing to say
        elif getattr(graph, "kind", "none") == "none":
            out.append(f"With opinions starting evenly between 0 and 1, the source's rough estimate of the "
                       f"largest number of opinion peaks is 1/(2ε) = {analytic.deffuant_peak_estimate(eps):.2g}. "
                       "In its runs with 1000 agents one peak was left for ε from about 0.3 upwards and two "
                       "for ε between about 0.2 and 0.25, small groups near 0 and 1 not counted.")
        else:
            out.append("On a network only linked agents meet. On the source's square lattice most agents "
                       "agree on one opinion near the middle when ε is above about 0.3, with a few isolated "
                       "agents left near 0 or 1; for smaller ε patches with different opinions persist.")
    if spec.id == "PM-111":
        out.append("The number of words in use first grows, peaks and then collapses to a single word. In "
                   "the source the time of the peak and its height both grow as N^1.5 with the number of "
                   "agents N; on average N/2 different words are invented.")
    if spec.id == "PM-116":
        out.append("If every player tossed a coin, the number on side A would vary around half the players "
                   "with variance N/4. In the source's runs with 1001 players the swings are much wider than "
                   "that with a memory of 6 rounds and shrink as the memory grows to 8 and 10; with more "
                   "strategies per player the average success rate falls (from about 0.46 with 2 strategies "
                   "to about 0.39 with 9, memory 5).")
    if spec.id == "PM-173":
        try:
            nu = analytic.coda_log_odds_step(float(p["alpha"]))
        except (ValueError, ZeroDivisionError):
            nu = None  # refused by the parameter check; nothing to say
        if nu is not None and nu != 0.0:
            out.append(f"Each observation moves the log-odds by ν = {nu:.4g}. The source's starting beliefs lie "
                       f"within ±0.405 of undecided, so {'one observation' if abs(nu) > 0.405 else 'a few observations'} "
                       "can turn any agent at the start. On the source's 50 × 50 lattice domains of agreeing "
                       "agents form quickly; inside a domain every observation adds a step, and after 800 "
                       "updates per agent most agents are hundreds of steps from changing their choice.")
    if spec.id == "PM-176":
        neg, absent = float(p["p"]), float(p["q"])
        if p["interaction"] == "discrete" and neg + absent <= 1.0:
            pc = analytic.kinetic_exchange_critical_p(absent)
            if neg < pc:
                text = (f"p = {neg:.3g} is below the critical value p_c = (1 − q)/4 = {pc:.3g}: with very many "
                        f"agents a majority opinion forms and the share of indifferent agents settles at "
                        f"p/(1 − p − q) = {analytic.kinetic_exchange_neutral_share(neg, absent):.3g}.")
                if absent == 0.0:
                    text += (" The order parameter settles at √(1 − 4p)/(1 − p) = "
                             f"{analytic.kinetic_exchange_order_parameter(neg):.3g}.")
            else:
                text = (f"p = {neg:.3g} is at or above the critical value p_c = (1 − q)/4 = {pc:.3g}: with very "
                        "many agents no majority opinion survives; a third of the agents end at each of "
                        "−1, 0 and 1 and the order parameter falls towards 0 (in a finite population it "
                        "stays of the order 1/√N).")
            out.append(text + " Exact results of the source for discrete factors and infinitely many agents.")
        elif p["interaction"] == "continuous":
            out.append("For continuous factors the source finds the transition by simulation at "
                       "p_c = 0.3404 ± 0.0002: below it a majority opinion forms, above it none does. "
                       f"Here p = {neg:.3g}.")
    if spec.id == "PM-106" and getattr(graph, "kind", "none") == "static":
        out.append("With the main rule and each opinion on half of the nodes at random, the source reports "
                   "everyone A in a quarter of the runs, everyone B in a quarter and a stalemate (neighbours "
                   "disagreeing all along the chain) in half. With a share c of opinion B at the start, "
                   "everyone ends B in roughly c² of the runs.")
    if spec.id == "PM-283":
        lam, d = float(p["arrival_rate"]), int(p["choices"])
        one = analytic.supermarket_expected_time(lam, 1)
        if d == 1:
            out.append(f"With one choice every server is an independent queue and a customer spends "
                       f"1/(1 − λ) = {one:.4g} time units in the system on average, in the long run.")
        else:
            td = analytic.supermarket_expected_time(lam, d)
            out.append(f"With very many servers a customer spends {td:.4g} time units in the system "
                       f"on average in the long run (the limit of infinitely many servers; a finite "
                       f"system is somewhat slower, more so close to λ = 1). With one choice it "
                       f"would be 1/(1 − λ) = {one:.4g}.")
    if spec.id == "PM-214":
        length, prob = int(p["list_length"]), float(p["p"])
        if prob == 0.0:
            out.append(f"With p = 0 every task is equally likely to be executed at each step, so waits "
                       f"follow a geometric distribution with mean {length} (the list length).")
        elif prob > 0.99:
            out.append("With p this close to 1 most tasks are executed one step after they arrive, and "
                       "the few that are not wait very long: the number of tasks with a wait between "
                       "τ and 2τ is roughly the same for every τ well above the list length (a "
                       "waiting-time distribution falling off as 1/τ).")
    kind = getattr(graph, "kind", "none")
    if spec.id == "PM-243" and kind == "static" and not graph.directed and graph.n_edges:
        theory = analytic.core_percolation(graph)
        mean = 2 * graph.n_edges / graph.n_nodes
        out.append(f"A random network with the same degrees as this one (mean degree {mean:.3g}, no "
                   "degree correlations, very many nodes) has "
                   + (f"a core of {100 * theory['n_core']:.3g}% of its nodes"
                      if theory["n_core"] > 1e-6 else "no core")
                   + ". For random graphs with Poisson degrees the core appears at mean degree "
                   "e ≈ 2.718. A real network can differ from this estimate.")
    if (spec.id == "PM-075" and kind == "static" and graph.spec is not None
            and graph.spec.generator == "directed_lattice"):
        pv = float(p["p"])
        pcs = analytic.directed_percolation_critical_points()
        out.append(f"On this lattice the critical probability is about {pcs['bond']:.4f} for open "
                   f"arrows (the main version) and {pcs['site']:.4f} for open nodes (variant 'site'); "
                   f"p = {pv:.4g}. Below the critical value every cluster dies out; above it a "
                   "cluster started from one node survives for ever with a probability greater "
                   "than zero.")
    if spec.id in {"PM-073", "PM-074"} and kind == "static":
        k1, k2 = metrics.degree_moments(graph)
        if k2 > k1:
            qc = analytic.bond_percolation_threshold(graph)
            q = float(p["occupation"])
            out.append(f"q = {q:.3g} is {'above' if q > qc else 'below'} the percolation threshold "
                       f"{qc:.3g} = 1/G₁′(1) (estimate for random networks without short loops or "
                       f"degree correlations): {'a giant component is expected' if q > qc else 'only small pieces are expected'}.")
    if spec.id == "PM-080" and kind == "multilayer":
        ka, kb = (2 * g.n_edges / g.n_nodes for g in graph.layers[:2])
        if abs(ka - kb) <= 0.05 * max(ka, kb) and ka > 0:
            pc = analytic.mutual_percolation_er_threshold((ka + kb) / 2)
            pv = float(p["p"])
            if pc >= 1:
                out.append(f"With mean degree {ka:.2f} the two networks cannot support each other "
                           "even with no nodes removed, if they are random graphs (p_c = 2.4554/⟨k⟩ > 1).")
            else:
                out.append(f"p = {pv:.3g} is {'above' if pv > pc else 'below'} the collapse threshold "
                           f"p_c = 2.4554/⟨k⟩ = {pc:.3g}, which holds for two random (Erdős–Rényi) "
                           "networks of equal mean degree. Below it the system fragments completely; "
                           "the change at the threshold is abrupt.")
    if spec.id == "PM-112" and kind == "adaptive":
        k, al, r = float(p["K"]), float(p["alpha"]), float(p["r"])
        if k > 0:
            ac = analytic.radicalization_alpha_c(k, graph.m, r, float(graph.activity.mean()))
            rate = analytic.radicalization_rate_from_activities(k, 1.0, graph.m, r, graph.activity) + 1.0
            out.append(f"The source's estimate of the controversialness above which opinions stop "
                       f"dying out is α_c = 1/((1+r) K m ⟨a⟩) = {ac:.3g}. It treats everyone as equally "
                       "active and ignores homophily.")
            if rate > 0:
                own = 1.0 / rate
                side = "above" if al > own else "below"
                out.append(f"Keeping each node's own activity (our calculation from the same time-averaged "
                           f"network, without homophily and for very short time steps) the value is {own:.3g}; "
                           f"α = {al:.3g} is {side} it: "
                           + ("opinions are expected to grow away from zero."
                              if al > own else "all opinions are expected to decay to zero."))
    if spec.id == "PM-107" and kind == "higher-order" and graph.is_partition() and graph.sizes.max() > 1:
        shares = graph.size_shares()
        pf = analytic.majority_rule_faith_point(shares)
        base = "for a very large population (Galam 2002, Eq. 4, with this network's group sizes)"
        if pf >= 1:
            out.append("With these group sizes any support short of everyone ends with everyone "
                       f"against, {base}.")
        else:
            up = ("grows until everyone is in favour"
                  if analytic.majority_rule_unanimity_is_stable(shares)
                  else "grows but stalls just short of everyone, because pairs and single seats dominate")
            out.append(f"The tipping point is {100 * pf:.1f}% in favour at the start, {base}: below it "
                       f"support collapses to nobody, above it support {up}. In a population of "
                       f"{graph.n_nodes:,} chance can decide runs that start close to the tipping point.")
    if spec.id == "PM-109" and kind == "static" and float(p["copy_rate"]) > 0:
        ratio = float(p["noise_rate"]) * graph.n_nodes / float(p["copy_rate"])
        if ratio > 0:
            side = ("above 1: both opinions are expected to coexist, each held by about half of the nodes"
                    if ratio > 1 else
                    "below 1: the population is expected to sit near one consensus or the other, "
                    "with occasional switches" if ratio < 1 else "exactly 1, the transition point")
            out.append(f"With all-to-all interaction the behaviour changes where ε × N / h = 1 "
                       f"(Starnini et al. 2025, Eq. 18). Here it is {ratio:.3g}, {side}. This is a "
                       "finite-size effect, and on networks whose nodes differ in degree the point shifts.")
    if spec.id == "PM-105" and float(p["q"]) != 1.0:
        e1, e2 = analytic.q_voter_transition_points(float(p["q"]))
        lo, hi = min(e1, e2), max(e1, e2)
        eps = float(p["epsilon"])
        if float(p["q"]) > 1:
            where = ("above both: disorder, no lasting agreement" if eps > hi else
                     "below both: the network orders into agreement quickly" if eps < lo else
                     "between them")
            out.append(f"On a fully connected network (mean field; Castellano et al. 2009, Eqs. 22-23) "
                       f"the state with both opinions balanced changes stability at ε = {e1:.3g} and "
                       f"full agreement at ε = {e2:.3g}. ε = {eps:.3g} is {where}. On lattices the paper "
                       "finds a single transition instead, at ε = 1/4 for q = 4 in two dimensions.")
    if spec.id == "PM-105" and float(p["q"]) == 1.0:
        out.append("With q = 1 this is the voter model: ε plays no role.")
    if spec.id == "PM-174" and kind == "static":
        out.append("On a finite connected network every run ends with everyone at +1; the paper's "
                   "results are for an infinite lattice, where in three or more dimensions the "
                   "zealot's influence stays local.")
    if spec.id == "PM-296" and kind == "static" and graph.n_nodes % 2 == 0:
        n_persons = graph.n_nodes // 2
        bound = analytic.auction_value_bound(n_persons, float(p["epsilon"]))
        whole = graph.weights is None or bool(np.all(graph.weights == np.round(graph.weights)))
        if whole and bound < 1:
            out.append(f"ε = {float(p['epsilon']):.3g} is below 1/N = {1 / n_persons:.3g} and all values are "
                       "whole numbers: the assignment found is the best one (Bertsekas 1988, Proposition 1).")
        else:
            out.append(f"The total value found is within N × ε = {bound:.3g} of the best possible "
                       "(Bertsekas 1988, Proposition 1)"
                       + (f"; choose ε below 1/N = {1 / n_persons:.3g} to get the best one." if whole
                          else "."))
    if spec.id in {"PM-088", "PM-134"} and kind == "static":
        need = analytic.minimum_outside_assets(graph)
        have = np.asarray(p["external_assets"], float)
        if have.ndim == 0 or have.shape == need.shape:
            short = int(np.count_nonzero(have < need))
            out.append(f"{short} of {graph.n_nodes} nodes could not pay what they owe even if every "
                       "other node paid in full (their outside assets are below what they owe minus "
                       "what they are owed)"
                       + (": nobody defaults." if short == 0 else "; they default in the first round "
                          "and may bring others down."))
    if spec.id == "PM-086":
        tau = analytic.btw_reported_exponents()["size"]
        out.append("There is no threshold to tune: the prepared grid is already in the state where "
                   "avalanches of all sizes occur, limited only by the size of the grid. Its authors "
                   f"measured a size distribution falling roughly as size^-{tau} on a 50 by 50 grid "
                   "(a slope read from a plot, not an exact law).")
    if spec.id == "PM-082":
        t = np.asarray(p["offspring"], float)
        mean = float(np.arange(t.size) @ t)
        ext = analytic.galton_watson_ultimate_extinction(t)
        out.append(f"The mean number of offspring is {mean:.3g}. A line started by one individual "
                   f"eventually dies out with probability {ext:.3g}"
                   + (" (certain, because the mean is at most 1)." if mean <= 1 else "."))
    if spec.id == "PM-024" and float(p["q"]) > float(p["p"]) > 0:
        ts, ss = analytic.bass_peak(float(p["p"]), float(p["q"]), float(p["m"]))
        out.append(f"Sales peak at time T* = ln(q/p)/(p+q) = {ts:.3g} with size m(p+q)²/4q = {ss:.4g}.")
    if spec.id == "PM-024" and float(p["q"]) <= float(p["p"]):
        out.append("With q ≤ p sales are highest at the start and fall from then on.")
    if spec.id == "PM-094":
        alpha, cross, beta = float(p["alpha"]), float(p["alpha_cross"]), float(p["beta"])
        if kind == "static" and graph.n_edges <= 5_000_000:
            n = analytic.hawkes_network_branching_ratio(graph, alpha, cross, beta)
            what = (f"The largest eigenvalue of the matrix (α + α× × links)/β is {n:.3g}: it plays "
                    "the role the branching ratio α/β plays for one stream (our extension of the "
                    "source's one-stream argument).")
        else:
            n = analytic.hawkes_branching_ratio(alpha, beta)
            what = f"Each event triggers n = α/β = {n:.3g} further events directly on average."
        if n < 1:
            what += " That is below 1, so the event rate settles down"
            if np.isscalar(p["lam"]) and (kind != "static" or cross == 0):
                rate = analytic.hawkes_stationary_rate(float(p["lam"]), alpha, beta)  # type: ignore[arg-type]
                what += (f" to λ/(1 − n) = {rate:.3g} per stream, and a share n of all events "
                         "is triggered by earlier events")
            what += "."
        else:
            what += (" That is 1 or more, so the event rate grows without bound: keep the time "
                     "limit short.")
        out.append(what)
    if spec.id == "PM-058" and kind == "static" and p["frequencies"] != "given" \
            and float(p["frequency_width"]) > 0 and graph.n_edges > 0:
        dist, width = str(p["frequencies"]), float(p["frequency_width"])
        n_nodes = graph.n_nodes
        scale = {"none": 1.0, "size": 1.0 / n_nodes,
                 "mean-degree": n_nodes / (2.0 * graph.n_edges)}[str(p["normalisation"])]
        k = float(p["coupling"]) * scale
        if graph.weights is None and graph.n_edges == n_nodes * (n_nodes - 1) // 2:
            kc = analytic.kuramoto_critical_coupling(dist, width) / n_nodes
            out.append(f"Every pair of nodes is linked. Coupling per link {k:.3g} is "
                       f"{'above' if k > kc else 'at or below'} the critical value 2/(π g(0) N) = {kc:.3g} "
                       "(exact for very many oscillators): "
                       + ("partial synchronisation is expected." if k > kc
                          else "the oscillators are expected to stay out of step."))
        elif graph.n_edges <= 5_000_000:
            est = analytic.kuramoto_network_critical_coupling(graph, dist, width)
            lo, hi = sorted(est.values())
            side = "above both" if k > hi else "below both" if k < lo else "between the"
            out.append(f"Coupling per link {k:.3g} is {side} estimates of the critical coupling: "
                       f"{est['eigenvalue']:.3g} (2/(π g(0)) divided by the largest adjacency "
                       f"eigenvalue) and {est['mean-field']:.3g} (2/(π g(0)) × ⟨k⟩/⟨k²⟩). Both are "
                       "approximations for well-connected networks without communities.")
    if spec.id == "PM-117" and kind == "static":
        n_nodes = graph.n_nodes
        power = np.broadcast_to(np.asarray(p["power"], float), (n_nodes,))
        damping = np.broadcast_to(np.asarray(p["damping"], float), (n_nodes,))
        if float(damping.sum()) > 0:
            v = analytic.swing_synchronous_frequency(power, damping)
            out.append("If the grid is in step, all machines turn at the velocity (total power) / "
                       f"(total damping) = {v:.3g} relative to the standard frequency"
                       + (": supply and demand balance." if abs(v) < 1e-12 else "."))
        need = power - damping * (float(power.sum()) / float(damping.sum())) if float(damping.sum()) > 0 else power
        capacity = float(p["coupling"]) * np.asarray(graph.to_scipy().sum(axis=1)).ravel()
        short = int(np.sum(np.abs(need) > capacity * (1 + 1e-12)))
        if short:
            out.append(f"{short} node(s) need more power than all their lines together can carry "
                       "(|P| above K times the total line weight): the grid cannot be in step.")
        else:
            out.append("No node needs more power than its lines can carry. That is necessary for "
                       "the grid to be in step, but not sufficient.")
    if spec.id == "PM-053":
        flat = np.asarray(p["payoff"], float)
        size = math.isqrt(flat.size)
        if size * size == flat.size and size >= 2:
            eq = analytic.replicator_interior_equilibrium(flat)
            if eq is None:
                out.append("There is no single mix with all strategies present at which they all "
                           "earn the same: at least one strategy is expected to die out, or there "
                           "is a whole family of such mixes.")
            else:
                worst = float(analytic.replicator_stability_eigenvalues(flat, eq).real.max())
                mix = ", ".join(f"{x:.3g}" for x in eq)
                text = f"With all strategies present, they earn the same at the mix ({mix}). "
                if worst < -1e-12:
                    text += ("Mixes near it return to it (all eigenvalues of the linearised "
                             "equations have negative real part)")
                    text += ("; it is also an evolutionarily stable state."
                             if analytic.replicator_is_regular_ess(flat, eq)
                             else "; it is not an evolutionarily stable state all the same.")
                elif worst > 1e-12:
                    text += ("Mixes near it move away from it (an eigenvalue of the linearised "
                             "equations has positive real part): expect a cycle, or strategies dying out.")
                else:
                    text += "The linearised equations do not decide whether nearby mixes return to it."
                out.append(text)
    if spec.id == "PM-146":
        kappa = float(p["kappa"])
        out.append(f"Each event triggers κ = {kappa:.3g} further events on average at the start. "
                   + ("That is above 1, so a cascade can grow until the population limits it."
                      if kappa > 1 else "That is at most 1, so cascades stay small."))
    out.extend(_epidemic_batch_hints(spec, graph, p))
    return out


def _epidemic_batch_hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Statements for PM-012, PM-013 and PM-122 on a static network."""
    out: list[str] = []
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes == 0 or graph.n_edges == 0:
        return out
    k1, k2 = metrics.degree_moments(graph)
    if spec.id == "PM-012" and k2 > k1:
        phi = analytic.bond_percolation_threshold(graph)
        tr, tb, al = float(p["T_red"]), float(p["T_blue"]), float(p["alpha"])
        base = ("for a large random network with this one's degrees, without short loops "
                "(Karrer and Newman 2011)")
        if min(tr, tb) <= phi or al <= 0:
            low = [name for name, t in (("red", tr), ("blue", tb)) if t <= phi]
            if low:
                out.append(f"The epidemic threshold is {phi:.3g} ({base}). "
                           f"{' and '.join(low).capitalize()} {'is' if len(low) == 1 else 'are'} at or "
                           "below it and expected to reach only a few nodes.")
        else:
            ratio = analytic.competing_growth_ratio(tr, tb, al, phi)
            fast, slow = ("red", "blue") if ratio > 1 else ("blue", "red")
            share = analytic.percolation_giant_fraction(graph, tr if ratio > 1 else tb)
            out.append(f"Both diseases are above the epidemic threshold {phi:.3g}. Red grows "
                       f"{ratio:.3g} times as fast as blue (ratio of early growth rates, "
                       f"ln(T_r/φc) / (α ln(T_b/φc))), so {fast} is expected to dominate and reach "
                       f"about {100 * share:.0f}% of the nodes if it takes off, {base}. "
                       + (f"The ratio is close to 1: on a network of {graph.n_nodes:,} nodes chance "
                          f"in the first steps can hand the lead to {slow}."
                          if 0.5 < ratio < 2 else
                          f"Whether {slow} also reaches a finite share depends on what {fast} leaves "
                          "over; it cannot when the two transmissibilities are equal."))
    if spec.id == "PM-013" and float(p["gamma"]) > 0:
        lam = float(p["beta"]) * k1 / float(p["gamma"])
        c = float(p["cooperativity"])
        out.append(f"β times the mean degree, divided by γ, is {lam:.3g}. In the source's well-mixed "
                   "model (every node in contact with every other; the mean degree stands in for "
                   "that here, which is a rough guide on a sparse network) this number decides the "
                   "outcome for a small initial share of carriers: "
                   + ("a single disease already spreads, because it is above 1."
                      if lam > 1 else
                      "below 1/2 no outbreak is possible whatever the cooperativity."
                      if lam < 0.5 else
                      ("between 1/2 and 1 a single disease dies out, but with cooperativity above 2 "
                       f"(here {c:.3g}) the two together can break out abruptly, the more easily the "
                       "larger the initial share." if c > 2 else
                       f"between 1/2 and 1 nothing spreads at cooperativity {c:.3g}; abrupt joint "
                       "outbreaks need cooperativity above 2.")))
    if spec.id == "PM-122":
        sigma, n, r = float(p["sigma"]), int(p["n_states"]), float(p["r"])
        f = analytic.excitable_response(sigma, r, k1, n)
        out.append(f"σ = {sigma:.3g} is {'above' if sigma > 1 else 'at' if sigma == 1 else 'below'} the "
                   "critical branching ratio 1: without stimulus, activity "
                   + ("keeps itself going." if sigma > 1 else "dies out.")
                   + f" The source's mean-field formula (its Eq. 3, every element given this network's "
                   f"mean degree {k1:.3g}) puts the mean activity at {f:.3g} for r = {r:.3g}; the "
                   f"largest possible is 1/n = {1 / n:.3g}.")
        if 2 * sigma <= k1:
            out.append(f"Dynamic range by the same formula: {analytic.excitable_dynamic_range(sigma, k1, n):.1f} dB "
                       f"(largest at σ = 1: {analytic.excitable_dynamic_range(1.0, k1, n):.1f} dB).")
    return out


def threshold_hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[dict[str, str]]:
    """Where the chosen parameters sit relative to known thresholds on this
    network.  Each statement names the approximation it rests on."""
    hints: list[dict[str, str]] = []

    def hint(text: str) -> None:
        hints.append({"level": "info", "text": text})

    for text in _phase4_hints(spec, graph, p):
        hint(text)
    for text in explain_b01.hints(spec, graph, p):
        hint(text)
    for text in explain_b02.hints(spec, graph, p):
        hint(text)
    for text in explain_b03.hints(spec, graph, p):
        hint(text)
    for text in explain_b04.hints(spec, graph, p):
        hint(text)
    for text in explain_culture.hints(spec, graph, p):
        hint(text)
    for text in explain_cascade.hints(spec, graph, p):
        hint(text)
    for text in explain_structure.hints(spec, graph, p):
        hint(text)
    for text in explain_spins.hints(spec, graph, p):
        hint(text)
    for text in explain_transport.hints(spec, graph, p):
        hint(text)
    for text in explain_neural.hints(spec, graph, p):
        hint(text)
    for text in explain_growth.hints(spec, graph, p):
        hint(text)
    for text in explain_finance.hints(spec, graph, p):
        hint(text)
    for text in explain_exchange.hints(spec, graph, p):
        hint(text)
    for text in explain_contagion.hints(spec, graph, p):
        hint(text)
    for text in _traffic_hints(spec, graph, p):
        hint(text)
    for text in explain_overload.hints(spec, graph, p):
        hint(text)
    for text in explain_epidemic2.hints(spec, graph, p):
        hint(text)
    for text in explain_mobility.hints(spec, graph, p):
        hint(text)
    for text in explain_evolution.hints(spec, graph, p):
        hint(text)
    for text in explain_cooperation.hints(spec, graph, p):
        hint(text)
    for text in explain_biology.hints(spec, graph, p):
        hint(text)
    for text in explain_circuits.hints(spec, graph, p):
        hint(text)
    for text in explain_transients.hints(spec, graph, p):
        hint(text)
    for text in explain_chains.hints(spec, graph, p):
        hint(text)
    for text in explain_popularity.hints(spec, graph, p):
        hint(text)
    for text in explain_intensity.hints(spec, graph, p):
        hint(text)
    for text in explain_social.hints(spec, graph, p):
        hint(text)
    for text in explain_oscillators.hints(spec, graph, p):
        hint(text)
    for text in explain_oscillators3.hints(spec, graph, p):
        hint(text)
    for text in explain_opinion2.hints(spec, graph, p):
        hint(text)
    for text in explain_social2.hints(spec, graph, p):
        hint(text)
    for text in explain_editwar.hints(spec, graph, p):
        hint(text)
    for text in explain_crowd.hints(spec, graph, p):
        hint(text)
    for text in explain_lattices.hints(spec, graph, p):
        hint(text)
    for text in explain_rumours.hints(spec, graph, p):
        hint(text)
    for text in explain_aggregates.hints(spec, graph, p):
        hint(text)
    for text in explain_learning.hints(spec, graph, p):
        hint(text)
    for text in explain_organisations.hints(spec, graph, p):
        hint(text)
    for text in explain_swarms.hints(spec, graph, p):
        hint(text)
    for text in explain_insects.hints(spec, graph, p):
        hint(text)
    for text in explain_spatialgames.hints(spec, graph, p):
        hint(text)
    for text in explain_games2.hints(spec, graph, p):
        hint(text)
    for text in explain_economy.hints(spec, graph, p):
        hint(text)
    for text in explain_points.hints(spec, graph, p):
        hint(text)
    for text in explain_points2.hints(spec, graph, p):
        hint(text)
    for text in explain_queues.hints(spec, graph, p):
        hint(text)
    for text in explain_consensus.hints(spec, graph, p):
        hint(text)
    for text in explain_bistable.hints(spec, graph, p):
        hint(text)
    for text in explain_walks2.hints(spec, graph, p):
        hint(text)
    for text in explain_walks3.hints(spec, graph, p):
        hint(text)
    for text in explain_activity.hints(spec, graph, p):
        hint(text)
    for text in explain_spatial.hints(spec, graph, p):
        hint(text)
    for text in explain_boxes.hints(spec, graph, p):
        hint(text)
    for text in explain_biology2.hints(spec, graph, p):
        hint(text)
    for text in explain_finance2.hints(spec, graph, p):
        hint(text)
    for text in explain_flows2.hints(spec, graph, p):
        hint(text)
    for text in explain_growthflow.hints(spec, graph, p):
        hint(text)
    for text in explain_grid.hints(spec, graph, p):
        hint(text)
    for text in explain_fronts.hints(spec, graph, p):
        hint(text)
    for text in explain_bursts.hints(spec, graph, p):
        hint(text)
    for text in explain_neurons2.hints(spec, graph, p):
        hint(text)
    for text in _navigation_hints(spec, graph, p):
        hint(text)
    for text in explain_ecology.hints(spec, graph, p):
        hint(text)
    for text in explain_ecology2.hints(spec, graph, p):
        hint(text)
    for text in explain_foodwebs.hints(spec, graph, p):
        hint(text)
    for text in explain_streams.hints(spec, graph, p):
        hint(text)
    for text in explain_markets3.hints(spec, graph, p):
        hint(text)
    for text in _protocols_hints(spec, graph, p):
        hint(text)
    for text in explain_transport2.hints(spec, graph, p):
        hint(text)
    for text in explain_wireless.hints(spec, graph, p):
        hint(text)
    for text in explain_roadflow.hints(spec, graph, p):
        hint(text)
    for text in explain_supply.hints(spec, graph, p):
        hint(text)
    for text in _control_hints(spec, graph, p):
        hint(text)
    for text in explain_cascades3.hints(spec, graph, p):
        hint(text)
    for text in explain_automata.hints(spec, graph, p):
        hint(text)
    for text in explain_criticality.hints(spec, graph, p):
        hint(text)
    for text in explain_influence.hints(spec, graph, p):
        hint(text)
    for text in explain_evolution2.hints(spec, graph, p):
        hint(text)
    for text in explain_markets.hints(spec, graph, p):
        hint(text)
    for text in explain_markets2.hints(spec, graph, p):
        hint(text)
    for text in explain_banking.hints(spec, graph, p):
        hint(text)
    if getattr(graph, "kind", "none") != "static":
        return hints
    k1, k2 = metrics.degree_moments(graph)
    tree = "estimate for random networks without short loops or degree correlations"
    if spec.id in {"PM-003", "PM-005"} and k2 > 2 * k1 and float(p["gamma"]) > 0:
        lam = float(p["beta"]) / float(p["gamma"])
        lam_c = analytic.sir_threshold_tree(graph)
        side = "above" if lam > lam_c else "below"
        what = ("large outbreaks are possible" if lam > lam_c
                else "outbreaks are expected to stay small")
        hint(f"β/γ = {lam:.3g} is {side} the epidemic threshold {lam_c:.3g} ({tree}): {what}.")
    if spec.id == "PM-002" and graph.n_edges <= 5_000_000 and float(p["mu"]) > 0:
        lam = float(p["beta"]) / float(p["mu"])
        bound = analytic.sis_threshold_lower_bound(graph)
        if lam < bound:
            hint(f"β/μ = {lam:.3g} is below 1/λmax = {bound:.3g}, a rigorous lower bound "
                 "on the threshold: the infection will die out.")
        else:
            hint(f"β/μ = {lam:.3g} is above 1/λmax = {bound:.3g}. That value is the "
                 "mean-field threshold and a lower bound on the true one, so persistence is "
                 "possible but not guaranteed on a sparse network.")
    if spec.id == "PM-015" and p.get("edge_probabilities") == "uniform" and k2 > k1:
        pc = analytic.bond_percolation_threshold(graph)
        prob = float(p["p"])
        side = "above" if prob > pc else "below"
        hint(f"p = {prob:.3g} is {side} the percolation threshold {pc:.3g} ({tree}).")
    if spec.id == "PM-020" and np.isscalar(p["phi"]):
        phi = float(p["phi"])  # type: ignore[arg-type]
        window = analytic.watts_cascade_window_poisson(phi) if 0 < phi < 1 else None
        if window is None:
            hint(f"With threshold φ = {phi:.3g} no mean degree allows global cascades "
                 "on a Poisson random graph (Watts' cascade condition).")
        else:
            inside = window[0] < k1 < window[1]
            hint(f"Watts' cascade condition for a Poisson random graph with φ = {phi:.3g} "
                 f"allows global cascades for mean degree between {window[0]:.2f} and "
                 f"{window[1]:.2f}. This network's mean degree is {k1:.2f}: "
                 f"{'inside' if inside else 'outside'} that window. The condition is exact only "
                 "for Poisson random graphs.")
    return hints


def what_to_watch(spec: ModelSpec, variant: str | None = None) -> list[str]:
    """The quantities a run reports, in words."""
    rule = spec.rule_for(variant)
    if (b01 := explain_b01.watch(spec, rule)) is not None:
        return b01
    if (b02 := explain_b02.watch(spec, rule)) is not None:
        return b02
    if (b03 := explain_b03.watch(spec, rule)) is not None:
        return b03
    if (b04 := explain_b04.watch(spec, rule)) is not None:
        return b04
    if (b05 := explain_b05.watch(spec, rule)) is not None:
        return b05
    if (b06 := explain_b06.watch(spec, rule)) is not None:
        return b06
    if (b07 := explain_b07.watch(spec, rule)) is not None:
        return b07
    if (b08 := explain_b08.watch(spec, rule)) is not None:
        return b08
    if (b09 := explain_b09.watch(spec, rule)) is not None:
        return b09
    if (b10 := explain_b10.watch(spec, rule)) is not None:
        return b10
    if (b11 := explain_b11.watch(spec, rule)) is not None:
        return b11
    if (b12 := explain_b12.watch(spec, rule)) is not None:
        return b12
    if (b13 := explain_b13.watch(spec, rule)) is not None:
        return b13
    if (b14 := explain_b14.watch(spec, rule)) is not None:
        return b14
    if (b15 := explain_b15.watch(spec, rule)) is not None:
        return b15
    if (streams := explain_streams.watch(spec, rule)) is not None:
        return streams
    if (culture := explain_culture.watch(spec, rule)) is not None:
        return culture
    if (influence := explain_influence.watch(spec, rule)) is not None:
        return influence
    if (bursts := explain_bursts.watch(spec, rule)) is not None:
        return bursts
    if (neurons2 := explain_neurons2.watch(spec, rule)) is not None:
        return neurons2
    if (navigation := _navigation_watch(spec, rule)) is not None:
        return navigation
    if (ecology := explain_ecology.watch(spec, rule)) is not None:
        return ecology
    if (ecology2 := explain_ecology2.watch(spec, rule)) is not None:
        return ecology2
    if (foodwebs := explain_foodwebs.watch(spec, rule)) is not None:
        return foodwebs
    if (markets3 := explain_markets3.watch(spec, rule)) is not None:
        return markets3
    if (protocols := _protocols_watch(spec, rule)) is not None:
        return protocols
    if (transport2 := explain_transport2.watch(spec, rule)) is not None:
        return transport2
    if (wireless := explain_wireless.watch(spec, rule)) is not None:
        return wireless
    if (roadflow := explain_roadflow.watch(spec, rule)) is not None:
        return roadflow
    if (supply := explain_supply.watch(spec, rule)) is not None:
        return supply
    if (control := _control_watch(spec, rule)) is not None:
        return control
    if (evolution2 := explain_evolution2.watch(spec, rule)) is not None:
        return evolution2
    if (cascades3 := explain_cascades3.watch(spec, rule)) is not None:
        return cascades3
    if (automata := explain_automata.watch(spec, rule)) is not None:
        return automata
    if (criticality := explain_criticality.watch(spec, rule)) is not None:
        return criticality
    if (fronts := explain_fronts.watch(spec, rule)) is not None:
        return fronts
    if (intensity := explain_intensity.watch(spec, rule)) is not None:
        return intensity
    if (banking := explain_banking.watch(spec, rule)) is not None:
        return banking
    if (biology2 := explain_biology2.watch(spec, rule)) is not None:
        return biology2
    if (finance2 := explain_finance2.watch(spec, rule)) is not None:
        return finance2
    if (flows2 := explain_flows2.watch(spec, rule)) is not None:
        return flows2
    if (growthflow := explain_growthflow.watch(spec, rule)) is not None:
        return growthflow
    if (grid := explain_grid.watch(spec, rule)) is not None:
        return grid
    if (spatial := explain_spatial.watch(spec, rule)) is not None:
        return spatial
    if (boxes := explain_boxes.watch(spec, rule)) is not None:
        return boxes
    if (walks3 := explain_walks3.watch(spec, rule)) is not None:
        return walks3
    if (markets := explain_markets.watch(spec, rule)) is not None:
        return markets
    if (markets2 := explain_markets2.watch(spec, rule)) is not None:
        return markets2
    if (evolution := explain_evolution.watch(spec, rule)) is not None:
        return evolution
    if (cooperation := explain_cooperation.watch(spec, rule)) is not None:
        return cooperation
    if (activity := explain_activity.watch(spec, rule)) is not None:
        return activity
    if (bistable := explain_bistable.watch(spec, rule)) is not None:
        return bistable
    if (circuits := explain_circuits.watch(spec, rule)) is not None:
        return circuits
    if (transients := explain_transients.watch(spec, rule)) is not None:
        return transients
    if (chains := explain_chains.watch(spec, rule)) is not None:
        return chains
    if (popularity := explain_popularity.watch(spec, rule)) is not None:
        return popularity
    if (oscillators3 := explain_oscillators3.watch(spec, rule)) is not None:
        return oscillators3
    if (oscillators := explain_oscillators.watch(spec, rule)) is not None:
        return oscillators
    walks2 = explain_walks2.watch(spec, rule)
    if walks2 is not None:
        return walks2
    structure = explain_structure.watch(spec, rule)
    if structure is not None:
        return structure
    cascade = explain_cascade.watch(spec, rule)
    if cascade is not None:
        return cascade
    spins = explain_spins.watch(spec, rule)
    if spins is not None:
        return spins
    transport = explain_transport.watch(spec, rule)
    if transport is not None:
        return transport
    neural = explain_neural.watch(spec, rule)
    if neural is not None:
        return neural
    growth = explain_growth.watch(spec, rule)
    if growth is not None:
        return growth
    finance = explain_finance.watch(spec, rule)
    if finance is not None:
        return finance
    exchange = explain_exchange.watch(spec, rule)
    if exchange is not None:
        return exchange
    contagion = explain_contagion.watch(spec, rule)
    if contagion is not None:
        return contagion
    traffic = _traffic_watch(spec, rule)
    if traffic is not None:
        return traffic
    overload = explain_overload.watch(spec, rule)
    if overload is not None:
        return overload
    if (epidemic2 := explain_epidemic2.watch(spec, rule)) is not None:
        return epidemic2
    mobility = explain_mobility.watch(spec, rule)
    if mobility is not None:
        return mobility
    biology = explain_biology.watch(spec, rule)
    if biology is not None:
        return biology
    social = explain_social.watch(spec, rule)
    if social is not None:
        return social
    opinion2 = explain_opinion2.watch(spec, rule)
    if opinion2 is not None:
        return opinion2
    if (social2 := explain_social2.watch(spec, rule)) is not None:
        return social2
    if (editwar := explain_editwar.watch(spec, rule)) is not None:
        return editwar
    if (crowd := explain_crowd.watch(spec, rule)) is not None:
        return crowd
    if (lattices := explain_lattices.watch(spec, rule)) is not None:
        return lattices
    if (rumours := explain_rumours.watch(spec, rule)) is not None:
        return rumours
    if (aggregates := explain_aggregates.watch(spec, rule)) is not None:
        return aggregates
    if (learning := explain_learning.watch(spec, rule)) is not None:
        return learning
    if (organisations := explain_organisations.watch(spec, rule)) is not None:
        return organisations
    if (swarms := explain_swarms.watch(spec, rule)) is not None:
        return swarms
    if (insects := explain_insects.watch(spec, rule)) is not None:
        return insects
    if (spatialgames := explain_spatialgames.watch(spec, rule)) is not None:
        return spatialgames
    if (games2 := explain_games2.watch(spec, rule)) is not None:
        return games2
    if (economy := explain_economy.watch(spec, rule)) is not None:
        return economy
    if (points := explain_points.watch(spec, rule)) is not None:
        return points
    if (points2 := explain_points2.watch(spec, rule)) is not None:
        return points2
    if (queues := explain_queues.watch(spec, rule)) is not None:
        return queues
    if (consensus := explain_consensus.watch(spec, rule)) is not None:
        return consensus
    if isinstance(rule, CompartmentalRule):
        act = _state(rule.activation_state)
        return [
            "Nodes ever reached (cascade size): how many nodes were ever "
            f"{act}, initial ones included.",
            f"Peak {act}: the largest number of nodes {act} at the same time, and when.",
            "Time of last change: when the run stopped moving.",
            "Across many runs these vary: look at the whole distribution, not the average. Near "
            "a threshold most runs die out early and a few become large.",
        ]
    if isinstance(rule, ActivationRule):
        return [
            "Nodes ever reached (cascade size): how many nodes ended active, seeds included.",
            "Rounds until nothing changed.",
            "Across many runs cascade sizes are often split between small ones and ones that "
            "take over most of the network; the average describes neither.",
        ]
    if isinstance(rule, StepContagionRule):
        if rule.cycle is not None or rule.drive is not None:
            name = rule.contagions[0].name
            return [f"Mean activity: the fraction of nodes {name}, averaged over the steps of the run. "
                    "This is the network's response to the stimulus.",
                    f"The number of nodes {name} over time: without stimulus it dies out when each "
                    f"{name} node triggers fewer than one other on average, and keeps going above that.",
                    "Vary the stimulus rate over several orders of magnitude at a fixed branching "
                    "ratio: the range of rates over which the response still changes is widest when "
                    "the branching ratio is 1.",
                    "With a strong stimulus switched on at the start, the activity oscillates with a "
                    "period close to the length of the cycle before it settles."]
        names = [c.name for c in rule.contagions]
        return ["How many nodes each of " + " and ".join(names) + " reached by the end, as a number "
                "and as a fraction of the network.",
                "The number of nodes carrying each over time, and when the last one stopped.",
                "Which one ends up with most of the network is decided early, while both are still "
                "small: the one that grows faster per unit of time usually wins, not the one that "
                "transmits more easily.",
                "Across many runs with parameters close to equal growth rates, the outcome differs "
                "from run to run, even on very large networks. Often one of the two dies out at "
                "the start by chance; look at the distribution, not the average."]
    if isinstance(rule, GroupUpdateRule):
        lose, win = rule.states
        return [f"The number of nodes {win} after each cycle, and the final share (support).",
                f"Whether the run ended with everyone {win} or everyone {lose}, and after how many cycles.",
                f"Vary the initial number {win}: there is a tipping point. With groups of even size "
                "it lies above one half, so an initial majority can lose.",
                "Across many runs that start near the tipping point, some end one way and some the other."]
    if isinstance(rule, PairInfluenceRule):
        a, b = rule.states
        return [f"How many nodes hold {a} and how many {b} after each Monte Carlo step, and the mean opinion "
                f"({a} counted as +1, {b} as -1): it can swing widely before the run ends.",
                f"How the run ended: everyone {a}, everyone {b}, or alternating opinions along the chain, "
                "and after how many steps.",
                f"Vary the initial number of nodes holding {b}: the chance of ending with everyone {b} "
                "grows faster than in proportion.",
                "Across many runs from the same start the endings differ: look at how often each occurs."]
    if isinstance(rule, ImitationRule):
        lose, win = rule.states
        out = [f"The number of nodes holding {win} and {lose} over time.",
               "Active links: links that join two nodes of different opinion. Their number falls as "
               "regions of one opinion grow; at zero the population has split into parts that each agree."]
        if rule.noise:
            out += [f"Whether the count of {win} hovers around one half (both opinions coexist) or "
                    "stays near all or nothing for long stretches, with occasional switches.",
                    "Across many runs, or over a long run, look at the distribution of that count: "
                    "one hump in the middle, or two peaks at the ends."]
        elif rule.bias_rate:
            out += [f"How fast the share holding {win} grows: the favoured opinion spreads outwards "
                    "from the listed nodes.",
                    "The time at which the run ended (absorbed time) and the number of opinion changes."]
        else:
            out += [f"Whether the run ended with everyone at {win} or everyone at {lose}, and when "
                    "(absorbed time).",
                    f"Across many runs: the share that end with everyone at {win}, as a function of "
                    "the number that start there, and how the time to agreement grows with the size "
                    "of the network."]
        return out
    if isinstance(rule, OdeRule) and rule.system == "kuramoto":
        return ["r, the order parameter, over time: near 0 the oscillators are out of step, "
                "near 1 they move together.",
                "The average of r over the second half of the run, as a summary of where it settles.",
                "Each node's final phase, and its average speed over the run next to its natural "
                "frequency: oscillators that have locked together share the same average speed.",
                "Repeat with stronger coupling: r stays small up to a critical coupling and rises beyond it."]
    if isinstance(rule, PointProcessRule) and rule.process == "hawkes":
        return ["Number of events and the average event rate over the run.",
                "The total event rate over time: bursts follow events.",
                "How many events came from the background rate and how many were triggered by "
                "earlier events.",
                "On a network: how many events each node produced."]
    if isinstance(rule, OdeRule) and rule.system == "swing":
        return ["The frequency spread, the difference between the fastest and the slowest machine: "
                "it returns to 0 when the grid is in step and stays large when it is not.",
                "The power received by the fault node over its lines: steady in normal operation, "
                "swinging after a fault, and oscillating for ever once the grid is out of step.",
                "r, the order parameter: how closely the phases agree (1 means all equal).",
                "Each node's final velocity and how far its phase has turned since the start.",
                "Repeat with a larger fault or weaker lines: there is a smallest fault beyond "
                "which the grid no longer recovers."]
    if isinstance(rule, OdeRule) and rule.system == "replicator":
        return ["The share of each strategy over time.",
                "The average fitness of the population. It need not rise: the mix that the "
                "population settles on is not in general the one with the highest average payoff.",
                "Whether the shares settle on fixed values or keep moving: the largest swing of any "
                "share over the second half of the run is 0 when they have settled.",
                "The smallest share at the end: close to 0 when a strategy is dying out, or when "
                "the mix runs along the edges, with each strategy almost alone in turn.",
                "Across many runs from different starting mixes: whether they all end at the same mix."]
    if isinstance(rule, OdeRule):
        return ["F: the fraction of eventual buyers who have bought so far.",
                "Sales over time: they rise to a peak and fall when imitation outweighs "
                "innovation (q > p); otherwise they fall from the start.",
                "The time and size of the sales peak."]
    if isinstance(rule, TemporalOdeRule):
        return ["How many people are on each side (negative, positive) over time.",
                "Mean opinion: near zero when the population is balanced or everyone is neutral; "
                "far from zero when one side has absorbed the other.",
                "Mean conviction: the average size of the opinions whatever their sign. If it "
                "shrinks to zero the population reaches a neutral consensus; if it grows, opinions "
                "radicalise.",
                "Mean opinion near zero together with a large mean conviction is polarisation: two "
                "camps. With weak homophily one camp eventually absorbs the other; the stronger "
                "the homophily, the longer both last.",
                "Across many runs: which side wins a one-sided outcome is a matter of chance."]
    if isinstance(rule, PointProcessRule):
        return ["Number of events (cascade size) and when the last one happened.",
                "The event rate over time: bursts follow events.",
                "Across many runs: with κ above 1 a run either dies out after a few events or "
                "takes over most of the population."]
    if isinstance(rule, BranchingRule):
        return ["Whether the line died out, and in which generation.",
                "The size of each generation and the total number of individuals.",
                "Across many runs: the fraction extinct by each generation. With mean offspring "
                "above 1 a fraction of lines never dies out and grows without bound."]
    if isinstance(rule, LoadRule):
        return ["G: the largest connected part after the cascade, relative to before. 1 means no damage.",
                "How many nodes failed from overload, and in how many rounds.",
                "Compare the three ways of choosing the first node: on networks with hubs, "
                "removing one high-load node does far more damage than removing a random one."]
    if isinstance(rule, AgentRule):
        if rule.model == "vicsek":
            return ["The order parameter over time: 1 means all particles move in the same direction, "
                    "values near 0 mean no common direction.",
                    "Its average over the second half of the run (the first half is left out so that the "
                    "random start does not count).",
                    "Vary the noise η at a fixed number of particles and box size: the order parameter "
                    "falls from 1 towards 1/√N as η grows, and the fall gets sharper in larger systems."]
        if rule.model == "deffuant-weisbuch":
            return ["The number of opinion groups over time: groups are sets of opinions separated by gaps of "
                    "at least ε. One group at the end means consensus, two polarisation, many fragmentation.",
                    "The variance of the opinions: it falls as opinions merge and settles at a positive value "
                    "when several groups remain. The mean opinion never changes.",
                    "The share of agents in the largest group, and each agent's first and last opinion.",
                    "Vary ε: smaller thresholds leave more groups, roughly 1/(2ε) when any two agents can meet. "
                    "μ mainly changes how long it takes."]
        if rule.model == "naming-game":
            return ["The total number of words held by all agents: it rises, peaks, then falls to one word each.",
                    "The number of different words in use: it climbs to about half the number of agents, "
                    "stays there, then drops to 1.",
                    "The success rate: the share of games in each step in which the hearer knew the word. It "
                    "stays low for a long time and then rises quickly to 1.",
                    "The number of games until everyone agrees, the height of the peak and when it occurred. "
                    "Across runs these vary; repeat with more agents to see how they grow."]
        if rule.model == "minority-game":
            return ["The number of players on side A each round: it swings around half the players. Wide "
                    "swings mean waste, since more players could have won.",
                    "The variance of that number over the second half of the run, divided by the number of "
                    "players: 0.25 is what coin tossing would give; lower means the players coordinate, "
                    "higher that they herd.",
                    "The average success rate (rounds won per round played): it cannot exceed (N − 1)/(2N), "
                    "just under one half. Also the best and the worst player.",
                    "Vary the memory M at a fixed number of players: the swings are widest for short "
                    "memories. Vary the number of strategies S: more strategies make players switch more "
                    "often and win less."]
        if rule.model == "coda":
            return ["The share of links whose two ends make different choices: it falls quickly as domains "
                    "of agreement form, then changes very slowly.",
                    "The mean distance from the middle, in steps: how many observations against it an "
                    "average agent would need before changing its choice. It keeps growing.",
                    "Each agent's log-odds at the end: agents inside a domain are the most extreme, agents on "
                    "a boundary less so. The two choices coexist for a very long time.",
                    "The share choosing A: it stays near its starting value once domains have formed."]
        if rule.model == "kinetic-exchange":
            return ["The order parameter over time and its average over the second half of the run: close "
                    "to 0 means no majority view, close to 1 near-unanimity.",
                    "The share of agents at the extremes ±1 and the share at exactly 0.",
                    "Vary p across the critical value (1/4 for discrete factors, about 0.34 for continuous "
                    "ones): the order parameter falls to 0 there, more sharply the more agents there are.",
                    "Across many runs: with the uniform start the majority is positive in half of the runs "
                    "and negative in the other half; the order parameter does not depend on the start."]
        return ["How many different opinions are left at the end: one means consensus, two is polarisation, "
                "many is fragmentation.",
                "The number of opinion groups over time (groups are separated by gaps wider than ε): "
                "it can only grow, because a gap never closes.",
                "The number of periods until nothing changed.",
                "Vary ε: larger confidence bounds leave fewer opinions."]
    if isinstance(rule, ClearingRule):
        if rule.process == "payments":
            return ["How many nodes end in default, and in which round each one failed: round 1 "
                    "failures cannot pay even if everyone else does; later ones were brought down by others.",
                    "Total payments compared with total obligations (the shortfall).",
                    "The value left in each node after clearing, and the value destroyed by default "
                    "costs (zero when a defaulting node recovers all its assets).",
                    "Lower the outside assets step by step: defaults appear one wave at a time."]
        return ["DebtRank: the share of the system's economic value affected beyond the initial shock.",
                "How many other nodes received any distress, and how many reached 1 (default).",
                "Run it once from every node to rank the nodes by the damage their default would cause.",
                "Smaller capital buffers make every link carry more distress."]
    if isinstance(rule, QueueRule):
        if rule.process == "supermarket":
            return ["The average time a customer spends in the system (waiting plus service), and "
                    "its variance.",
                    "The share of servers with at least 1, 2, 3, ... customers, averaged over the "
                    "run. With two or more choices these shares fall off far faster than with one.",
                    "The longest queue seen during the run.",
                    "Compare 1 and 2 choices at the same arrival rate: the second choice shortens "
                    "the time in the system dramatically; a third adds much less.",
                    "Averages from one run fluctuate: run an ensemble to see by how much. Close to "
                    "λ = 1 the system needs a long warm-up."]
        return ["The share of tasks executed one step after they were added.",
                "The longest wait, and the age of the oldest task still on the list.",
                "The average priority on the list: with p near 1 it sinks towards 0, because "
                "low-priority tasks are left behind.",
                "The full list of waiting times is stored with a single run (under 'events'), "
                "for plotting their distribution."]
    if isinstance(rule, SandpileRule):
        return ["Size: how many different sites toppled. Zero means the added unit set nothing off, "
                "which is the most common outcome.",
                "Topplings (a site can topple more than once), duration (the number of rounds) and "
                "how many units were lost over the edge.",
                "Across many runs: most avalanches are small, a few cross the whole grid. There is "
                "no typical size; the largest are limited by the grid."]
    if isinstance(rule, DirectedPercolationRule):
        return ["Active nodes at each time step, and how many steps passed before none was left.",
                "Cluster size: how many nodes were reached in all, starting nodes included.",
                "Across many runs from a single node: the share of runs still active after t steps. "
                "Below the critical probability it falls off quickly, above it a fixed share of "
                "runs never dies, and at the critical probability it falls as a power of t.",
                "Limit the number of steps to read off the number of active nodes at that step."]
    if isinstance(rule, InvasionRule):
        return ["The share of nodes the invader holds when the run ends.",
                "The largest random number it had to accept. Without trapping, at breakthrough, "
                "this is the smallest level at which the nodes below it join start and sink.",
                "With trapping: how many defender nodes were cut off.",
                "For each node, the step at which it was taken"
                + (" and its random number." if rule.element == "site" else "."),
                "Across many runs on larger and larger lattices the invader's share at "
                "breakthrough shrinks: the cluster is full of holes at every scale."]
    if isinstance(rule, StructuralRule):
        if rule.process == "leaf-removal":
            return ["The size of the core as a fraction of all nodes, and the number of links inside it.",
                    "The number of stages the removal took.",
                    "Compare networks of different mean degree: sparse random networks have no "
                    "core, and it appears smoothly once the mean degree passes a threshold."]
        if rule.process == "k-core":
            return ["The size of the k-core as a fraction of all nodes.",
                    "For k of 3 or more the core does not shrink smoothly as damage increases: "
                    "it disappears suddenly."]
        if rule.process == "mutual-percolation":
            return ["The size of the largest cluster connected in both networks, as a fraction of all nodes.",
                    "The number of stages the collapse took.",
                    "Vary p: unlike a single network, the system breaks down abruptly at a threshold."]
        return ["The size of the largest connected piece (giant component) as a fraction of all nodes.",
                "Vary the probability: below a threshold only small pieces remain; above it one "
                "piece spans a finite share of the network."]
    if isinstance(rule, AssignmentRule):
        return ["Total value of the final assignment, and the bound on how far it can be from the best.",
                "Number of rounds and bids: they grow as the bid increment shrinks and as the "
                "values grow, because prices rise in steps of at least the increment.",
                "Prices: an object several persons want ends with a high price; an object nobody "
                "competes for keeps a low one."]
    if isinstance(rule, NetworkSolveRule):
        if rule.problem == "dc-power-flow":
            return ["The flow on every line, and the largest one.",
                    "The node angles: power flows from larger to smaller angle.",
                    "Balance error: how exactly the flows at each node add up to what the node feeds "
                    "in. It should be zero up to rounding."]
        return ["How many fuses burnt before the network was cut.",
                "The voltage needed to burn the first fuse and the last one. In a nearly intact "
                "network the first is the hardest and breaking then runs on by itself; close to "
                "the point where the network barely connects, the two are about equal.",
                "The conductance (current per unit of applied voltage) at the start and just "
                "before the last fuse burnt."]
    assert isinstance(rule, LinearRule)
    if rule.mode == "walker":
        often = {"none": "its degree (strength, on a weighted network) on an undirected connected "
                         "network.",
                 "leading-eigenvector": "the square of its entry in the leading eigenvector of "
                                        "the adjacency matrix, which can be concentrated on a "
                                        "small well-connected region.",
                 "distance-power": "the sum over all other nodes of their distance to it raised "
                                   "to minus the exponent (its long-range degree)."}[rule.reweight]
        return ["Nodes visited at least once.", "Where the walker ended.",
                "How often each node was visited: in the long run proportional to " + often]
    if rule.growth:
        return ["The value at each node at the end: how strongly it is reached from the start "
                "node(s) through walks of all lengths.",
                "Smallest, largest and spread (standard deviation) of the node values over time.",
                "The total over all nodes, which grows with time."]
    return ["Smallest, largest and spread (standard deviation) of the node values over time.",
            "The total over all nodes" + (", which should stay constant." if rule.conserves_sum
                                           else ".")]


@dataclass
class Explanation:
    """Everything the Explain panel shows, also printable as text."""

    id: str
    name: str
    summary: str
    family: str
    engine: str
    mechanism: str
    steps: list[str]
    parameters: list[dict[str, Any]]
    watch: list[str]
    source: dict[str, Any]
    thresholds: list[str] = field(default_factory=list)
    notes: str = ""
    variant: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __str__(self) -> str:
        lines = [f"{self.id}  {self.name}", self.summary, "", "How it works"]
        lines += [f"  - {s}" for s in self.steps]
        lines += ["", "Parameters"]
        for p in self.parameters:
            default = "no default, you must give a value" if p["default"] is None else (
                f"default {p['default']} ({'from the source' if p['origin'] == 'source' else 'chosen here'}: "
                f"{p['reason']})")
            label = f"{p['symbol']} ({p['name']})" if p["symbol"] else p["name"]
            lines.append(f"  - {label}: {p['meaning']}; {default}")
        lines += ["", "What to look at"] + [f"  - {s}" for s in self.watch]
        if self.thresholds:
            lines += ["", "On this network"] + [f"  - {s}" for s in self.thresholds]
        lines += ["", "Source", f"  {self.source['implemented_from']}",
                  f"  read: {self.source['locations']}"]
        if self.source.get("substitute"):
            lines.append(f"  (substitute for the registry's source: {self.source['registry_source']})")
        if self.notes:
            lines += ["", "Notes", f"  {self.notes}"]
        return "\n".join(lines)


def explain(model: str | ModelSpec, graph: Any = None,
            params: dict[str, Any] | None = None, variant: str | None = None,
            **param_kwargs: Any) -> Explanation:
    """Explain an implemented model.  With a graph, adds where the parameters
    (given, or the defaults) sit relative to known thresholds on it."""
    spec = model if isinstance(model, ModelSpec) else models.get(model)
    row = load_registry().get(spec.id)
    thresholds: list[str] = []
    if graph is None and "none" in spec.substrates:
        from .substrates import NoGraph

        graph = NoGraph()
    if graph is not None:
        given = {**(params or {}), **param_kwargs}
        try:
            resolved = spec.resolve_params(given)
        except ValueError:
            resolved = None  # a parameter without a default was not given: no statement possible
        if resolved is not None:
            thresholds = [h["text"] for h in threshold_hints(spec, graph, resolved)]
    return Explanation(
        id=spec.id, name=spec.name, summary=spec.summary, family=row.family, engine=spec.engine,
        mechanism=row.mechanism, steps=how_it_works(spec, variant),
        parameters=[{"name": p.name, "symbol": p.symbol, "meaning": p.meaning, "default": p.default,
                     "origin": p.default_origin, "reason": p.default_reason,
                     "lower": p.lower, "upper": p.upper} for p in spec.params],
        watch=what_to_watch(spec, variant), source=spec.source.model_dump(),
        thresholds=thresholds, notes=spec.notes, variant=variant,
    )
