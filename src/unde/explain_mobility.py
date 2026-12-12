"""Explanations for exploration and preferential return (PM-250),
payment-system gridlock (PM-255) and the Bornholdt-Rohlf adaptive threshold
network (PM-211).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_mobility as closed
from .spec import ActivityRewiringRule, ExplorationReturnRule, ModelSpec, PaymentQueueRule


def _sym(spec: ModelSpec, name: str | None) -> str:
    assert name is not None
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, ExplorationReturnRule):
        rho, gamma = _sym(spec, rule.rho), _sym(spec, rule.gamma)
        alpha, beta = _sym(spec, rule.jump_exponent), _sym(spec, rule.wait_exponent)
        return [
            "There is no network to supply: the model follows one person who moves between "
            "locations in the plane. The person starts at one location, which counts as visited "
            "once.",
            f"The person waits, then moves. Waiting times are at least 1 and long ones are common: "
            f"the chance of waiting longer than x falls as x to the power -{beta}.",
            f"At each move the person either explores or returns. With S locations known so far, "
            f"the move explores with probability {rho} x S^-{gamma}: the more places the person "
            "knows, the less often a new one is tried.",
            f"An exploring move jumps in a random direction to a new location. Jump lengths are at "
            f"least 1 and the chance of a jump longer than x falls as x to the power -{alpha}.",
            "A returning move goes to a known location. Each known location is chosen with "
            "probability equal to its share of all visits so far, so places visited often are "
            "visited again (the place where the person already is can be chosen too).",
            "The run ends after one million moves, or at the time limit you set. An ensemble is a "
            "set of independent persons.",
        ]
    if isinstance(rule, PaymentQueueRule):
        liq, d0 = _sym(spec, rule.liquidity), _sym(spec, rule.deposits_per_link)
        return [
            "Each node is a bank and each link joins two banks that send payments to each other. "
            "All payments have the same size, one unit.",
            f"A bank with k neighbours starts with customer deposits of {d0} x k units and a "
            f"balance (its own funds for making payments) of {liq} x sqrt(k) units. If that is "
            "not a whole number, the fraction is the probability of one more unit.",
            f"Customers give payment instructions at random moments: every unit of deposit turns "
            f"into an instruction at the rate 1/{d0}. A bank at its starting deposits therefore "
            "receives one instruction per neighbour per unit of time. The instruction takes one "
            "unit from the bank's deposits and is addressed to one of its neighbours, each "
            "equally likely.",
            "A bank that has at least one unit of balance pays at once: one unit leaves its "
            "balance and is added to the balance and to the deposits of the receiving bank. A bank "
            "with no balance puts the instruction in a queue.",
            "A bank that receives a payment while it has instructions waiting pays one of them "
            "at once. The bank that receives this payment does the same, and so on, until a "
            "payment reaches a bank with an empty queue. This chain is a settlement cascade; its "
            "length is the number of waiting instructions it releases.",
            "The total of all balances never changes. Deposits come back when payments arrive, so "
            "deposits held up in queues slow down new instructions.",
            "The process has no end of its own: the run lasts for the time limit you set.",
        ]
    if isinstance(rule, ActivityRewiringRule):
        n, k, t = _sym(spec, rule.nodes), _sym(spec, rule.connectivity), _sym(spec, rule.max_updates)
        zero = ("a sum of exactly zero gives +1" if rule.zero_sum == "plus"
                else "a sum of exactly zero leaves the node as it is")
        steps = [
            f"There is no network to supply: the model starts with {n} nodes and {k} x {n} links "
            "placed at random. A link points from one node to another and has a weight of +1 or "
            "-1, each equally likely.",
            "Each node has a state, +1 or -1. In one update all nodes change together: a node adds "
            "up weight x state of the sender over the links it receives and takes the sign of "
            f"the sum ({zero}).",
            "One evolutionary step: all states are drawn at random and updated again and again "
            "until the network reaches a state it has been in before. From then on it repeats "
            f"itself: this is the attractor. The search stops after {t} updates if no state has "
            "come back.",
            "Then one node is picked at random. If its state did not change along the attractor "
            "(it is frozen), it receives a new link, of random sign, from a random node it has no "
            "link from. If its state changed at least once (it is active), it loses one of the "
            "links it receives, picked at random. When no attractor was found, the last half of "
            "the updates is looked at instead.",
        ]
        if rule.sign_noise:
            steps.append("Finally one link of the whole network, picked at random, changes its sign.")
        steps.append("The process has no end of its own: the run lasts for the number of "
                     "evolutionary steps you set as the time limit.")
        return steps
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, ExplorationReturnRule):
        return [
            "The number of distinct locations visited against time. It grows as a power of time "
            "that is smaller than the waiting-time exponent: the person explores less and less.",
            "The share of all visits that went to the most visited location, and the visits of "
            "every location (in the results of a single run). Sorted by rank the visit counts "
            "fall as a power law (Zipf's law): a few places take most of the visits.",
            "The distance from the first location and the radius of gyration (the typical "
            "distance of the visits from their centre). Both grow very slowly, because the "
            "person keeps returning to the same few places.",
            "Single runs differ a lot, since a few very long waits and jumps dominate. Use an "
            "ensemble and look at medians rather than means.",
        ]
    if isinstance(rule, PaymentQueueRule):
        return [
            "The number of queued instructions. It builds up as banks run out of funds and then "
            "fluctuates around a level; at low liquidity this takes thousands of time units.",
            "The share of banks with funds, and instructions against payments per unit of time. "
            "With ample liquidity payments follow instructions closely; with little they come in "
            "bursts and the two lose their correlation.",
            "The mean length of settlement cascades over the second half of the run, and the "
            "share of instructions paid on arrival. In the steady state the first is close to "
            "1 / (the second) - 1: queued instructions are released as fast as they are queued.",
            "The share of deposits held in queues, and the instruction rate relative to an "
            "uncongested system: congestion holds deposits back and slows the customers down.",
            "Per bank: queue, balance and deposits at the end of the run.",
        ]
    if isinstance(rule, ActivityRewiringRule):
        return [
            "The number of links per node against evolutionary steps. Whatever the start, it "
            "drifts to the same level and then fluctuates around it.",
            "That level, taken as the mean over the second half of the run. It lies above 2 and "
            "comes closer to 2 the larger the network.",
            "The frozen share: the share of nodes whose state did not change along the attractor. "
            "With few links almost all nodes are frozen, with many almost none; the rewiring keeps "
            "the network where the two balance.",
            "The share of steps in which an attractor was found before the limit on updates. "
            "Networks with many links have attractors too long to find.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to results of the sources."""
    rule: Any = spec.rule
    out: list[str] = []
    if isinstance(rule, ExplorationReturnRule):
        rho, gamma, beta = float(p[rule.rho]), float(p[rule.gamma]), float(p[rule.wait_exponent])
        if not 0.0 < rho <= 1.0 or gamma < 0.0 or beta <= 0.0:
            return out
        e = closed.exploration_return_exponents(rho, gamma, beta)
        text = (f"For long runs the source predicts that the number of distinct locations grows "
                f"as time to the power {e['locations_in_time']:.3g} and that the k-th most visited "
                f"location takes a share of the visits falling as k to the power "
                f"-{e['visit_rank']:.3g}.")
        if beta > 1.0:
            text += (" (For a waiting-time exponent above 1 the mean wait is finite and time is "
                     "proportional to the number of moves.)")
        out.append(text)
        if gamma > 0.0:
            after = closed.exploration_return_mean_locations(1000, rho, gamma)
            share = rho * after ** -gamma
            out.append(f"After 1000 moves about {after:.3g} locations are known and a move still "
                       f"explores with probability {share:.2g}. The predicted exponents hold once "
                       "this probability is small.")
    if isinstance(rule, PaymentQueueRule):
        d0, liq = float(p[rule.deposits_per_link]), float(p[rule.liquidity])
        if d0 < 1.0 or liq < 0.0:
            return out
        times = closed.payment_time_scales(d0, liq)
        side = ("not large compared with" if liq <= times["return_time"] else "larger than")
        out.append(f"A bank's incoming and outgoing payments balance again after about sqrt(d0) = "
                   f"{times['return_time']:.3g} time units; its starting balance lasts for about "
                   f"l = {liq:.6g} time units. Here the second is {side} the first: the source "
                   "finds congestion (queues and settlement cascades) when the balance does not "
                   "last that long, and almost none when it lasts much longer.")
    if isinstance(rule, ActivityRewiringRule):
        n = float(p[rule.nodes])
        if n < 2.0:
            return out
        out.append(f"The source's fit for the level the links per node settle at is "
                   f"2 + 12.4 N^-0.47, which is {closed.threshold_network_evolved_connectivity(n):.3g} "
                   f"for N = {n:.6g} (fitted for N between 30 and 1024). Reaching it takes some "
                   "tens of evolutionary steps per node.")
    return out
