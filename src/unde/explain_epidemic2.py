"""Explanations for non-Markovian contagion (PM-010), the traffic-driven
epidemic (PM-101) and multi-strain cross-immunity (PM-266).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_epidemic2 as closed
from .spec import ModelSpec, OdeRule, RenewalContagionRule, TrafficEpidemicRule

#: above this number of nodes the threshold of Eq. (8) is not computed for a hint
_HINT_NODES = 2000


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def _strains(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "multi-strain"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, RenewalContagionRule):
        b, a, d = (_sym(spec, n) for n in (rule.infection_rate, rule.shape, rule.recovery_rate))
        return [
            "Every node is susceptible or infected. Time is continuous.",
            f"An infected node is cured after a random time with mean 1/{d} (an exponential "
            "distribution) and is then susceptible again.",
            "While it is infected, a node makes infection attempts on each of its links, each "
            "link on its own. An attempt infects the neighbour if the neighbour is susceptible "
            "at that moment and does nothing otherwise.",
            f"The time from the moment the node was infected to its first attempt on a link, and "
            f"the times between later attempts, are independent random times with mean 1/{b}. "
            f"They follow a Weibull distribution with shape {a}. With {a} = 1 this is the "
            f"exponential distribution and the model is the usual SIS model. With {a} below 1 "
            f"attempts come in quick bursts separated by long pauses; with {a} above 1 they come "
            "at more regular intervals.",
            "The infection cannot die out: when the only infected node is cured, that same node "
            "is infected again at once and starts afresh.",
            "The run lasts until the time limit you set.",
        ]
    if isinstance(rule, TrafficEpidemicRule):
        lam, beta, mu = (_sym(spec, n) for n in (rule.flow, rule.infection, rule.recovery))
        return [
            "Every node is susceptible or infected. Time advances in steps. The network starts "
            "without packets.",
            f"In every step {lam} x N new packets appear (N is the number of nodes). Each appears "
            "at a node chosen at random and is addressed to another node chosen at random.",
            "Every packet in the network moves one link per step towards its destination along "
            "a shortest path. If several neighbours are equally close to the destination, one of "
            "them is picked at random. There are no queues: a node forwards all the packets it "
            "holds. A packet that reaches its destination leaves the network.",
            f"Infection passes only with packets. Each packet sent by an infected node infects "
            f"the node that receives it with probability {beta}.",
            f"Every infected node recovers with probability {mu} per step, unless a packet "
            f"infects it again in that same step. With {mu} = 1 a node is infected in a step "
            "exactly when a packet infected it in the step before.",
            "The run ends when no node is infected, or at the time limit you set.",
        ]
    if _strains(rule):
        return [
            "There is no network of people: the population is treated as one well-mixed group. "
            "The model follows many strains of one pathogen, arranged in a line and numbered "
            "from 1.",
            "For each strain the model keeps two shares of the population: those who are "
            "infectious with it and those who are still susceptible to it.",
            "People infectious with a strain infect those susceptible to it at the transmission "
            "rate β and recover at rate ν. People die at rate μ and are replaced by newborns who "
            "are susceptible to every strain.",
            "An infection with one strain also protects against others. Each person exposed to "
            "strain j becomes fully immune to strain i with probability exp(-((i - j)/d)²) and "
            "stays as before otherwise: certain for the same strain, likely for close strains, "
            "unlikely for strains much further than d away.",
            "Mutation moves infections along the line: at rate m per neighbour, infections with "
            "one strain become infections with the next strain on either side. A strain at an "
            "end of the line has one neighbour only.",
            "The run starts with everybody susceptible to every strain and a small share "
            "infectious with one strain, and lasts until the time limit you set. Nothing is "
            "random.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, RenewalContagionRule):
        return [
            "The share of infected nodes over time, and its average over the second half of the "
            "run (the steady infected share).",
            "Below a critical infection rate only a handful of nodes are infected, kept going by "
            "the re-infection of the last node; above it a fixed share of the network stays "
            "infected.",
            "Repeat with another shape α at the same infection rate: with α below 1 the steady "
            "share is higher and the critical rate lower; with α above 1 it is the other way "
            "round, although the average time between attempts is the same.",
            "Start once from a few infected nodes and once from all nodes infected: when both "
            "runs give the same average, the run was long enough.",
            "The number of infection attempts and how many of them infected a node.",
        ]
    if isinstance(rule, TrafficEpidemicRule):
        return [
            "The share of infected nodes step by step, and its average over the second half of "
            "the run.",
            "Whether the infection died out. Below a critical infection probability it always "
            "does; above it, it settles at a steady share (a run that starts from few nodes can "
            "still die out by chance).",
            "Repeat with more traffic: the critical infection probability falls in proportion "
            "to 1/λ, and the infected share at a given β rises.",
            "The packets each node receives per step: nodes on many shortest paths receive the "
            "most and are infected most often.",
        ]
    if _strains(rule):
        return [
            "The total infectious share over time. With a short infection it comes in separate "
            "outbreaks: a cluster of neighbouring strains rises, exhausts the people susceptible "
            "to it and to its neighbours, and vanishes; the next cluster appears further along "
            "the line.",
            "The dominant strain and the mean strain: they move along the line in jumps, one per "
            "cluster.",
            "The number of clusters and the mean time between them.",
            "With d = 0 (no cross-immunity between strains) infection moves along the line as a "
            "steady front; its speed (drift_speed) can be compared with the speed the source "
            "derives (linear_wave_speed).",
            "With a long infection (ν small compared with μ) several clusters can persist side "
            "by side.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to results of the sources."""
    rule: Any = spec.rule
    out: list[str] = []
    if isinstance(rule, RenewalContagionRule):
        beta, alpha, delta = (float(p[n]) for n in (rule.infection_rate, rule.shape, rule.recovery_rate))
        if beta > 0 and alpha > 0 and delta > 0:
            per_link = closed.renewal_attempts_per_infection(beta, alpha, delta)
            out.append(f"An infected node makes on average {per_link:.3g} infection attempts per link "
                       f"before it is cured (exact for this model). With α = 1 that number is "
                       f"β/δ = {beta / delta:.3g}; the mean time between attempts is the same for "
                       "every α.")
        out.append("The source reports for a square grid that the infection persists above an "
                   "effective infection rate β/δ of about 0.11 for α = 0.5, 0.41 for α = 1 and "
                   "0.56 for α = 1.5. For other networks it gives the critical rate in figures only; "
                   "for α = 1 it is at least 1 / (largest eigenvalue of the adjacency matrix).")
    if isinstance(rule, TrafficEpidemicRule):
        flow, beta = float(p[rule.flow]), float(p[rule.infection])
        text = ("The source's estimate of the critical infection probability is "
                "β_c = <b> / (<b²> λ N), where b is the share of packets that pass a node "
                "(its Eq. 8, a mean-field estimate).")
        if (getattr(graph, "kind", "none") == "static" and not graph.directed
                and 2 <= graph.n_nodes <= _HINT_NODES and flow > 0):
            try:
                critical = closed.traffic_epidemic_threshold(graph, flow)
            except ValueError:
                critical = None
            if critical is not None:
                side = "above" if beta > critical else "at or below"
                text += (f" On this network with λ = {flow:.6g} it is {critical:.3g}; "
                         f"β = {beta:.6g} is {side} that. In runs on a scale-free network the "
                         "infection persisted from about 1.1 to 1.2 times the estimate.")
        out.append(text)
    if _strains(rule):
        beta, nu, mu, m, d = (float(p[k]) for k in ("beta", "nu", "mu", "m", "d"))
        if beta <= nu + mu:
            out.append(f"β = {beta:.6g} is not above ν + μ = {nu + mu:.6g}: one case causes at most "
                       "one further case even when everybody is susceptible, so no strain can spread.")
        else:
            s, i = closed.strain_endemic_state(beta, nu, mu)
            speed = closed.strain_wave_speed(beta, nu, mu, m)
            out.append(f"One case causes β/(ν + μ) = {beta / (nu + mu):.3g} further cases when "
                       f"everybody is susceptible. A single strain on its own would settle with "
                       f"{s:.3g} of the population susceptible and {i:.3g} infectious.")
            if m > 0:
                out.append(f"Without cross-immunity between strains, infection would move along the "
                           f"line at about {speed:.3g} strains per unit of time (the source's linear "
                           f"wave speed)." + (" Cross-immunity (d > 0) makes the movement proceed in "
                                              "jumps from cluster to cluster." if d > 0 else ""))
            else:
                out.append("With m = 0 there is no mutation: only the strain present at the start "
                           "ever infects anybody.")
    return out
