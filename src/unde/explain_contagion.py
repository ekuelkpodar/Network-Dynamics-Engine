"""Explanations for two rules of engine E1: awareness and epidemic on two
layers (PM-014) and failure with recovery (PM-191).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import AwarenessEpidemicRule, FailureRecoveryRule, ModelSpec


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, AwarenessEpidemicRule):
        lam, delta = _sym(spec, rule.inform), _sym(spec, rule.forget)
        beta, mu, gamma = _sym(spec, rule.infect), _sym(spec, rule.recover), _sym(spec, rule.attenuation)
        return [
            "The same people are joined by two networks: the first layer is who talks to whom, the "
            "second is who is in physical contact with whom.",
            "Everyone is unaware or aware of the disease, and susceptible or infected. An infected "
            "person always knows, so there are three states: unaware and susceptible, aware and "
            "susceptible, aware and infected.",
            "Time moves in steps and everyone is updated at the same moment, in three stages.",
            f"Stage 1, talk: an aware person forgets with probability {delta}. An unaware person is told "
            f"by each aware neighbour of the first layer with probability {lam}.",
            f"Stage 2, infection: each infected neighbour of the second layer infects a susceptible "
            f"person with probability {beta} if that person is unaware after stage 1, and with "
            f"probability {gamma}·{beta} if aware. With {gamma} = 0 an aware person cannot be infected.",
            f"Stage 3, recovery: a person who was infected before the step recovers with probability "
            f"{mu} and is susceptible again; otherwise stays infected and aware.",
            "The run starts with the chosen people infected and everybody else unaware. It ends by "
            "itself only when everybody is unaware and susceptible; otherwise at the step limit.",
        ]
    if isinstance(rule, FailureRecoveryRule):
        p, r, m, tau = (_sym(spec, name) for name in (rule.internal, rule.external, rule.threshold,
                                                      rule.recovery))
        return [
            "Every node is active unless it has failed. There are two kinds of failure.",
            f"Internal failure: in every time step every node fails by itself with probability {p}. "
            f"It stays failed for {tau} time steps; a new internal failure during that time starts "
            "the count again.",
            f"External failure: a node that had at most {m} active neighbours in the previous time "
            f"step fails with probability {r} for this one time step. Nodes with more active "
            "neighbours than that are safe from it.",
            "All nodes are updated at the same moment. A node is active when it is failed in neither "
            "way.",
            "So damage spreads: failed nodes leave their neighbours with too few active neighbours. "
            "But external failures are drawn anew at every step, so the network can also recover "
            "by chance.",
            "The run starts with the chosen nodes internally failed and all others active. It has no "
            "end of its own: it stops at the step limit.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, AwarenessEpidemicRule):
        return [
            "The number of people in each of the three states at every time step. Infected is the "
            "third; aware is the second and third together.",
            "After a few tens of steps the numbers settle and fluctuate around a level: the scalars "
            "give the mean infected and aware fractions over the second half of the run.",
            "Raise the infection probability from 0: below an onset the infection dies out, above it "
            "a share of the people stays infected. Then raise the informing probability and see the "
            "onset move up and the infected share go down.",
            "Per node, in a single run: the share of steps it was aware and the share it was infected.",
        ]
    if isinstance(rule, FailureRecoveryRule):
        return [
            "The number of active nodes at every time step, and the numbers failed internally and "
            "externally.",
            "In a small network inside the region with two states the active share jumps between a "
            "high and a low level and stays at each for a long time. In a large network it stays "
            "at the level it started near.",
            "The scalars give the mean, lowest and highest active share over the second half of the "
            "run, and the share of those steps with more than half the nodes active.",
            "Start once with one node failed and once with all nodes failed: where the two runs end "
            "at different levels, the network has two states (hysteresis).",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    kind = getattr(graph, "kind", "none")
    if isinstance(rule, AwarenessEpidemicRule) and kind == "multilayer" and len(graph.layers) == 2:
        if graph.layers[0].n_edges == 0 or graph.layers[1].n_edges == 0:
            return out
        lam, delta = float(p[rule.inform]), float(p[rule.forget])
        beta, mu, gamma = float(p[rule.infect]), float(p[rule.recover]), float(p[rule.attenuation])
        onset = analytic.awareness_onset(graph, delta)
        out.append(f"Awareness alone sustains itself when the informing probability is above "
                   f"δ/Λmax(A) = {onset:.3g} on this network (source, after Eq. 5); it is {lam:.3g}. "
                   + ("Below that, talk dies out without infection and does not move the epidemic's "
                      "onset." if lam <= onset else
                      "Above that, standing awareness protects part of the people and raises the "
                      "epidemic's onset."))
        critical = analytic.awareness_epidemic_threshold(graph, lam, delta, mu, gamma)
        if np.isfinite(critical):
            side = "above" if beta > critical else "at or below"
            out.append(f"Onset of the epidemic by the source's Eq. 5: β_c = μ/Λmax(H) = {critical:.3g} "
                       f"on this network. The chosen β = {beta:.3g} is {side} it"
                       + (": the infection is expected to persist." if beta > critical else
                          ": the infection is expected to die out.")
                       + " The formula neglects correlations between neighbours; the source finds it "
                         "within a few per cent of simulation.")
    if isinstance(rule, FailureRecoveryRule) and kind == "static":
        share = analytic.spontaneous_recovery_internal_share(float(p[rule.internal]), float(p[rule.recovery]))
        r, m = float(p[rule.external]), int(float(p[rule.threshold]))
        out.append(f"On average the share p* = 1 − exp(−pτ) = {share:.3g} of the nodes is internally "
                   "failed (the source's control parameter).")
        if graph.n_nodes and not graph.directed:
            roots = analytic.spontaneous_recovery_mean_field(r, share, graph.out_degree, m)
            if len(roots) >= 3:
                out.append(f"The source's mean-field equation (Eq. 1) has two stable states for these "
                           f"values and this network's degrees: about {1 - roots[0]:.2f} and "
                           f"{1 - roots[-1]:.2f} of the nodes active. A small network flips between "
                           "them; a large one stays in the one it starts near.")
            elif roots:
                out.append(f"The source's mean-field equation (Eq. 1) has a single state for these "
                           f"values and this network's degrees: about {1 - roots[0]:.2f} of the nodes "
                           "active. The equation is approximate, least so near the edge of the region "
                           "with two states.")
    return out
