"""Explanations for the three transport models of engine E9: the exclusion
process (PM-040), the zero-range process (PM-039) and the loss network
(PM-282).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np

from . import analytic
from .spec import ModelSpec, TransportRule

#: closed forms are evaluated for the hints only below these sizes
MAX_SITES_FOR_PROFILE = 400
MAX_PARTICLES_FOR_ZRP = 5_000
MAX_STATES_FOR_LOSS = 200_000
MAX_NODES_FOR_WEIGHTS = 20_000


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if not isinstance(rule, TransportRule):
        return None
    if rule.process == "exclusion":
        n, a, b, p = (_sym(spec, x) for x in ("sites", "alpha", "beta", "particles"))
        return [
            f"There is no network: the model is a line of {n} sites. A site is empty or holds one "
            "particle, never more.",
            "Each particle tries to hop one site to the right at random moments, on average once per "
            "unit of time. The hop happens only if the site to the right is empty; otherwise the "
            "particle stays where it is. Particles never move left and never overtake.",
            f"With open boundaries a new particle enters the first site at rate {a} whenever that "
            f"site is empty, and the particle on the last site leaves at rate {b}. The run starts "
            "with an empty line.",
            f"On a ring the last site is followed by the first, nothing enters or leaves, and the "
            f"{p} particles start on sites chosen at random.",
            "Every hop, entry and exit is simulated at its exact random time; there is no time step. "
            "The run lasts until the time limit you set.",
        ]
    if rule.process == "zero-range":
        rho, b = _sym(spec, "density"), _sym(spec, "b")
        return [
            f"Particles sit on the nodes of the network, any number on a node. There are {rho} "
            "particles per node on average, and their number never changes.",
            f"A node that holds n particles sends one of them away at rate 1 + {b}/n. The rate "
            "depends only on how many particles the node itself holds, not on where the particle "
            f"is going. With {b} above 0, a crowded node releases each of its particles more "
            "reluctantly than a nearly empty one.",
            "The particle goes to a neighbour of the node, each neighbour being equally likely. On a "
            "directed network it follows an outgoing link.",
            "The run starts with every particle on a node drawn at random. Every move is simulated "
            "at its exact random time; the run lasts until the time limit you set.",
        ]
    c, nu = _sym(spec, "circuits"), _sym(spec, "arrival_rate")
    return [
        f"Every link of the network is a cable with {c} circuits. A call between two nodes follows "
        "a fixed route, a chain of links, and needs one free circuit on every link of it.",
        f"Calls for each route arrive at random moments, on average {nu} per unit of time "
        "(a Poisson stream), independently of the other routes.",
        "If every link of the route has a free circuit, the call is connected and holds one circuit "
        "on each of those links for as long as it lasts: a random time with mean 1 (exponentially "
        "distributed), which fixes the unit of time. Then all its circuits are freed at once.",
        "If any link of the route is full, the call is lost. It does not wait and does not try "
        "another route.",
        "By default there is one route for every pair of connected nodes, along a shortest path; "
        "'routes = listed' takes the routes you type instead.",
        "The run starts with no call in progress. Arrivals and ends of calls are simulated one by "
        "one at their exact times; the run lasts until the time limit you set.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if not isinstance(rule, TransportRule):
        return None
    if rule.process == "exclusion":
        return [
            "The density (share of occupied sites) over time, for the whole line and for its two halves.",
            "The current: how many particles pass a bond per unit of time. It cannot exceed 1/4 on a "
            "long line.",
            "The average occupation of the first, the middle and the last site, and of every site "
            "(stored with a single run under 'events').",
            "With open boundaries, vary α and β: for α below β and below 1/2 the line is sparse "
            "(density α), for β below α and below 1/2 it is crowded (density 1 − β), and when both "
            "exceed 1/2 the density is 1/2 and the current is at its largest.",
            "Near α = β below 1/2 a boundary between a sparse and a crowded stretch wanders along the "
            "line, and averages take very long to settle.",
        ]
    if rule.process == "zero-range":
        return [
            "The share of all particles that sits on the fullest node. In the condensed state it "
            "stays large; otherwise it is small.",
            "The share of empty nodes and the mean hop rate.",
            "How the nodes are spread over occupations 0, 1, 2, ... on average (stored with a single "
            "run under 'events'), and each node's average occupation.",
            "The condensate forms slowly: first several nodes fill up, then they lose their "
            "particles one after another to the largest. Use a long run and a warm-up before "
            "reading averages.",
            "On a network whose nodes have different numbers of links, well-connected nodes hold "
            "more particles, and the best-connected node can take the condensate.",
        ]
    return [
        "The share of calls lost, overall and (stored with a single run under 'events') for every route.",
        "The number of calls in progress and the share of circuits that are busy.",
        "The average number of busy circuits on every link (under 'events').",
        "Long routes lose more calls than short ones: they need a free circuit on every link at once.",
        "Averages from one run fluctuate: run an ensemble to see by how much.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Statements about the chosen parameters (and network) from the closed forms of the sources."""
    rule = spec.rule
    if not isinstance(rule, TransportRule):
        return []
    out: list[str] = []
    if rule.process == "exclusion":
        n = int(p["sites"])
        if p["boundary"] == "ring":
            parts = int(p["particles"])
            if n >= 2 and 1 <= parts <= n:
                v = analytic.tasep_ring_velocity(n, parts)
                out.append(f"On a ring every arrangement of the particles is equally likely in the long "
                           f"run. A particle then makes (N − P)/(N − 1) = {v:.4g} hops per unit of time "
                           f"and the current through a bond is {v * parts / n:.4g} (exact).")
            return out
        alpha, beta = float(p["alpha"]), float(p["beta"])
        if alpha <= 0 or beta <= 0:
            return out
        rho, phase = analytic.tasep_open_bulk_density(alpha, beta)
        if phase == "coexistence":
            out.append("α = β below 1/2 is the boundary between the sparse and the crowded state: a long "
                       f"line is split into a stretch of density {alpha:.3g} and one of density "
                       f"{1 - beta:.3g}, and the split point wanders.")
        else:
            out.append(f"On a very long line these rates give the {phase} state, with density "
                       f"{rho:.3g} far from both ends and current {rho * (1 - rho):.3g}.")
        if n <= MAX_SITES_FOR_PROFILE:
            try:
                profile, current = analytic.tasep_open_profile(n, alpha, beta)
            except OverflowError:
                return out
            out.append(f"For this line of {n} sites the exact long-run values are: current {current:.4g}, "
                       f"occupation of the first site {profile[0]:.4g}, of the middle site "
                       f"{profile[(n - 1) // 2]:.4g}, of the last site {profile[-1]:.4g}.")
        return out
    if getattr(graph, "kind", "none") != "static":
        return out
    if rule.process == "zero-range":
        b, n = float(p["b"]), graph.n_nodes
        total = round(float(p["density"]) * n)
        if n < 2 or total < 1 or np.any(graph.out_degree == 0):
            return out
        degrees = graph.out_degree
        if not graph.directed:
            alike = bool(np.all(degrees == degrees[0]))
        elif n <= MAX_NODES_FOR_WEIGHTS:
            from .engines.e9_transport import hop_weights

            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                weights = hop_weights(graph)
            if not np.all(np.isfinite(weights)):
                return out  # not one strongly connected piece: no single set of weights
            alike = bool(np.allclose(weights, 1.0, rtol=0, atol=1e-9))
        else:
            return out
        rho_c = analytic.zrp_critical_density(b)
        if alike:
            if np.isfinite(rho_c):
                side = "above" if total / n > rho_c else "below"
                out.append(f"All nodes are equivalent for a wandering particle. With b = {b:.3g} the critical "
                           f"density is 1/(b − 2) = {rho_c:.3g} (many nodes); {total / n:.3g} particles "
                           f"per node is {side} it"
                           + (f": about {total - rho_c * n:.0f} particles gather on one node in the long run."
                              if side == "above" else ": no node holds a finite share of the particles."))
            else:
                out.append(f"With b = {b:.3g} (not above 2) there is no condensation on a network whose "
                           "nodes are all equivalent, at any density.")
            if total <= MAX_PARTICLES_FOR_ZRP:
                dist = analytic.zrp_occupation_distribution(b, n, total)
                rate = float(analytic.zrp_mean_hop_rate(b, n, total)[0])
                out.append(f"Exact long-run values for {total} particles on these {n} nodes: a node is "
                           f"empty {dist[0]:.4g} of the time and the mean hop rate is {rate:.4g}.")
        elif not graph.directed:
            out.append("In the long run a node with more links holds more particles: finding n particles "
                       "on a node with k links carries an extra weight k^n compared with a network whose "
                       "nodes all have the same number of links. If the best-connected node has clearly "
                       "more links than the rest, it collects the excess.")
        else:
            out.append("In the long run a node that a single wandering particle visits more often holds "
                       "more particles; the most visited node can collect the excess.")
        return out
    from .engines.e9_transport import loss_network_layout

    try:
        net = loss_network_layout(spec, graph, p)
    except ValueError:
        return out
    cap, nu = net["cap"], net["nu"]
    routes = [net["rlinks"][net["rptr"][r]:net["rptr"][r + 1]].tolist() for r in range(nu.size)]
    if nu.size <= 2_000:
        _, approx = analytic.erlang_fixed_point(cap, routes, nu)
        mean = float(np.sum(nu * approx) / nu.sum())
        out.append(f"There are {nu.size} routes over {cap.size} links. The Erlang fixed point, an "
                   "approximation that treats links as blocking independently of each other, gives "
                   f"{mean:.3g} for the share of calls lost overall and {float(approx.max()):.3g} for "
                   "the worst route.")
    # the exact product form by enumeration, when the number of states is small
    log_bound = sum(math.log(min((int(cap[j]) for j in links), default=0) + 1.0) for links in routes)
    if log_bound <= math.log(MAX_STATES_FOR_LOSS):
        exact = analytic.loss_network_exact(cap, routes, nu)
        mean = float(np.sum(nu * exact) / nu.sum())
        out.append(f"Exact long-run values for this network: {mean:.4g} of all calls are lost; "
                   f"the worst route loses {float(exact.max()):.4g}.")
    return out
