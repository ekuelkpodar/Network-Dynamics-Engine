"""Plain-language explanations of Cucker-Smale flocking (PM-118) and the
burglary model of repeat victimization (PM-261).  Hooked into
:mod:`unde.explain`; each function returns ``None`` (or nothing) for every
other model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import analytic_swarms as closed
from .spec import AgentRule, ModelSpec

_MODELS = ("cucker-smale", "burglary")


def _kind(rule: Any) -> str | None:
    if isinstance(rule, AgentRule) and rule.model in _MODELS:
        return str(rule.model)
    return None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "cucker-smale":
        return [
            "There is no network: a number of birds fly in three-dimensional space, each with a "
            "position and a velocity. Every bird influences every other bird.",
            "Each bird changes its velocity towards the velocity of every other bird. The pull between "
            "two birds has the weight K / (σ² + d²)^β, where d is their distance: it is strongest for "
            "birds close together and fades with distance, the faster the larger β is.",
            "Positions simply follow the velocities. Birds neither attract nor repel each other's "
            "positions; only velocities are matched.",
            "In continuous time the velocity changes at a rate equal to the weighted sum of the "
            "differences to the other birds' velocities. In discrete time that whole sum is added to "
            "the velocity once per step, and the positions move by Δt times the velocity.",
            "Nothing is random after the start. At a random start every coordinate is drawn uniformly "
            "from an interval of length start_spread and every velocity component uniformly between "
            "minus and plus start_speed.",
            "The pull is the same in both directions, so the average velocity of the birds never "
            "changes. A flock has formed when all birds have that velocity.",
            "A run has no end of its own; it stops at the step limit. The step limit times Δt is the "
            "time simulated. Every bird interacts with every other, so doubling the number of birds "
            "makes a run four times as long.",
        ]
    if kind == "burglary":
        return [
            "Every node of the network is a house. All houses must have the same number of "
            "neighbours; the source uses a square grid whose opposite edges are joined.",
            "Each house has an attractiveness A = A⁰ + B: a fixed part A⁰, the same everywhere, and a "
            "part B that burglaries raise and time wears down.",
            "Burglars stand on houses; several can be at the same house. In every time step δt each "
            "burglar does one of two things. With probability 1 − exp(−A δt) it burgles the house it "
            "is at and then leaves the grid (it goes home). Otherwise it moves to one of the "
            "neighbouring houses, choosing each with a probability proportional to that house's "
            "attractiveness.",
            "After the burglars have acted, every house is updated: a share η of its B is replaced by "
            "the average B of its neighbours (attractiveness spreads to the houses next door), the "
            "result decays by the factor 1 − ω δt, and θ is added for every burglary that has just "
            "happened there.",
            "Then new burglars appear: at every house, independently, at the rate Γ.",
            "So a burglary makes the house and soon its neighbours more attractive, which draws "
            "burglars there and makes further burglaries likely: repeat and near-repeat victimization.",
            "Every house starts at the attractiveness at which burglaries and decay balance, and with "
            "a random number of burglars around the matching equilibrium number. There is no initial "
            "condition to choose.",
            "A run has no end of its own; it stops at the step limit. One step of the engine is "
            "steps_per_record time steps (one day with the defaults).",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "cucker-smale":
        return [
            "The velocity spread: the sum of the squared velocity differences over all pairs of birds. "
            "It falls to zero when the birds end up with one common velocity.",
            "The position spread, the same sum over positions, and the largest distance between two "
            "birds. In a flock both stop changing; if the birds disperse they keep growing.",
            "Whether a flock forms from every start (β below 1/2) or only from starts that are compact "
            "and slow enough (β of 1/2 or more). Try two birds with β = 1 and increase their speed "
            "apart.",
            "The position and velocity of every bird at the end.",
        ]
    if kind == "burglary":
        return [
            "The number of burglars on the grid. Without hotspots it stays near the equilibrium number; "
            "when hotspots form it falls, because burglars at very attractive houses burgle sooner.",
            "The mean dynamic attractiveness B: it stays near θΓ/ω whether hotspots form or not.",
            "The largest B and the hotspot share, the share of houses with B at least twice the "
            "equilibrium value. Both stay small without hotspots and rise when they form.",
            "The attractiveness of every house at the end: colour the grid by it to see the hotspots, "
            "their size and their spacing.",
            "With few burglars (small Γ, large θ) hotspots come and go at random; with many they are "
            "either absent or stay in place.",
            "The burglaries at every house over the whole run.",
        ]
    return None


def _flock_hints(p: dict[str, Any]) -> list[str]:
    k_c, sigma, beta = float(p["K"]), float(p["sigma"]), float(p["beta"])
    if not (k_c > 0 and sigma > 0 and beta >= 0):
        return []
    if beta < 0.5:
        out = ["β is below 1/2: the birds end up with one common velocity from every start (the "
               "source's Theorem 1; in discrete time only if K is small enough)."]
    else:
        out = ["β is 1/2 or more: a flock forms only if the birds start close enough together and with "
               "similar enough velocities; otherwise they may disperse (the source's Theorem 1)."]
    pair = closed.flock_discrete_coupling_limit(2, sigma, beta)
    if p["time"] == "discrete":
        out.append(f"Discrete time: the source's convergence result needs K below "
                   f"σ^(2β) / ((k − 1) √k) for k birds, which is {pair:.3g} for 2 birds and "
                   f"{closed.flock_discrete_coupling_limit(50, sigma, beta):.3g} for 50. Here K = "
                   f"{k_c:.3g}. Above the limit the velocities may oscillate or grow.")
    else:
        step = float(p["time_step"])
        if step > 0:
            birds = int(2.5 * sigma ** (2 * beta) / (2 * k_c * step)) + 1
            out.append(f"With this time step the integration is stable for up to {birds} birds; a run "
                       "with more is refused until the step is shortened.")
    return out


def _burglary_hints(graph: Any, p: dict[str, Any]) -> list[str]:
    eta, theta, rate = float(p["eta"]), float(p["theta"]), float(p["Gamma"])
    omega, a0, dt = float(p["omega"]), float(p["A0"]), float(p["time_step"])
    if not (omega > 0 and a0 > 0 and dt > 0 and 0 <= eta <= 1 and theta >= 0 and rate >= 0):
        return []
    b_eq = closed.burglary_equilibrium_attractiveness(theta, rate, omega)
    n_eq = closed.burglary_equilibrium_burglars(theta, rate, omega, a0, dt)
    out = [f"Equilibrium without hotspots: dynamic attractiveness B = θΓ/ω = {b_eq:.4g} at every house "
           f"and {n_eq:.4g} burglars per house (the source's Eq. 2.10)."]
    n = int(getattr(graph, "n_nodes", 0) or 0)
    z = 4
    if n >= 2:
        degree = np.diff(graph.indptr)
        if degree.min() != degree.max():
            return out
        z = int(degree[0])
        out.append(f"On these {n} houses that is about {n_eq * n:.4g} burglars on the grid.")
    limit = closed.burglary_hotspot_eta_limit(theta, rate, omega, a0)
    if limit <= 0.0:
        out.append("For these values the even state is stable whatever η is (too few burglaries for "
                   "hotspots to sustain themselves; the source's Eq. 3.20, for many burglars).")
    elif eta < limit and eta > 0:
        spacing = closed.burglary_hotspot_spacing(eta, theta, rate, omega, a0, dt, z)
        text = (f"η = {eta:.3g} is below {limit:.3g}: the even state is unstable and hotspots form (the "
                "source's Eq. 3.21, derived for many burglars).")
        if math.isfinite(spacing):
            text += (f" The fastest-growing pattern has hotspots about {spacing:.3g} houses apart "
                     "(Eq. 3.23).")
        out.append(text)
    else:
        out.append(f"η = {eta:.3g} is not below {limit:.3g}: the even state is stable and no lasting "
                   "hotspots form (the source's Eq. 3.21, derived for many burglars). With few burglars "
                   "chance alone still produces short-lived hotspots.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Statements about the chosen parameters from the closed forms of the sources."""
    kind = _kind(spec.rule)
    try:
        if kind == "cucker-smale":
            return _flock_hints(p)
        if kind == "burglary":
            return _burglary_hints(graph, p)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    return []


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons why a run on this network would be refused."""
    if _kind(rule) != "burglary" or getattr(graph, "kind", "") != "static":
        return []
    if getattr(graph, "weights", None) is not None:
        return ["Link weights have no meaning in this model: use a network without weights."]
    degree = np.diff(graph.indptr)
    if graph.n_nodes < 2 or degree.min() < 1 or degree.min() != degree.max():
        return ["Every house must have the same number of neighbours (the source uses a square "
                "lattice with periodic boundaries): build a lattice with periodic boundaries, a ring "
                "or a random regular network."]
    return []
