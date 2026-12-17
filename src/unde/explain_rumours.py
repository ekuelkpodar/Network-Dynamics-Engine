"""Explanations for the two-factor worm model (PM-100), run by engine E4.

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_rumours as formulas
from .spec import ModelSpec, OdeRule


def _mine(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "two-factor-worm"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "The model follows a fixed number N of computers (hosts) that a worm could infect. Each is "
        "in one of four groups: susceptible (S), infectious (I), removed after having been "
        "infectious (R), or removed while still susceptible (Q). The hosts infected so far are "
        "J = I + R.",
        "The worm scans addresses at random, so every infectious host can reach every susceptible "
        "host: susceptible hosts are infected at the rate β(t)·S·I.",
        "First factor, human countermeasures. Infectious hosts are cleaned, patched or "
        "disconnected at the rate γ each. Susceptible hosts are patched or filtered before the "
        "worm reaches them at the rate μ·S·J: slowly at first, faster as more hosts have been "
        "infected and people become aware of the worm.",
        "Second factor, congestion. The worm's own traffic slows its scanning: the infection rate "
        "is β(t) = β₀·(1 − I/N)^η, which falls as the infectious hosts grow. With η = 0 the rate "
        "is constant.",
        "With η = 0, γ = 0 and μ = 0 the model is the classical simple epidemic, in which every "
        "host ends up infected; its curve is reported next to the model's for comparison.",
        "The parameter immunisation_driver chooses what the patching of susceptible hosts is "
        "proportional to: the hosts infected so far (as the source's equations are printed, the "
        "default) or the hosts infectious now (which is what the source's Fig. 7 shows).",
        "There is no network and no randomness. A run has no natural end and needs a time limit, "
        "in the unit of time of the rates (the source's figure runs to t = 80).",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "susceptible, infectious, removed_infectious, removed_susceptible: the four groups of "
        "hosts over time; they add up to N.",
        "infected: the hosts infected so far, J = I + R. It levels off below N because "
        "susceptible hosts are patched before the worm reaches them. infected_share (in the "
        "summary) is its final value divided by N, and immunised_share the share of hosts "
        "patched while susceptible.",
        "infection_rate: β(t)·N, which dips while many hosts are infectious and recovers as they "
        "are removed.",
        "simple_epidemic: the hosts infected in the classical simple epidemic model with the "
        "same initial rate, for comparison; it rises to N.",
        "peak_infectious and peak_time (in the summary): the largest number of infectious hosts "
        "and when it is reached. After the peak the worm's scanning traffic declines although "
        "hosts are still being infected.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's formulas say about the chosen parameters."""
    if not _mine(spec.rule):
        return []
    try:
        n, i0 = float(p["hosts"]), float(p["infectious_0"])
        rate, eta = float(p["infection_rate"]), float(p["sensitivity"])
        gamma, mu = float(p["removal_rate"]), float(p["immunisation_rate"])
        if not n > 0:
            return []
        start = float(formulas.worm_infection_rate(i0, n, rate, eta)) * (n - i0) / n
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return []
    out = []
    if i0 <= 0:
        out.append("No host is infectious at the start: nothing happens.")
    elif start > gamma:
        out.append(f"At the start the infectious hosts grow at the rate β(0)·S(0) − γ = "
                   f"{start - gamma:.4g} per unit of time (the source's Eq. 18): the worm spreads.")
    else:
        out.append(f"At the start β(0)·S(0) = {start:.4g} does not exceed γ = {gamma:.4g}: the "
                   "infectious hosts decline from the beginning and there is no outbreak (the "
                   "source's Eqs. 6 and 18).")
    if gamma > 0 and rate > 0:
        out.append("The infectious hosts are most numerous when the susceptible hosts have fallen "
                   f"to S = γ/β(t); with a constant infection rate that is {gamma * n / rate:.4g} "
                   "hosts, and more than that when congestion lowers the rate (Eq. 18).")
    if eta == 0 and gamma == 0 and mu == 0 and rate > 0 and 0 < i0 <= n:
        half = float(_half_time(n, i0, rate))
        out.append("With η = 0, γ = 0 and μ = 0 this is the classical simple epidemic (the source's "
                   f"Eq. 1): every host is infected in the end, half of them by t = {half:.4g}.")
    if p.get("immunisation_driver") == "infectious":
        out.append("immunisation_driver = 'infectious' is not the equation printed in the source "
                   "(dQ/dt = μ·S·J) but dQ/dt = μ·S·I, the reading that matches its Fig. 7.")
    elif mu > 0 and gamma > 0:
        out.append("With the printed equation (dQ/dt = μ·S·J) and the source's values the curves "
                   "differ from the source's Fig. 7; set immunisation_driver to 'infectious' to "
                   "obtain the figure.")
    out.append("The run needs a time limit, in the unit of time of the rates; the source's Fig. 7 "
               "runs to t = 80.")
    return out


def _half_time(hosts: float, infected_0: float, infection_rate: float) -> float:
    """Time at which the simple epidemic has infected half of the hosts."""
    import math
    return math.log(hosts / infected_0 - 1.0) / infection_rate if infected_0 < hosts / 2 else 0.0
