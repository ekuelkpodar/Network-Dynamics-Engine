"""Plain-language explanation of the collaborative edit-conflict model
(PM-315).  Hooked into :mod:`unde.explain`.
"""

from __future__ import annotations

from typing import Any

from . import analytic
from .spec import AgentRule, ModelSpec


def _mine(rule: Any) -> bool:
    return isinstance(rule, AgentRule) and rule.model == "shared-medium"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "There is no network. Every agent (an editor) has an opinion between 0 and 1. There is also one "
        "common product, the medium (the text they all work on), which has an opinion A between 0 and 1 "
        "of its own.",
        "Agents meet agents: two agents picked at random compare opinions. If these differ by less than "
        "the tolerance ε_T, each moves the fraction μ_T of the difference towards the other; otherwise "
        "nothing happens. This is the bounded-confidence rule of Deffuant and Weisbuch.",
        "Agents meet the medium: an agent picked at random compares its opinion with the medium's. If "
        "they differ by more than the tolerance ε_A, the agent is dissatisfied and changes the medium, "
        "which moves the fraction μ_A of the difference towards the agent. If they differ by ε_A or "
        "less, the agent accepts the medium and moves the fraction μ_A of the difference towards it.",
        "One time step is N times one meeting of two agents followed by one meeting of an agent with "
        "the medium, N being the number of agents. (The source says 'N pairs of agent-agent and "
        "agent-medium interactions'; taking them in turn is our reading.)",
        "The amount of conflict S is the total distance the medium has been moved so far.",
        "Consensus means that every agent is within ε_A of the medium. Nobody can then change the "
        "medium again, and the run ends.",
        "With agent replacement (p_new above 0), at the start of every time step each agent is, with "
        "probability p_new, replaced by a newcomer with a random opinion between 0 and 1. A newcomer "
        "can be dissatisfied, so consensus does not last and the run has no end: it stops at the step "
        "limit.",
        "The start is three groups: a mainstream in the middle and two smaller extremist groups, at "
        "positions and with shares set by parameters. These values are our choice, approved by the "
        "owner: the source starts from groups formed by the agents' meetings alone and does not give "
        "their sizes, and simulated as described that start gives two groups, not three. The medium "
        "starts at a random opinion between 0 and 1, as in the source.",
        "With a fixed agent pool the source proves that consensus is always reached in the end, but in "
        "its regime I the time needed is 'astronomical': such a run stops at the step limit without "
        "consensus. Set the step limit to decide how long to wait.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "The opinion of the medium and the median opinion of the agents (the mainstream) over time. "
        "With the defaults (ε_A = 0.075, μ_A = 0.45, the source's regime II) the mainstream drifts to "
        "one extreme, turns, and ends near 0.2 or near 0.8: which side is decided by chance.",
        "Set μ_A = 0.2 (regime I): the medium jitters around the mainstream at 0.5, the extremists "
        "never come within its tolerance, and there is no consensus within any run you can wait for.",
        "Set ε_A = 0.15 and μ_A = 0.7 (regime III): single jumps of the medium reach the extremists, "
        "who drift inwards as groups; consensus comes quickly, somewhere between the groups.",
        "The share of agents outside the medium's tolerance: it reaches 0 at consensus.",
        "The cumulative conflict S: it rises while dissatisfied agents move the medium and is flat "
        "once there is consensus.",
        "With replacement (try μ_A = 0.1, p_new = 0.01 and 400 agents, and a step limit of a few "
        "thousand): at ε_A near 0.50 S rises in rare steps with long flat stretches (peace), near "
        "0.45 conflicts and pauses alternate, and at 0.40 and below S rises almost all the time. "
        "The run's 'conflict_periods' counts the stretches of steps in which the medium moved.",
        "Make the two extremist groups unequal (share_low, share_high): the mainstream is then pulled "
        "more to one side.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's formulas say about the chosen parameters."""
    if not _mine(spec.rule):
        return []
    try:
        eps_a, mu_a, p_new = float(p["eps_A"]), float(p["mu_A"]), float(p["p_new"])
        limit = analytic.medium_oscillation_limit(mu_a)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    out: list[str] = []
    if eps_a >= limit:
        out.append(f"ε_A = {eps_a:.3g} is at or above the source's limit of oscillation "
                   f"1/(2 − μ_A) = {limit:.3g}: with agents between 0 and 1 the medium moves in one "
                   "direction only until it tolerates everyone, and consensus comes quickly (exact for "
                   "agents at 0 and 1).")
    else:
        out.append(f"ε_A = {eps_a:.3g} is below the source's limit of oscillation 1/(2 − μ_A) = "
                   f"{limit:.3g}: the medium can be thrown back and forth between agents at opposite "
                   "ends, the case the source studies.")
        if eps_a < 0.5:
            edge = analytic.medium_regime3_boundary(eps_a)
            if mu_a >= edge:
                out.append(f"μ_A = {mu_a:.3g} is at or above the source's boundary of regime III, "
                           f"1 − ε_A/(1/2 − ε_A) = {max(edge, 0.0):.3g}: one jump of the medium from the "
                           "edge of the mainstream's tolerance reaches an extremist group half the "
                           "opinion range away, and the extremists drift inwards (exact for that "
                           "configuration).")
            else:
                out.append(f"μ_A = {mu_a:.3g} is below the source's boundary of regime III, "
                           f"1 − ε_A/(1/2 − ε_A) = {edge:.3g}: one jump of the medium does not reach an "
                           "extremist group half the opinion range away. The source then finds regime I "
                           "(the mainstream stays put; no consensus in feasible time) for small μ_A and "
                           "regime II (the mainstream swings to an extreme) for larger μ_A; the line "
                           "between the two is known only from its simulations (Fig. 3b: near "
                           "μ_A = 0.3 at ε_A = 0.075).")
    if p_new > 0.0:
        out.append(f"With replacement (p_new = {p_new:.3g}) there is no end state: the run needs a step "
                   "limit and stops there. The source finds lasting peace for large ε_A, permanent "
                   "conflict for small ε_A, and between them a tolerance at which conflicts are most "
                   "frequent; that tolerance grows with the number of newcomers per time step, "
                   "N p_new (its Fig. 4, for μ_A = 0.1).")
    return out
