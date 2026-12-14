"""Plain-language explanation of elementary cellular automata (PM-180).
Hooked into :mod:`unde.explain`; each function returns ``None`` (or nothing)
for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

from . import analytic_automata as results
from .spec import ModelSpec, NeighbourhoodTableRule

#: limiting densities from a disordered start that the source states (Sec. III, pp. 613-615)
_LIMITS: dict[int, str] = {
    18: "the density tends to 1/4 whatever the starting density (not 0)",
    122: "the source gives a limiting density of 1/4; runs of this implementation give 0.50 "
         "from any starting density tried (REGISTRY_ISSUES 21.B.1)",
    126: "the source gives a limiting density of 1/4; runs of this implementation give 0.50 "
         "from any starting density tried (REGISTRY_ISSUES 21.B.1)",
    146: "the density tends to 1/4 whatever the starting density",
    4: "the line freezes after one step; the sites left at 1 are those that were 1 between two "
       "zeros, a density of p(1 - p)^2 (the source prints p^2 (1 - p), which agrees with its own "
       "table only at p = 1/2)",
    36: "the line freezes; the source gives a final density of about 1/16 for starting density 1/2",
    50: "the density tends to 1/2",
    182: "the density tends to 3/4 whatever the starting density",
    22: "simulations of the source give a limiting density of 0.35 ± 0.02 for any starting "
        "density that is not 0",
    90: "the density does not settle: it follows Eq. (3.3), (1 - (1 - 2p)^N)/2 with N = 2^(number "
        "of binary digits 1 of the time step), and returns towards 2p(1 - p) at every time step "
        "that is a power of two",
    204: "the identity rule: nothing ever changes and the density stays at its starting value",
    250: "the density tends to 1",
    254: "the density tends to 1; a site is still 0 after t steps only if the 2t + 1 sites "
         "around it all started at 0",
    0: "every site is 0 after one step",
}


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, NeighbourhoodTableRule):
        return None
    return [
        "The sites stand in a line. Each holds the value 0 or 1.",
        "Time moves in steps. At every step all sites change at the same moment. The new value "
        "of a site depends only on three old values: that of its left neighbour, its own, and "
        "that of its right neighbour.",
        "There are eight possible triples of old values (111, 110, 101, 100, 011, 010, 001, 000). "
        "A rule is a table that gives the new value, 0 or 1, for each of them. Written in that "
        "order the eight new values form a binary number; its decimal value is the rule number, "
        "from 0 to 255.",
        "Example, rule 90 = 01011010: a site becomes 1 exactly when one of its two neighbours, "
        "and not both, was 1. Its own old value does not matter.",
        "On a ring the first and the last site are neighbours. On an open chain the missing "
        "neighbour of each end site always counts as 0.",
        "The start is either a list of sites with value 1 (all others 0), or a 'disordered' line "
        "in which every site is 1 with probability 'density', independently of the others. "
        "Nothing else in the model is random.",
        "A run ends at the first step that changes no site, because then nothing can change "
        "later. Most rules never reach such a step; the run then stops at the step limit (1000 "
        "time steps unless another limit is given). No time limit is needed.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, NeighbourhoodTableRule):
        return None
    return [
        "Start from one site with value 1 in the middle of a long line. Simple rules erase it "
        "(0, 160), keep it (4, 204) or grow a uniform block (50, 250, 254). Rules 18, 22, 90, "
        "126, 146 and 150 draw nested triangles that look the same at every scale.",
        "The event table 'history' holds the line at each time step, one row per step: drawn as "
        "an image it is the picture of the source's figures.",
        "With rule 90 from one site, the number of sites with value 1 jumps up and down: it is "
        "2 to the power of the number of binary digits 1 of the time step, and drops back to 2 "
        "at every power of two.",
        "Start from a random line. The series 'density' shows whether the rule forgets the "
        "starting density: rules 18 and 146 go to 1/4 and rule 182 to 3/4 from any starting "
        "density.",
        "The series 'sites changed': 0 means the line has frozen and the run ends.",
        "Compare a ring with an open chain of the same length: the source reports no important "
        "difference.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source says about the chosen rule number and starting density."""
    rule = spec.rule
    if not isinstance(rule, NeighbourhoodTableRule):
        return []
    try:
        number = int(float(p[rule.rule_number]))
        density = float(p[rule.density])
        table = results.automaton_table(number)
        one_step = results.automaton_density_after_one_step(number, density)
    except (ValueError, TypeError, KeyError):
        return []
    digits = format(number, "08b")
    out = [f"Rule {number} is the table {digits}: the neighbourhoods "
           + ", ".join(f"{k:03b}" for k in range(7, -1, -1) if table[k])
           + " give 1 and all others give 0." if table.any() else
           f"Rule {number} is the table {digits}: every neighbourhood gives 0."]
    if results.automaton_is_legal(number):
        out.append("This is one of the 32 rules the source calls legal: a line of zeros stays as "
                   "it is, and the rule does not tell left from right.")
    else:
        why = []
        if table[0]:
            why.append("a line of zeros does not stay as it is (000 gives 1), so empty regions "
                       "flash between 0 and 1")
        if table[4] != table[1] or table[6] != table[3]:
            why.append("it tells left from right, so patterns can drift sideways")
        out.append("The source calls this rule illegal: " + "; and ".join(why) + ". It runs all "
                   "the same (the source shows such rules in its Fig. 7).")
    if results.automaton_is_additive(number):
        out.append("The rule is additive: the evolution of two starting lines added modulo two "
                   "is the sum modulo two of their evolutions (Eq. 2.2 of the source).")
    out.append(f"From a random start with density {density:.3g}, the density after one step is "
               f"{one_step:.4g} on a ring (Eq. 3.1 of the source and its extension to any "
               "density). Later steps are not given by such a formula, because the rule makes "
               "neighbouring sites depend on each other.")
    if number in _LIMITS:
        out.append(f"Stated by the source for rule {number} from a random start: {_LIMITS[number]}.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run before it starts and is found only when the engine
    prepares the run (a network that is not a ring or an open chain numbered
    along the line), as sentences for the check an interface makes.  Empty for
    every other model."""
    if not isinstance(rule, NeighbourhoodTableRule):
        return []
    from .engines.e1_automaton import line_of

    if getattr(graph, "kind", "none") != "static" or getattr(graph, "directed", False):
        return []  # reported by the general check of the network
    try:
        line_of(graph)
    except ValueError as exc:
        text = str(exc)
        return [text[:1].upper() + text[1:] + "."]
    return []
