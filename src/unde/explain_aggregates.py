"""Plain-language explanation of the Yule–Simon process (PM-259).  Hooked into
:mod:`unde.explain`; each function returns ``None`` (or nothing) for every
other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_aggregates as closed
from .spec import ModelSpec, ProportionalGrowthRule


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, ProportionalGrowthRule):
        return None
    return [
        "There is no network. A collection grows by one unit at a time, and every unit belongs to a "
        "class. In the source's first example the collection is a text, a unit is one word written, "
        "and a class is one distinct word of the vocabulary.",
        "The run starts with one unit, alone in its class.",
        "Each step adds one unit. With probability α it starts a new class (a word not used "
        "before).",
        "Otherwise the new unit joins an existing class. The class is picked by taking one of the "
        "units already there, each equally likely, and joining its class. A class that holds twice "
        "as many units is therefore twice as likely to grow: growth in proportion to size.",
        "Large classes thus grow fastest, while new classes keep arriving with one unit each. After "
        "many steps the fractions of classes of size 1, 2, 3, ... settle to fixed values, and the "
        "number of classes of a given size falls off as a power of that size.",
        "The process has no end of its own: the run stops at the step limit (100,000 units unless "
        "another limit is given). No time limit is needed; a time limit, if given, is a limit on "
        "the number of units. A run that reaches 10 million units ends there with the reason "
        "size-limit.",
        "The source proves its results under a weaker assumption (only the total chance of all "
        "classes of one size is fixed, not which of them grows); the rule run here, in which each "
        "class grows in proportion to its own size, is the one case the source states completely.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, ProportionalGrowthRule):
        return None
    return [
        "classes: the number of classes so far. It grows by about α per unit, so classes_per_unit "
        "is close to α.",
        "share_size_1, share_size_2, share_size_3: the fractions of the classes that hold exactly "
        "1, 2 and 3 units. They settle quickly; the source's Table 1 gives their limits (for small "
        "α about one half, one sixth and one twelfth).",
        "largest_class: the size of the largest class. It keeps growing with the collection, more "
        "slowly the larger α is.",
        "class_size (stored with a single run): the size of every class. Counting the classes of "
        "each size and plotting the counts against size on logarithmic axes gives a nearly straight "
        "line, of slope -(ρ + 1) with ρ = 1/(1 - α).",
        "In the live series, 'classes of size 1' to 'classes of size 3' are numbers of classes, not "
        "fractions. Long runs keep only every 2nd, 4th, ... point of the series.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """The limiting shares and the tail exponent for the chosen α."""
    if not isinstance(spec.rule, ProportionalGrowthRule):
        return []
    alpha = float(p[spec.rule.entry])
    if not 0.0 < alpha < 1.0:
        return []
    rho = closed.yule_simon_rho(alpha)
    one, two, three = closed.yule_simon_shares(alpha, 3)
    out = [
        f"With α = {alpha:.3g} the source's parameter is ρ = 1/(1 - α) = {rho:.3g}. In a long run the "
        f"fractions of classes with 1, 2 and 3 units approach {one:.3f}, {two:.3f} and {three:.3f} "
        "(the source's Eqs. 2.11 and 2.21; its Table 1), and the number of classes with i units "
        f"falls off as i to the power -{rho + 1:.3g} for large i (Eq. 1.5).",
        f"About {alpha:.3g} new classes appear per unit, so the default run of 100,000 steps ends "
        f"with about {1 + alpha * 100_000:,.0f} classes.",
    ]
    if rho > 5.0:
        out.append("With α this large almost every class stays small: the power law is steep and "
                   "only a short stretch of it can be seen in a run.")
    return out
