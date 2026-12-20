"""Explanations for the models of batch B10 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b09`; each
function returns ``None`` for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    BudwormRule,
    ModelSpec,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, BudwormRule):
        r_b, cap = _sym(spec, rule.budworm_growth_param), _sym(spec, rule.capacity_param)
        beta, half = _sym(spec, rule.predation_param), _sym(spec, rule.half_density_param)
        r_s, k_s = _sym(spec, rule.surface_growth_param), _sym(spec, rule.surface_capacity_param)
        r_e, k_e = _sym(spec, rule.energy_growth_param), _sym(spec, rule.energy_capacity_param)
        eat = _sym(spec, rule.consumption_param)
        lines = [
            "Three quantities move at once: the budworm, the branch surface of the forest, and "
            "an energy reserve the trees hold, which stands in for their foliage.",
            f"The budworm grows at {r_b} towards {cap} larvae a branch, so a bigger forest can "
            "carry a bigger population.",
            f"Birds eat the budworm. They take at most {beta} a year however many there are, and "
            f"reach half of that at {half} larvae a branch, so they press hardest on a sparse "
            "population and are swamped by a dense one.",
            "That is the whole trick: because the half-saturation density rises with the forest, "
            "a young forest saturates the birds at a low density and they hold the budworm down, "
            "while a grown forest does not.",
            f"The branch surface grows at {r_s} towards {k_s}, but scaled down by how far the "
            "reserve has fallen below its own capacity, so trees that have been stripped lose "
            "surface instead of gaining it.",
            f"The reserve grows at {r_e} towards {k_e} and each larva eats {eat} of it a year, so "
            "an outbreak empties it in two or three years.",
        ]
        if rule.fixed_forest:
            lines.append("Here the forest is frozen where it started: only the budworm equation "
                         "is stepped, which shows what the budworm would settle on at that "
                         "stage of the forest.")
        elif rule.regenerating:
            threshold = _sym(spec, rule.energy_threshold_param)
            lines.append(f"Here both the carrying capacity and the eating are damped once the "
                         f"reserve falls below {threshold}, so the reserve never runs out, the "
                         "forest comes back, and outbreak follows outbreak.")
        else:
            lines.append("Nothing brings the reserve back once it is gone, so the run follows "
                         "one outbreak and stops when the forest collapses.")
        return lines
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look for in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, BudwormRule):
        return [
            "budworm per branch: flat and tiny for three decades, then two orders of magnitude "
            "in about two years. That jump is the whole model.",
            "largest_surface_fraction: how far the forest got before the outbreak caught it. "
            "The outbreak arrives at a particular size of forest, not at a particular year.",
            "scaled_growth_at_largest_forest against upper_fold: the outbreak is the moment the "
            "first of these passes the second and the quiet equilibrium stops existing.",
            "consumption_ratio: above a quarter the trees cannot hold a balance against a full "
            "outbreak, so the forest has to collapse.",
            "mean_period in the regenerating variant: how long the forest takes to grow back to "
            "the size at which the birds lose their grip again.",
        ]
    return None
