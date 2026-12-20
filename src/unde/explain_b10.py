"""Explanations for the models of batch B10 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b09`; each
function returns ``None`` for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    BudwormRule,
    DaisyworldRule,
    ModelSpec,
    ProgressiveCollapseRule,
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
    if isinstance(rule, ProgressiveCollapseRule):
        lam = _sym(spec, rule.compaction_param)
        mu, h = _sym(spec, rule.density_param), _sym(spec, rule.story_param)
        w_f, z0 = _sym(spec, rule.crush_energy_param), _sym(spec, rule.start_depth_param)
        lines = [
            f"The tower is smeared into a vertical line carrying {mu} of mass for every metre of "
            f"height, cut into storeys {h} tall.",
            f"Each storey absorbs {w_f} of energy as it is crushed, and ends up squashed to the "
            f"fraction {lam} of its original height.",
            f"A crushing front starts {z0} below the top, where the storey that failed is "
            "weaker than the rest, and runs downward.",
            "Everything above the front falls together: the intact block and the rubble it has "
            "already made. The front picks up each storey it passes, so the falling mass grows "
            "as it goes, which is why the front cannot easily be stopped.",
            "The front stops only if the weight above it is smaller than what the next storey "
            "can resist. Nothing else arrests the collapse, however strong the columns are.",
            "When the front reaches the ground the second phase begins. The rubble is now a heap "
            "standing still, and the front turns round and eats upward into the block that is "
            "still falling.",
            "In that second phase the mass above the front shrinks instead of growing, so the "
            "front slows down, and while the storeys still resist it never quite reaches the "
            "top.",
        ]
        if rule.demolition:
            lines.append("Here the first phase is skipped: the bottom storey is taken out at "
                         "rest, as in a demolition, and only the upward phase is run.")
        elif rule.crush_down_only:
            lines.append("Here the run stops when the front reaches the ground, at the end of "
                         "the first phase.")
        return lines
    if isinstance(rule, DaisyworldRule):
        gamma = _sym(spec, rule.death_param)
        opt = _sym(spec, rule.optimum_param)
        a_b, a_w = _sym(spec, rule.albedo_black_param), _sym(spec, rule.albedo_white_param)
        a_g, lift = _sym(spec, rule.albedo_ground_param), _sym(spec, rule.insulation_param)
        lines = [
            f"A planet is covered by bare ground of albedo {a_g} and by two kinds of daisy, dark "
            f"ones of albedo {a_b} and pale ones of albedo {a_w}.",
            f"Both kinds grow fastest at {opt} and not at all more than about seventeen degrees "
            f"either side of it, and both die at the rate {gamma}. Nothing distinguishes them "
            "but their colour.",
            "The planet's albedo is the average of the three, weighted by area, and that albedo "
            "sets how much sunlight the planet keeps and so how warm it is.",
            f"Each patch then sits {lift} degrees away from the planetary temperature for every "
            "unit its own albedo falls below the planet's, so the dark daisies are warmer than "
            "their planet and the pale ones cooler.",
            "That is the whole loop. A cool planet favours the dark daisies, which warm it; a "
            "warm planet favours the pale ones, which cool it.",
            "The run turns the sun up a little at a time and lets the areas settle at each "
            "brightness, so each row is a steady state, not a moment in a transient.",
        ]
        if rule.black_only:
            lines.append("Here only the dark daisies are allowed. Give them the albedo of the "
                         "bare ground and the feedback disappears altogether.")
        elif rule.white_only:
            lines.append("Here only the pale daisies are allowed.")
        if rule.cooling:
            lines.append("Here the sun is dimmed instead of brightened, which does not retrace "
                         "the same path.")
        if rule.quartic:
            lines.append("Here each patch temperature is taken from the fourth-power balance "
                         "rather than from the straight-line approximation to it.")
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
    if isinstance(rule, ProgressiveCollapseRule):
        return [
            "tower top: the height of the top of the building. It falls almost as fast as a "
            "stone would, and flattens out at the height of the rubble heap.",
            "times_free_fall: the duration against a free fall from the same height. Crushing "
            "every storey on the way down costs surprisingly little time.",
            "arrested: whether the front stopped. Raise the crushing energy a storey and watch "
            "for the value at which this turns true; the tower top then barely moves.",
            "crush_down_time against duration: how much of the collapse is the first phase. "
            "Almost all of it, because the second phase has only the rubble height to cover.",
            "weight_at_start against force_at_start: the comparison the whole model turns on. "
            "If the first is the larger, the collapse begins.",
        ]
    if isinstance(rule, DaisyworldRule):
        return [
            "effective temperature against lifeless temperature: the first is nearly flat while "
            "daisies are present and the second climbs steadily. That gap is the whole point.",
            "black area and white area: the dark ones come first, the pale ones take over, and "
            "the crossing is where the sun is bright enough to suit neither alone.",
            "bare ground: the same fraction at every brightness where both kinds live, which is "
            "what the closed form predicts.",
            "black temperature and white temperature: fixed at their two values while both kinds "
            "coexist, however bright the sun.",
            "the slope of the effective temperature in that range: slightly downward, so the "
            "planet cools as its sun brightens.",
            "temperature_span_with_life against temperature_span_without_life: the regulation, "
            "in one number.",
        ]
    return None
