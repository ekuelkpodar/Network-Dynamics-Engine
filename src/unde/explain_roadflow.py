"""Plain-language explanation of the second-order traffic flow model of Aw
and Rascle (PM-280).  Hooked into :mod:`unde.explain`; each function returns
``None`` (or nothing) for rules that are not this module's.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic_roadflow as results
from .spec import ModelSpec, RoadRiemannRule


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, RoadRiemannRule):
        return None
    return [
        "The model describes traffic on one long road, not on a network. At every point of the "
        "road it follows two numbers: the density ρ (how many cars per stretch of road) and the "
        "velocity v of the cars there.",
        "Cars are neither created nor lost: the density of a stretch changes only by cars "
        "driving in at the back and out at the front.",
        "Every driver carries a second quantity along: w = v + ρ^γ, the own velocity plus a "
        "'pressure' that grows with the density. Along the path of a car w does not change. So "
        "a driver who finds the density around the car rising slows down by exactly as much as "
        "the pressure rises, and speeds up when it falls.",
        "Because drivers respond to what they drive into, and not to what is behind them, no "
        "wave travels faster than the cars themselves.",
        "The run starts from the situation the source studies: uniform traffic of density ρ₋ and "
        "velocity v₋ on the back half of the road meets uniform traffic of density ρ₊ and "
        "velocity v₊ on the front half. Two waves form at the meeting point: a first wave that "
        "changes the velocity of the cars from behind to that of the cars ahead (a sharp shock "
        "if they have to brake, a widening fan if they can speed up), and in front of it the "
        "boundary between the two groups of cars, which travels with the cars at v₊.",
        "The computation cuts the road into cells that each hold an average density and an "
        "average of ρ·w. In every step the exact solution for the meeting of two uniform states "
        "is worked out between every pair of neighbouring cells, and the cars and the ρ·w that "
        "cross the cell boundary during the step are moved over (the Godunov scheme). This "
        "smears sharp fronts over a few cells; more cells give sharper fronts.",
        "Time is continuous and has no units. A run ends by itself after cells / 2 "
        "steps, before anything that started in the middle can have reached an end of the "
        "road; no time limit is needed. Nothing is random: every run with the same values is "
        "the same.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, RoadRiemannRule):
        return None
    return [
        "The node values 'density' and 'velocity' along the road (one value per cell, from the "
        "back to the front) next to 'exact_density' and 'exact_velocity', the exact solution at "
        "the same time.",
        "Braking (v₊ below v₋): a zone of dense traffic at velocity v₊ grows between a shock "
        "at its back and the boundary between the two groups of cars at its front. The shock "
        "can move backwards along the road although all cars drive forwards.",
        "Speeding up (v₊ above v₋): the cars from behind thin out in a fan. If v₊ is above "
        "v₋ + ρ₋^γ they can never catch up and a stretch of empty road opens.",
        "The largest density and the largest velocity: they stay below the bounds given in the "
        "scalars 'density_bound' and 'velocity_bound' whatever happens.",
        "The distance of the density from the exact solution: it grows at first as the fronts "
        "are smeared and is smaller with more cells.",
        "The scalar 'cars_unaccounted': the cars on the road minus what drove in and out at the "
        "ends. It is zero up to rounding.",
        "Just behind the boundary between the two groups the computed velocity can differ "
        "slightly from v₊ over a few cells: an artefact of averaging over cells, not of the "
        "model.",
    ]


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's solution of the Riemann problem says about the chosen values."""
    rule = spec.rule
    if not isinstance(rule, RoadRiemannRule):
        return []
    try:
        gamma = float(p[rule.gamma])
        data = (float(p[rule.rho_left]), float(p[rule.v_left]), float(p[rule.rho_right]),
                float(p[rule.v_right]), gamma)
        case = results.aw_rascle_case(*data)
        if case == 0:
            return []
        rho_0, v_0 = results.aw_rascle_middle_state(*data)
        waves = results.aw_rascle_waves(*data)
        bounds = results.aw_rascle_invariant_region(*data)
    except (ValueError, TypeError, KeyError, OverflowError):
        return []  # refused by the parameter check; nothing to say
    out = []
    if case == 1 and math.isnan(waves["shock"]):
        out.append("Both sides drive at the same velocity: only the boundary between the two "
                   f"groups of cars moves, at velocity {_fmt(waves['contact'])} (the source's "
                   "contact discontinuity).")
    elif case == 1:
        way = "backwards" if waves["shock"] < 0.0 else "forwards"
        out.append(f"The source's Case 1 (braking): a shock at speed {_fmt(waves['shock'])} "
                   f"({way}), behind it the left state, ahead of it traffic of density "
                   f"{_fmt(rho_0)} at velocity {_fmt(v_0)}, up to the boundary between the two "
                   f"groups of cars, which moves at {_fmt(waves['contact'])}.")
    elif case == 2:
        out.append(f"The source's Case 2 (speeding up): a fan between the speeds "
                   f"{_fmt(waves['fan_tail'])} and {_fmt(waves['fan_head'])}, ahead of it traffic "
                   f"of density {_fmt(rho_0)} at velocity {_fmt(v_0)}, up to the boundary between "
                   f"the two groups of cars, which moves at {_fmt(waves['contact'])}.")
    elif case == 3:
        out.append(f"The source's Case 3: the cars ahead are faster than the cars behind can "
                   f"ever get (v₋ + ρ₋^γ = {_fmt(waves['fan_head'])}). A fan between the speeds "
                   f"{_fmt(waves['fan_tail'])} and {_fmt(waves['fan_head'])} thins out to an "
                   f"empty road, which reaches up to the last of the cars ahead at "
                   f"{_fmt(waves['contact'])}.")
    elif case == 4:
        out.append(f"The source's Case 4 (an empty road ahead): the cars spread into it in a "
                   f"fan between the speeds {_fmt(waves['fan_tail'])} and "
                   f"{_fmt(waves['fan_head'])}. The first car reaches the velocity v₋ + ρ₋^γ = "
                   f"{_fmt(waves['fan_head'])}, which depends on the starting density: the "
                   "source names this as the one drawback of the model without relaxation.")
    else:
        out.append(f"The source's Case 5 (an empty road behind): the cars drive on unchanged; "
                   f"their last car moves at {_fmt(waves['contact'])}.")
    out.append(f"Whatever happens, the velocity stays between 0 and "
               f"{_fmt(bounds['largest_velocity'])} and the density between 0 and "
               f"{_fmt(bounds['largest_density'])} (the source's invariant region, Eq. 4.4).")
    low = 0.05 * max(data[0], data[2])
    if 0.0 < min(data[0], data[2]) <= low:
        out.append("One side is nearly empty. The source shows that the solution then depends "
                   "very strongly on the velocity given to the few cars there (its Sec. 4): a "
                   "small change of the data can change the waves completely.")
    return out

