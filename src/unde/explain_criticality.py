"""Plain-language explanation of the Olami-Feder-Christensen earthquake
automaton (PM-087).  Hooked into :mod:`unde.explain`; each function returns
``None`` (or nothing) for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

from .spec import ModelSpec, ThresholdReleaseRule


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, ThresholdReleaseRule):
        return None
    return [
        "Every site of a square grid is a block of an earthquake fault. It carries a force, a "
        "number between 0 and the threshold F_th. At the start every force is drawn at random in "
        "that range.",
        "The slow pull: the forces of all blocks rise by the same amount until the largest one "
        "reaches the threshold. This stands for the plates moving; it is done in one go by adding "
        "F_th minus the largest force to every block.",
        "A block at the threshold slips: its force drops to 0 and each of its four neighbours "
        "gains α times the force it had.",
        "With α below 0.25 the four shares add up to less than the force of the slipping block: "
        "the rest is lost. A block on the edge of the grid has fewer neighbours, and what it would "
        "send outwards is lost as well.",
        "Neighbours pushed to the threshold slip in turn, all of them at once, and so on until no "
        "block is at the threshold. This chain reaction is one earthquake; its size is the number "
        "of slips.",
        "Then the slow pull starts again. The pull is taken to be so slow that an earthquake is "
        "over before the forces have risen any further.",
        "One step of a run is one earthquake. A run has no natural end: it stops at the step limit "
        "(10000 earthquakes unless another limit is given). No time limit is needed.",
        "The parameter 'warmup' carries out a number of earthquakes before the run is recorded, so "
        "that the run shows the state the grid organises itself into and not the random start.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, ThresholdReleaseRule):
        return None
    return [
        "The series 'size': most earthquakes are a single slip, a few are very large. After a "
        "long warm-up the sizes follow a power law up to a cutoff set by the size of the grid.",
        "The series 'mean force': from the random start it drifts to a steady level; the drift is "
        "the transient, which lasts very many earthquakes.",
        "The series 'loading', the pull between two earthquakes: long quiet intervals alternate "
        "with earthquakes that follow each other almost at once.",
        "The effect of α: the closer to 0.25, the less force is lost and the more large "
        "earthquakes there are; for small α nearly every earthquake stays local.",
        "The node value 'relaxations': how often each block slipped. Blocks near the edge behave "
        "differently from the interior, because force is lost at the edge.",
        "The scalars 'mean_size' and 'largest_size' over an ensemble, for grids of different "
        "sizes: the largest earthquakes grow with the grid.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source says about the chosen parameters on this lattice."""
    rule = spec.rule
    if not isinstance(rule, ThresholdReleaseRule):
        return []
    try:
        alpha = float(p[rule.alpha])
        warmup = int(float(p[rule.warmup]))
    except (ValueError, TypeError, KeyError):
        return []
    out = [f"Level of conservation 4α = {4 * alpha:.3g}: an interior block that slips passes on "
           f"{100 * 4 * alpha:.3g}% of its force and {100 * (1 - 4 * alpha):.3g}% is lost "
           "(source, Fig. 2 caption and p. 1245)."]
    if alpha == 0.25:
        out.append("α = 0.25 is the conservative case: force is lost only at the edge. The source "
                   "reports the exponent B = 0.22 for it (the probability of an earthquake of "
                   "size E falls as E^-(1+B)).")
    elif alpha == 0.2:
        out.append("For α = 0.20 the source finds a power law with B ≈ 0.91 (the probability of an "
                   "earthquake of size E falls as E^-(1+B)) for grids of side 15 to 50, with a "
                   "cutoff that grows as the side to the power 2.2 (Fig. 3).")
    elif alpha <= 0.05:
        out.append("The source reports a transition near α ≈ 0.05: below it the sizes fall off "
                   "exponentially and earthquakes stay local. With α = 0 no block affects another "
                   "and every earthquake is a single slip.")
    else:
        out.append("The source finds a power law of earthquake sizes for α above about 0.05, with "
                   "an exponent B that falls as α rises: from about 2.5 near the transition to "
                   "0.22 at α = 0.25 (Fig. 2b); B passes 2 near α ≈ 0.07.")
    args = getattr(getattr(graph, "spec", None), "args", {}) or {}
    shape = [int(s) for s in args.get("shape", [])]
    if len(shape) == 2 and shape[0] == shape[1] and 0.05 < alpha:
        out.append(f"Side L = {shape[0]}: at α = 0.20 the source's cutoff scales as L^2.2, which is "
                   f"{shape[0] ** 2.2:.3g} here up to a constant factor.")
    if warmup == 0:
        out.append("With warmup = 0 the run starts from random forces. The power laws belong to "
                   "the state reached after very many earthquakes (of the order of a million on "
                   "a 35 x 35 grid); the source does not say how many it left out.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run before it starts and is found only when the engine
    prepares the run (a network that is not an open two-dimensional lattice, a
    warm-up too long for it), as sentences for the check an interface makes.
    Empty for every other model."""
    if not isinstance(rule, ThresholdReleaseRule):
        return []
    from .engines import engine_for
    from .engines.stepped import SteppedEngine

    engine = engine_for(spec.engine, rule)
    assert isinstance(engine, SteppedEngine)
    if getattr(graph, "kind", "none") not in engine.substrate_kinds:
        return []  # reported by the general check of the network
    if getattr(graph, "directed", False):
        return []  # reported by the general check of the network
    try:
        engine.check_params(spec, p, rule)
    except ValueError:
        return []  # reported by the general parameter check
    try:
        engine._check(spec, graph, p, rule)
    except ValueError as exc:
        text = str(exc).removeprefix(f"{spec.id}: ")
        return [text[:1].upper() + text[1:] + "."]
    return []
