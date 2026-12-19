"""Explanations for the models of batch B08 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b07`; each
function returns ``None`` for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    AdaptiveDynamicsRule,
    AdaptiveOscillatorRule,
    BiasedAssimilationRule,
    CoverageControlRule,
    HipsterDelayRule,
    HitchhikingRule,
    InertialSpinRule,
    ModelSpec,
    StefanIceRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HitchhikingRule):
        s, c = _sym(spec, rule.s_param), _sym(spec, rule.c_param)
        lines = [
            f"A favourable new allele B appears on one chromosome and spreads, because carrying it gives "
            f"an advantage {s}.",
            "A neutral pair of alleles A and a sits nearby. The new chromosome happens to carry a, so "
            "while B spreads, a is carried with it and A is pushed out.",
            f"Recombination between the two spots, at rate {c}, lets A move onto B chromosomes, which is "
            "the only thing that saves it.",
        ]
        if rule.diploid:
            lines.append("Individuals carry two chromosomes, and how fast B spreads depends on whether it "
                         "shows its effect in a carrier (its dominance).")
        return lines
    if isinstance(rule, CoverageControlRule):
        lines = [
            "Sensors are spread over a square region where some places matter more than others, given "
            "by a bell-shaped density.",
            "Each sensor takes charge of the ground that is closer to it than to any other sensor (its "
            "Voronoi cell).",
        ]
        if rule.discrete:
            lines.append("Each step every sensor jumps part of the way to the centre of mass of its own "
                         "cell, and the cells are then redrawn.")
        else:
            lines.append("Each sensor moves steadily towards the centre of mass of its own cell, and the "
                         "cells are redrawn as they go.")
        lines.append("The team stops moving when every sensor sits at the centre of its own cell.")
        return lines
    if isinstance(rule, BiasedAssimilationRule):
        b = _sym(spec, rule.bias_param)
        if rule.environment:
            return [
                "One person holds an opinion between 0 and 1 and keeps meeting the same mix of views "
                "from the world around them.",
                f"They take evidence that agrees with them more seriously than evidence that does not, "
                f"the more so the larger the bias {b}.",
                "A strongly biased person is driven to one extreme or the other; a weakly biased one "
                "settles at a middling view.",
            ]
        if rule.flocking:
            return [
                "Two groups start with opposite opinions.",
                "Each round everyone moves part of the way towards the average opinion of the "
                "population, so the group converges.",
            ]
        return [
            "Two groups start with opposite opinions. People mostly talk to their own group, and less "
            "often across the divide.",
            f"Each round everyone takes a weighted average of their neighbours' opinions, but counts "
            f"what agrees with them more heavily, the more so the larger the bias {b}.",
            "With enough bias the two groups end up at opposite extremes; with little bias they meet "
            "in the middle.",
        ]
    if isinstance(rule, HipsterDelayRule):
        q, tau = _sym(spec, rule.q_param), _sym(spec, rule.delay_param)
        return [
            f"A share {q} of the population are anti-conformists, who want to do the opposite of the "
            "crowd; the rest want to follow it.",
            f"Nobody sees the current trend. They see what the crowd was doing a time {tau} ago, and "
            "react to that.",
            "The mean choice of the whole population is the trend everyone reacts to, and each group "
            "drifts towards its own preferred side of it.",
        ]
    if isinstance(rule, AdaptiveOscillatorRule):
        eps, w0 = _sym(spec, rule.eps_param), _sym(spec, rule.omega_init_param)
        shape = "relaxation oscillator, whose sharp waveform also carries multiples of its own rhythm," \
            if rule.van_der_pol else "smooth oscillator"
        return [
            f"One {shape} runs beside a rhythm it is given, coupled to it with strength {eps}.",
            "A push that arrives while the oscillator is swinging forward speeds it up, and a push on "
            "the way back slows it down.",
            f"The oscillator nudges its own natural frequency, which starts at {w0}, by the same "
            "amount, so over many cycles it drifts towards the frequency of the rhythm and stops when "
            "the two agree.",
            "Because the nudges change the oscillator itself and not just its phase, the frequency "
            "stays where it ended up once the rhythm is taken away.",
        ]
    if isinstance(rule, InertialSpinRule):
        nc, chi = _sym(spec, rule.neighbours_param), _sym(spec, rule.inertia_param)
        if rule.vicsek:
            return [
                f"Every particle flies at a fixed speed and turns straight towards the average "
                f"heading of its {nc} nearest neighbours, which is the Vicsek rule.",
                "A turn has no inertia here, so a particle that is pulled around stops turning the "
                "moment its neighbours agree with it again.",
                "One particle turning therefore disturbs only the few around it, and the disturbance "
                "dies where it started.",
            ]
        return [
            f"Every particle flies at a fixed speed, and the pull of its {nc} nearest neighbours does "
            "not change its heading directly: it changes how fast the particle is turning.",
            f"How fast it is turning carries over from one moment to the next, the more so the larger "
            f"the inertia {chi}, and friction bleeds it away slowly.",
            "So a particle dragged around by its neighbours keeps turning, and passes the turn on to "
            "the particles beyond it.",
            "One particle's turn therefore travels through the group as a wave at a definite speed, "
            "and the whole flock turns together.",
        ]
    if isinstance(rule, AdaptiveDynamicsRule):
        d, m = _sym(spec, rule.difference_param), _sym(spec, rule.patches_param)
        return [
            f"Offspring are scattered over {m} patches, and each patch favours a different trait "
            f"value, the patches differing by {d}; every patch fills to capacity, so success is "
            "always relative to whoever else landed there.",
            "Each generation the numbers of every trait value present are worked out from who wins "
            "space in which patch, and now and then a mutant appears a small step from a parent.",
            "A mutant spreads if it grows while rare against the residents, so the population creeps "
            "uphill on a landscape that its own make-up keeps reshaping.",
            "Where the slope vanishes the population may sit still, or may be at the bottom of a "
            "valley it was drawn into, in which case it splits and the two branches move apart.",
        ]
    if isinstance(rule, StefanIceRule):
        a = _sym(spec, rule.cold_param)
        when = "rises from freezing to its coldest and eases back over a winter" if rule.winter \
            else f"is held {a} degrees below freezing"
        return [
            f"Water at its freezing point lies under a layer of ice whose surface {when}.",
            "Cold travels down through the ice by conduction, and the ice already there has to be "
            "chilled on the way, so the temperature does not fall in a straight line.",
            "At the lower face the arriving cold freezes new ice, which gives off latent heat, so the "
            "face moves down exactly as fast as that heat can be carried away.",
            "Every centimetre added makes the next one slower, so the depth follows the square root "
            "of the cold the winter has delivered so far.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look for in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HitchhikingRule):
        return [
            "the neutral allele A falling away as the favourable allele sweeps; the results give its "
            "final share of the chromosomes, which Eq. 8 predicts.",
        ]
    if isinstance(rule, CoverageControlRule):
        return [
            "the cost falling at every step and the largest distance to a centroid going to zero; the "
            "sensors' final places are in the run's events.",
        ]
    if isinstance(rule, BiasedAssimilationRule):
        if rule.environment:
            return ["the opinion heading for an extreme or for the threshold of Eq. 2.5, depending on "
                    "whether the bias is above or below 1."]
        return [
            "the two islands' mean opinions separating or meeting, and the disagreement index rising "
            "or falling with them.",
        ]
    if isinstance(rule, HipsterDelayRule):
        return [
            "the mean choice: it dies away for a short delay, and past the critical delay of Eq. 5 it "
            "swings back and forth for good, with the two groups always on opposite sides.",
        ]
    if isinstance(rule, AdaptiveOscillatorRule):
        return [
            "final_frequency is what the oscillator has learned, and "
            "distance_to_nearest_component says which beat of the input it settled on.",
            "measured_frequency is the frequency it actually swings at over the second half of the "
            "run, read off its zero crossings; for the relaxation variant that differs from the "
            "learned parameter, which only sets the rhythm indirectly.",
            "late_frequency_spread is the ripple left in the frequency, which grows with the "
            "coupling, so a fast learner is a less precise one.",
            "frequency_change says how far the run moved, and stays small when the oscillator starts "
            "near the boundary between two beats of the input.",
        ]
    if isinstance(rule, InertialSpinRule):
        return [
            "turning_share is the share of the flock that followed the initiator, and spread_ratio "
            "says whether the flock held its shape while doing so.",
            "front_speed is the speed of the turning front, read off the propagation curve, and "
            "front_is_linear says how straight that curve is: a straight curve means the turn "
            "travels as a wave rather than seeping outwards.",
            "predicted_front_speed is the speed Eq. 50 gives for these parameters; the measured "
            "front is slower, but moves with it as the alignment and inertia change.",
            "damping_ratio against overdamped_threshold is the test of Section V for which regime "
            "the run is in, and polarisation_before_the_turn says whether the flock was ordered "
            "when the initiator started.",
        ]
    if isinstance(rule, AdaptiveDynamicsRule):
        return [
            "branches counts the separate branches of the tree, which is the outcome to read first: "
            "one generalist, a pair, or a specialist per patch.",
            "singular_is_ess and ess_condition say which side of the boundary of Eq. B7 the run is "
            "on, that is, whether the singular strategy is a resting point or a branching point.",
            "branching_generation is when the first split happened, and is absent when none did.",
            "lowest_branch and highest_branch are where the outermost branches ended up, which can "
            "be compared with the patch optima, and strategies counts the near-neutral variants "
            "those branches are made of.",
        ]
    if isinstance(rule, StefanIceRule):
        return [
            "thickness against cold_sum is the law itself: the thickness squared rises in step with "
            "the cold sum, whatever order the cold days came in.",
            "growth_constant is the constant of the similarity solution, read from the late slope of "
            "the thickness squared, so it does not depend on the thickness the run started from.",
            "straight_profile_thickness is what the straight-line approximation gives, and "
            "straight_profile_ratio how much it overstates: a few percent, growing with the cold.",
            "cold_held_in_the_ice against cold_spent_on_freezing is why that approximation works at "
            "all, and surface_gradient against face_gradient shows the steeper fall at the top.",
        ]
    return None
