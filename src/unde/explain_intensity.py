"""Explanations for two models run by engine E5 without a network: the
reinforced Poisson process (PM-143) and the Hawkes intensity process (PM-145).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.  PM-143 shares its rule kind with the
long-term citation model (PM-196) and is told apart by its forecast fields.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic_intensity as results
from .spec import AgeingAttachmentRule, IntensityRecursionRule, ModelSpec


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def _forecasting(rule: Any) -> bool:
    return isinstance(rule, AgeingAttachmentRule) and bool(rule.observe_at)


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if _forecasting(rule):
        lam, mu, sigma, m = (_sym(spec, x) for x in (rule.fitness, rule.immediacy, rule.longevity,
                                                    rule.attractiveness))
        at, later = _sym(spec, rule.observe_at), _sym(spec, rule.predict_at)
        return [
            "The model follows one item (a paper, a post) and the times at which it receives "
            "attention (a citation, a share). There is no network.",
            "The rate at which the next event arrives is the product of three things.",
            f"Fitness {lam}: how attractive the item is in itself.",
            f"Attention so far plus {m}: the more attention an item has, the more it gets (the rich "
            f"get richer). Every item starts as if it already had {m}.",
            "Ageing: a factor that depends on the item's age, rising at first and then fading. It is "
            f"a log-normal curve: the logarithm of the age has mean {mu} and standard deviation {sigma}.",
            "Because of the ageing the attention dries up: the total an item ever receives is finite, "
            "and the run ends by itself when no further event will come. A very fit item gets a "
            "great deal of attention and its run may stop at the step limit first.",
            f"At the observation time {at} the method of the source is applied to the events seen "
            f"so far. It estimates the fitness as the number of events divided by the exposure the "
            f"item has had, and predicts the count at the later time {later} in two ways: from that "
            f"estimate alone, and by averaging over what the fitness could be, starting from a "
            f"prior belief (a gamma distribution with shape {_sym(spec, rule.prior_shape)} and rate "
            f"{_sym(spec, rule.prior_rate)}).",
            "The estimate takes the ageing curve as known. The source also fits the curve to each item.",
        ]
    if isinstance(rule, IntensityRecursionRule):
        mu, big_c, c, theta = (_sym(spec, x) for x in (rule.sensitivity, rule.kernel_scale,
                                                      rule.kernel_cutoff, rule.kernel_exponent))
        return [
            "The model follows one item (a video) and the expected number of times it is viewed in "
            "each time step (a day). There is no network, and nothing is random: the model describes "
            "the average of a process in which every view can set off later views.",
            "Views in a step come from two places.",
            f"From outside: each unit of promotion in that step (a share, a tweet) brings {mu} views. "
            f"Promotion that was not observed is added as a single shock {_sym(spec, rule.shock)} at "
            f"step 0 and a constant {_sym(spec, rule.background)} at every later step.",
            "From earlier views: the views of every earlier step add to the present ones, the less "
            f"the longer ago they were. The views of a step that lies s steps back are multiplied by "
            f"{big_c} (s + {c})^-(1 + {theta}).",
            "If the weights of all lags add up to less than 1, each burst of promotion is followed by "
            "a finite number of views and the item is below its critical point. If they add up to "
            "more than 1, views feed on themselves and grow without end.",
            "A run has no end of its own. It stops at the step limit (120 steps unless set), or with "
            "'size-limit' when the numbers become too large or the history longer than 100,000 steps.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if _forecasting(rule):
        return [
            "The number of events over time, next to its expected value for the fitness chosen.",
            "From the events up to the observation time: how many there were, the estimated fitness, "
            "and the two predictions of the count at the prediction time, the second with its "
            "standard deviation.",
            "The count the run itself has at the prediction time. Across many runs the Bayesian "
            "prediction is right on average when the fitness of each run is drawn from the prior; "
            "the prediction from the estimate alone is often far off when few events were seen.",
        ]
    if isinstance(rule, IntensityRecursionRule):
        return [
            "The expected views in each step, split into the part that comes from outside in that "
            "step and the part set off by earlier steps, and the total so far.",
            "The endogenous response: the total number of views that follow one view brought from "
            "outside, itself included, summed over 10,000 steps as in the source.",
            "Runs with different seeds are identical.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if _forecasting(rule):
        assert isinstance(rule, AgeingAttachmentRule)
        lam, m = float(p[rule.fitness]), float(p[rule.attractiveness])
        mu, sigma = float(p[rule.immediacy]), float(p[rule.longevity])
        at, later = float(p[rule.observe_at]), float(p[rule.predict_at])
        if lam < 700.0 and sigma > 0 and 0 < at < later:
            seen = m * math.expm1(lam * float(results.rpp_relaxation_cdf(at, mu, sigma)))
            then = m * math.expm1(lam * float(results.rpp_relaxation_cdf(later, mu, sigma)))
            out.append(f"Expected events: {seen:.4g} by the observation time, {then:.4g} by the "
                       f"prediction time and {m * math.expm1(lam):.4g} over the item's whole life "
                       "(the source's Eq. 8 started from time 0).")
        alpha, beta = float(p[rule.prior_shape]), float(p[rule.prior_rate])
        if alpha > 0 and beta > 0:
            out.append(f"The prior belief about the fitness has mean {alpha / beta:.4g} and standard "
                       f"deviation {math.sqrt(alpha) / beta:.4g}; the fitness chosen is {lam:.4g}.")
    if isinstance(rule, IntensityRecursionRule):
        scale, cutoff, exponent = (float(p[x]) for x in (rule.kernel_scale, rule.kernel_cutoff,
                                                         rule.kernel_exponent))
        if cutoff > 0 and exponent > 0:
            total = results.hip_kernel_sum(scale, cutoff, exponent)
            out.append(f"The weights of all lags add up to {total:.4g}; the critical value is 1. In "
                       f"continuous time the same kernel has the branching factor "
                       f"{results.hip_branching_factor(scale, cutoff, exponent):.4g} (the source's "
                       "n = C / (θ c^θ)).")
            response = results.hip_endogenous_response(scale, cutoff, exponent)
            if total < 1.0:
                out.append(f"Below the critical point: one view brought from outside is followed by "
                           f"{1.0 / (1.0 - total):.4g} views in all, itself included "
                           f"({response:.4g} of them within 10,000 steps).")
            else:
                out.append("At or above the critical point: views grow without end. The endogenous "
                           f"response summed over 10,000 steps, as in the source, is {response:.4g}.")
    return out
