"""Explanations for three models run by engine E5 without a network: the
renewal-equation epidemic (PM-164), the SEISMIC reshare model (PM-144) and
the long-term citation model (PM-196).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic_popularity as results
from .spec import AgeingAttachmentRule, DelayedOffspringRule, ModelSpec


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, DelayedOffspringRule) and rule.forecast_at:
        p, n0, n, s0, theta = (_sym(spec, x) for x in (rule.rate, rule.first_weight, rule.weight,
                                                      rule.kernel_a, rule.kernel_b))
        return [
            "The model follows one post and the times at which it is reshared. There is no network: "
            "all that is known of a person who shares is how many followers they have.",
            f"The original post is shown to the {n0} followers of its author. Each of them reshares "
            f"it with probability {p}, the infectiousness of the post.",
            "Someone who reshares does so after a reaction time. Reaction times are equally likely "
            f"anywhere in the first {s0} seconds and become rarer after that, falling off as a power "
            f"law with exponent 1 + {theta}; a few are very long.",
            f"Every reshare shows the post to the {n} followers of the resharer, who can reshare it "
            "in the same way, and so on.",
            f"If {p} times {n} is below 1 each reshare causes fewer than one further reshare on "
            "average and the cascade dies out. At 1 or above it can keep growing; the run then "
            "stops at the time limit, if one is set, or at the step limit.",
            f"At the observation time {_sym(spec, rule.forecast_at)} the method of the source is "
            "applied to the reshares seen so far: it estimates the infectiousness from the recent "
            "reshares and the followers they reached, and from it predicts how many reshares the "
            "post will have in the end.",
            "In this implementation the infectiousness stays constant during a run and all resharers "
            "have the same number of followers; the source leaves both to the data.",
        ]
    if isinstance(rule, DelayedOffspringRule):
        sentences = [
            "The model follows the times at which people are infected. There is no network and the "
            "population is taken as unlimited, as at the start of an epidemic: nobody runs out of "
            "people to infect.",
            f"Each infected person infects {_sym(spec, rule.rate)} others on average (the "
            "reproduction number). The actual number is random (Poisson).",
            "Each of these infections happens after a random delay since the person's own infection, "
            "the generation time. It follows a gamma distribution with mean "
            f"{_sym(spec, rule.kernel_a)} and standard deviation {_sym(spec, rule.kernel_b)}.",
            "So the rate of new infections at any moment is the sum, over everyone infected earlier, "
            "of how infectious they are at that moment. This is the renewal equation.",
        ]
        if rule.change_time:
            sentences.append(
                f"From the time {_sym(spec, rule.change_time)} on, the reproduction number is multiplied "
                f"by {_sym(spec, rule.change_factor)}: infections that would happen after that time are "
                "reduced (or increased) accordingly, whoever causes them.")
        sentences.append(
            f"The run starts with {_sym(spec, rule.seeds)} infected at time 0. With a reproduction "
            "number below 1 the outbreak ends by itself. At 1 or above it can grow without end; the "
            "run then stops at the time limit, if one is set, or at the step limit.")
        return sentences
    if isinstance(rule, AgeingAttachmentRule):
        lam, mu, sigma, m = (_sym(spec, x) for x in (rule.fitness, rule.immediacy, rule.longevity,
                                                    rule.attractiveness))
        return [
            "The model follows one paper and the times at which it is cited. There is no network.",
            "The rate at which the next citation arrives is the product of three things.",
            f"Fitness {lam}: how strongly the community responds to this paper.",
            f"Citations so far plus {m}: a paper that is already cited is more visible and gets "
            f"cited more. The added {m} lets a paper without citations get its first one.",
            "Ageing: a factor that depends on the paper's age, rising at first and then fading. It "
            f"is a log-normal curve: the logarithm of the age has mean {mu} and standard deviation "
            f"{sigma}.",
            "Because of the ageing the citations dry up: the total a paper ever receives is finite, "
            "and the run ends by itself when no further citation will come. A very fit paper gets "
            "many citations and its run may stop at the step limit first.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, DelayedOffspringRule) and rule.forecast_at:
        return [
            "The number of posts so far (the original and its reshares) and the number of reshares "
            "already decided but still to come.",
            "The final number of reshares.",
            "From the reshares up to the observation time: how many there were, the estimated "
            "infectiousness, and the predicted final number of reshares. Compare the prediction "
            "with the final number; across many runs their averages agree.",
        ]
    if isinstance(rule, DelayedOffspringRule):
        return [
            "The number of infections so far, and the number already caused but still to come.",
            "The list of infection times. Counted per day they give the incidence curve, which "
            "grows or falls exponentially once the outbreak is established.",
            "Across many runs: how often the outbreak dies out early, and the spread of sizes.",
        ]
    if isinstance(rule, AgeingAttachmentRule):
        return [
            "The number of citations over time, next to the expected number given by the source's "
            "formula.",
            "The final number of citations and the ultimate impact, its expected value.",
            "Across many runs the final numbers vary widely around the ultimate impact.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if isinstance(rule, DelayedOffspringRule) and rule.forecast_at:
        rate, n0, n = float(p[rule.rate]), float(p[rule.first_weight]), float(p[rule.weight])
        if n > 0:
            out.append(f"The critical infectiousness is 1 / {_sym(spec, rule.weight)} = {1.0 / n:.4g}; "
                       f"the value chosen is {rate:.4g}.")
        mean = results.delayed_offspring_final_mean(rate, n0, n)
        if math.isfinite(mean):
            out.append(f"The cascade dies out. It has {mean:.4g} reshares on average (the source's "
                       "Proposition 4.1 at time 0).")
        else:
            out.append("At or above the critical value the cascade can grow without end and the "
                       "source's predictor gives no finite number.")
    elif isinstance(rule, DelayedOffspringRule):
        rate = float(p[rule.rate])
        mean, sd = float(p[rule.kernel_a]), float(p[rule.kernel_b])
        factor = float(p[rule.change_factor]) if rule.change_factor else 1.0
        if rate > 0 and mean > 0 and sd > 0:
            r = results.renewal_growth_rate(rate, mean, sd)
            if rate > 1.0:
                out.append(f"With a reproduction number of {rate:.4g} infections grow as exp(r t) with "
                           f"r = {r:.4g} per unit of time, doubling every {math.log(2.0) / r:.3g} "
                           "(the source's Eq. 12).")
            elif rate < 1.0:
                out.append(f"With a reproduction number of {rate:.4g} every outbreak ends; one index case "
                           f"leads to {1.0 / (1.0 - rate):.4g} infections on average, itself included.")
            else:
                out.append("A reproduction number of exactly 1 is the threshold: outbreaks end, but "
                           "some become very large.")
            if factor != 1.0 and rule.change_time and rate * factor > 0:
                later = results.renewal_growth_rate(rate * factor, mean, sd)
                out.append(f"After the change the reproduction number is {rate * factor:.4g} and the "
                           f"growth rate {later:.4g} per unit of time.")
    if isinstance(rule, AgeingAttachmentRule) and not rule.observe_at:  # with a forecast: explain_intensity
        lam, m = float(p[rule.fitness]), float(p[rule.attractiveness])
        if lam < 700.0:
            out.append(f"Ultimate impact: {results.citation_ultimate_impact(lam, m):.4g} citations on "
                       "average over the paper's lifetime (the source's Eq. 6); it depends on the "
                       "fitness only.")
        out.append(f"Impact time: about {results.citation_impact_time(float(p[rule.immediacy])):.4g} "
                   "units of time (the source's Eq. 7).")
    return out
