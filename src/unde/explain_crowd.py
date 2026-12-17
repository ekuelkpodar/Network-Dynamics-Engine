"""Plain-language explanation of the q-model of force propagation (PM-320).
Hooked into :mod:`unde.explain`; each function returns ``None`` (or nothing)
for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

from . import analytic
from .spec import LoadPropagationRule, ModelSpec


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, LoadPropagationRule):
        return None
    return [
        "There is no network to choose: the grains sit on a regular lattice of layers that is part of "
        "the model. On the 'fcc' lattice a layer has width x width sites and every site rests on 3 "
        "sites of the layer below; on the 'chain' a layer is a ring of width sites and every site "
        "rests on 2. Every site also carries as many sites as it rests on. The sides are joined, so "
        "there are no walls.",
        "Every grain weighs 1. The load on a grain is its own weight plus what the grains resting on "
        "it pass down. A grain passes all of its load to the grains it rests on, a fraction to each; "
        "the fractions of one grain add up to 1.",
        "The fractions are random, drawn anew for every grain, independently of all other grains. "
        "'uniform': every split of 1 into N non-negative parts is equally likely. 'power': splits "
        "are weighted by the product of the parts, each to the power r - 1, so a larger r gives more "
        "equal parts (r = 1 is 'uniform'). 'two-value': one of the grains below, chosen at random, "
        "gets 1 - (N - 1) q₀ and each of the others gets q₀; with q₀ = 1/N the split is equal, with "
        "q₀ = 0 one grain below gets everything. 'three-piece' (fcc only): with probability p one "
        "grain below gets everything, with probability l one gets nothing and the other two share "
        "uniformly, otherwise 'uniform'.",
        "The run goes down one layer per step and ends at the chosen depth. The top layer is depth 1 "
        "and carries 1 per grain, so the mean load at depth D is D, and the total load of a layer "
        "is exactly the number of its sites times its depth.",
        "Loads are reported relative to the mean load of their layer. The recorded quantities are "
        "the variance of that ratio, its largest value, and the shares of sites above twice and "
        "below half the mean. A single run keeps the load of every site of the last layer.",
        "The run has a natural end (the chosen depth) and needs no time limit.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, LoadPropagationRule):
        return None
    return [
        "The variance of load / mean load against depth: with any fractions other than 0 and 1 it "
        "levels off, so fluctuations stay of the order of the mean however deep the pile.",
        "The loads of the last layer (single run): with 'uniform' fractions their histogram, divided "
        "by the mean, follows N^N v^(N - 1) exp(-N v) / (N - 1)!, an exponential tail.",
        "The 'two-value' fractions with q₀ = 0, the critical case: the variance and the largest load "
        "keep growing with depth, most sites carry little, and a few carry very much (a power law).",
        "The same with a small q₀ above 0: the growth stops; the power law needs q₀ to be exactly 0.",
        "The chain against the fcc lattice at the same fractions: on the chain the variance "
        "approaches its limit much more slowly (as the inverse square root of the depth).",
        "The 'three-piece' fractions against 'uniform': arches (grains that load only one or two "
        "grains below) widen the distribution; at the source's values the variance is about 0.44 "
        "against 1/3.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the closed forms of the source say about the chosen parameters."""
    rule = spec.rule
    if not isinstance(rule, LoadPropagationRule):
        return []
    try:
        lattice, mode = str(p[rule.lattice]), str(p[rule.fractions])
        fan = 2 if lattice == "chain" else 3
        width, depth = int(float(p[rule.width])), int(float(p[rule.depth]))
        r, small = float(p[rule.exponent]), float(p[rule.small])
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    sites = width if lattice == "chain" else width * width
    out = [f"A layer has {sites} sites, each resting on {fan}; the total load at depth {depth} is "
           f"exactly {sites * depth} (exact)."]
    if mode in ("uniform", "power") and (mode == "uniform" or r > 0):
        e = 1.0 if mode == "uniform" else r
        var = analytic.qmodel_load_variance(fan, e)
        above = analytic.qmodel_share_above(2.0, fan, e)
        out.append(f"Deep in the pile load / mean load follows a gamma law of shape {fan * e:.4g} and "
                   f"mean 1: variance {var:.4g}, and {above:.3%} of the sites carry more than twice the "
                   "mean (exact in the limit of large depth; the source's Eq. 2.24 and Sec. II E).")
        if lattice == "chain":
            out.append("On the chain that limit is reached slowly: with uniform fractions the variance "
                       "still falls short of it by 7% at a depth of 1000.")
    elif mode == "two-value":
        if small == 0.0:
            out.append("q₀ = 0 is the critical case: every site passes its whole load to one site below. "
                       f"Loads are whole numbers, {analytic.qmodel_unloaded_share(fan):.3%} of the sites of "
                       "every layer below the top carry only their own weight (exact), and the largest "
                       "loads grow faster than the mean; there is no limiting distribution of load / "
                       "mean load.")
        elif abs(small * fan - 1.0) < 1e-12:
            out.append("q₀ = 1/N is the equal split: every site at depth D carries exactly D.")
        else:
            out.append("With q₀ above 0 the distribution of load / mean load settles at large depth and "
                       "falls off faster than any power law (the source's Sec. II C); no closed form is "
                       "known for it.")
    elif mode == "three-piece":
        out.append("No closed form is known for these fractions. The source finds their load distribution "
                   "close to that of 'uniform' fractions; measured here at the source's p and l, the "
                   f"variance is about 0.44 against {analytic.qmodel_load_variance(3):.4g}.")
    return out
