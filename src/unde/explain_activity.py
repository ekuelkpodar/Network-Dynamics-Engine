"""Explanations for three models of activity over time, all run by engine E5:
novelty-decay attention (PM-195), the cascading Poisson activity model
(PM-228) and the Galves–Löcherbach neuron network (PM-242).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import CascadingPoissonRule, DiscountedGrowthRule, ModelSpec, SpikeChainRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, DiscountedGrowthRule):
        mu, a, b = (_sym(spec, n) for n in (rule.mean, rule.decay_rate, rule.decay_exponent))
        return [
            "The model follows one item, such as a news story, and one number: how many people "
            "have given it their attention so far. There is no network.",
            "At every step the count grows by a random percentage of its current value: the more "
            "people already know the item, the more new people hear of it.",
            f"The random percentage is drawn afresh at every step, always positive, with mean {mu}; "
            "the draws are independent of each other.",
            "Before it is applied the percentage is multiplied by the item's novelty, which is 1 at "
            f"the first step and fades with time as exp(-{a} (t^{b} - 1)). An item that is no "
            "longer new gains little, so the count levels off.",
            "The logarithm of the count is therefore a sum of many independent shrinking terms, "
            "and across many items the final counts spread over a wide, skewed range.",
            "A run has no end of its own: it stops at the step limit.",
        ]
    if isinstance(rule, CascadingPoissonRule):
        return [
            "The model follows the times at which one person does something, such as sending an "
            "e-mail. There is no network. Time is counted in hours from the start of a Sunday.",
            "Sessions of activity start at random, at a rate that follows the person's routine: "
            f"each day of the week has a weight ({_sym(spec, rule.weekly)}) and each part of the "
            f"day has a weight ({_sym(spec, rule.daily)}), and the rate at any moment is "
            f"{_sym(spec, rule.per_week)} times the product of the two. The pattern repeats every week.",
            "The start of a session is itself an event. It is followed by a number of further "
            f"events drawn from {_sym(spec, rule.burst_sizes)} (possibly none), which come in quick "
            f"succession at the constant rate {_sym(spec, rule.burst_rate)}.",
            "While a session lasts no new session can start. After its last event the routine "
            "takes over again.",
            "Short gaps between events come from inside the sessions; gaps of hours, of a night "
            "and of a weekend come from the routine. Together they give a very wide range of gaps.",
            "The process never ends by itself: a run stops at the time limit.",
        ]
    if isinstance(rule, SpikeChainRule):
        d, g, k = (_sym(spec, n) for n in (rule.floor, rule.gain, rule.leak))
        return [
            "Every node is a neuron. Time moves in steps, and at each step each neuron either "
            "spikes or stays quiet. All neurons are updated at once.",
            "A link from neuron j to neuron i is a synapse: when j spikes, the weight of the link "
            "is added to the input of i (1 if the links have no weights; a negative weight "
            "inhibits). An undirected link acts in both directions.",
            "A neuron remembers the input it has received since its own last spike. When it "
            "spikes that memory is wiped and it starts collecting again.",
            f"Older input counts less by the factor {k} per step ({k} = 1: nothing is forgotten "
            "until the neuron's own next spike).",
            f"The chance that a neuron spikes at a step is {d} plus {g} times its remembered "
            f"input, but never below {d} and never above 1. So a neuron can always spike "
            "spontaneously, and excitatory input makes a spike more likely.",
            "Given everything that happened before, the neurons decide independently of each other.",
            "The run starts with every neuron's memory empty, as if all had just spiked. It has "
            "no end of its own and stops at the step limit.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, DiscountedGrowthRule):
        return [
            "The count over time: fast growth at first, then a plateau as the novelty fades.",
            "The log growth, log(count / starting count), and the novelty factor of the next step.",
            "Across many runs look at the distribution of the final count: it is strongly skewed, "
            "while the log growth is spread roughly symmetrically.",
        ]
    if isinstance(rule, CascadingPoissonRule):
        return [
            "The number of events and of active intervals (sessions) so far.",
            "The list of event times, each marked as the start of a session or a further event "
            "inside one. The gaps between successive events range from seconds to days.",
            "Events per week, and the mean gap between events.",
        ]
    if isinstance(rule, SpikeChainRule):
        return [
            "How many neurons spike at each step, and the mean chance of a spike at the next step.",
            "Per neuron: number of spikes, spiking rate, current remembered input, mean interval "
            "between its spikes, and the covariance of successive intervals.",
            "The mean spiking rate: it equals the spontaneous rate for a neuron without "
            "excitatory input and is higher for neurons that receive excitation.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if isinstance(rule, DiscountedGrowthRule):
        a, b = float(p[rule.decay_rate]), float(p[rule.decay_exponent])
        mu, ratio = float(p[rule.mean]), float(p[rule.mean_to_variance])
        if a > 0 and b > 0:
            out.append(f"Half of the total novelty is spent after {analytic.novelty_half_life(a, b):.3g} "
                       "steps (the source's Eq. 5; 69 for its fitted decay).")
        if mu > 0 and ratio > 0 and b > 0:
            steps = 1440
            mean, var = analytic.discounted_growth_count_moments(mu, ratio, a, b, steps)
            if np.isfinite(mean) and np.isfinite(var):
                out.append(f"After {steps} steps the count is on average {mean:.4g} times its starting "
                           f"value, with standard deviation {np.sqrt(max(var, 0.0)):.4g} times (exact).")
    if isinstance(rule, CascadingPoissonRule):
        sizes = np.asarray(p[rule.burst_sizes], np.float64)
        if sizes.sum() > 0 and float(p[rule.burst_rate]) > 0:
            m = float(np.dot(np.arange(sizes.size), sizes / sizes.sum()))
            n_w = float(p[rule.per_week])
            out.append(f"An active interval has {m:.3g} further events on average and lasts about "
                       f"{m / float(p[rule.burst_rate]):.3g} hours. If little time is spent in active "
                       f"intervals there are about {n_w:.3g} of them and {n_w * (1 + m):.3g} events "
                       "per week; fewer if the intervals take up a noticeable share of the active hours.")
    if isinstance(rule, SpikeChainRule) and getattr(graph, "kind", "none") == "static":
        d = float(p[rule.floor])
        if d <= 0.0:
            out.append("With a spontaneous rate of 0 nothing ever spikes: every neuron starts with "
                       "an empty memory and needs input to spike.")
        elif graph.n_nodes >= 2:
            bound = analytic.spike_interval_covariance_bound(graph.n_nodes, d)
            out.append("A neuron without excitatory input spikes at the spontaneous rate "
                       f"{d:.3g}. The source's Theorem 3 bounds the covariance of successive "
                       f"inter-spike intervals by {bound:.3g} for {graph.n_nodes} neurons; it is "
                       "stated for unweighted directed random graphs with about one link per "
                       "neuron and is informative only when this number is small.")
    return out
