"""Explanations for the models of batch B12 (engine E6, branching).

:mod:`unde.explain` asks this module after :mod:`unde.explain_b11`; each
function returns ``None`` for every other model.  Each model's sentences
are kept in :data:`HOW` and :data:`WATCH`, keyed by the rule's kind, as
functions of the spec and the rule.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .spec import ModelSpec

Lines = Callable[[ModelSpec, Any], list[str]]
HOW: dict[str, Lines] = {}
WATCH: dict[str, Lines] = {}


def sym(spec: ModelSpec, name: str) -> str:
    """The symbol of parameter ``name``."""
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    f = HOW.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    f = WATCH.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


# ------------------------------------------------------------------ PM-400 urn with triggering
def _urn_how(spec: ModelSpec, rule: Any) -> list[str]:
    rho, nu = sym(spec, rule.rho_param), sym(spec, rule.nu_param)
    n0, n = sym(spec, rule.initial_param), sym(spec, rule.draws_param)
    out = [
        f"An urn starts with {n0} balls, all of different colours.",
        f"Each turn one ball is drawn, written down and put back with {rho} extra copies "
        "of itself, so colours drawn before become likelier.",
        f"If the colour had never been drawn before, {nu} + 1 balls of brand-new colours "
        "are also put in: each novelty opens up new possibilities.",
    ]
    if rule.semantic:
        eta = sym(spec, rule.eta_param)
        out += [
            "Every colour belongs to a group: the starting balls are split into groups, and "
            "the new balls brought in by one novelty form a new group of their own.",
            "The next draw favours colours related to the last one drawn (its own group, the "
            "colour that brought that group in, and the colours the last one brought in); "
            f"every other ball counts only {eta} as much.",
        ]
    out.append(f"This is repeated {n} times.")
    return out


def _urn_watch(spec: ModelSpec, rule: Any) -> list[str]:
    out = [
        "distinct elements drawn against draws, on log scales: a straight line whose slope "
        "is the Heaps exponent, nu/rho while triggering is weaker than reinforcement, and a "
        "slope of 1 when it is stronger.",
        "share of draws that were new: falls as the urn fills with familiar colours.",
        "elements in the urn: the space of possibilities, which grows with every novelty.",
    ]
    if rule.semantic:
        out.append("The recorded sequence of groups: draws of the same group come in bursts, "
                   "which a reshuffled sequence does not show.")
    return out


HOW["urn-triggering"] = _urn_how
WATCH["urn-triggering"] = _urn_watch


# ------------------------------------------------------------------ PM-447 word-of-mouth elections
def _election_how(spec: ModelSpec, rule: Any) -> list[str]:
    a, k = sym(spec, rule.alpha_param), sym(spec, rule.kmin_param)
    r, q = sym(spec, rule.persuasion_param), sym(spec, rule.candidates_param)
    n = sym(spec, rule.electorate_param)
    know = ("A voter's acquaintances include the person who persuaded them; the others are "
            "still undecided." if rule.parent_counts else
            "All of a voter's acquaintances start undecided.")
    return [
        f"A party list has {q} candidates; each starts with one vote, their own.",
        f"Everyone has some number of acquaintances, at least {k}, with many having few and "
        f"a few having very many (a power law with exponent {a}).",
        know,
        f"In each round every convinced voter tries each undecided acquaintance once and "
        f"wins them over with chance {r}. The new voters back the same candidate and start "
        "persuading in the next round.",
        f"Each candidate's support grows as a tree. The list stops as soon as {n} voters "
        "are convinced, the party's electorate in the district.",
        "Each candidate's votes v are divided by the list average N/Q.",
    ]


def _election_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "mean and variance of log(vQ/N) as lists accumulate: the source's lognormal fit has "
        "-0.54 and 1.08.",
        "share above the list average: about 0.3 under the lognormal.",
        "The rescaled votes of every candidate (in the run's events): their histogram is "
        "the universal curve.",
    ]


HOW["word-of-mouth-election"] = _election_how
WATCH["word-of-mouth-election"] = _election_watch


# ------------------------------------------------------------------ PM-334 skill transmission
def _skill_how(spec: ModelSpec, rule: Any) -> list[str]:
    a, b = sym(spec, rule.alpha_param), sym(spec, rule.beta_param)
    n, pv = sym(spec, rule.learners_param), sym(spec, rule.vertical_share_param)
    shape = ("a logistic distribution" if rule.noise == "logistic" else
             "a Gumbel distribution, which has a long tail of lucky copies")
    return [
        f"A generation of {n} learners each picks someone to learn a skill from.",
        f"With chance {pv} it is the most skilled person of the previous generation; "
        "otherwise it is a parent, here a random member of that generation.",
        f"Copies are imperfect: the learner's skill is the model's, lowered by {a}, plus a "
        f"random error of spread {b} drawn from {shape}. Most copies are worse than the "
        "model, a few are better.",
        "The next generation learns from this one, and so on.",
    ]


def _skill_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "mean skill against generations: a straight line, rising if the pool is larger than "
        "the threshold N* = exp(alpha/beta - 0.577) and falling if it is smaller.",
        "highest and lowest skill: the spread stays about the same; only the level moves.",
        "Rerun with fewer learners (for instance 1,000 instead of 4,000) to see a skill that "
        "was improving start to decay.",
    ]


HOW["skill-transmission"] = _skill_how
WATCH["skill-transmission"] = _skill_watch


# ------------------------------------------------------------------ PM-388 discussion threads
def _threads_how(spec: ModelSpec, rule: Any) -> list[str]:
    a, b = sym(spec, rule.alpha_param), sym(spec, rule.beta_param)
    tau, n = sym(spec, rule.tau_param), sym(spec, rule.size_param)
    parts = []
    if rule.form != "no_alpha":
        parts.append(f"{a} times the number of links it has (popularity)")
    parts.append("1 for every comment" if rule.form == "no_tau" else
                 f"{tau} raised to its age in comments (novelty)")
    if rule.form != "no_bias":
        parts.append(f"{b} more for the original post (root bias)")
    return [
        "A discussion starts with a post; the first comment replies to it.",
        "Each further comment replies to one earlier node, picked with chance proportional "
        "to its attractiveness: " + "; ".join(parts) + ".",
        f"The thread grows to {n} nodes, then a new thread starts.",
    ]


def _threads_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "share of comments replying to the root: high when the root bias is large.",
        "mean depth of a comment: how deep conversations go; novelty and popularity push "
        "replies into sub-threads.",
        "largest number of replies to one comment: popularity makes a few comments collect "
        "many replies.",
    ]


HOW["discussion-thread"] = _threads_how
WATCH["discussion-thread"] = _threads_watch


# ------------------------------------------------------------------ PM-416 recursive incentives
def _recruitment_how(spec: ModelSpec, rule: Any) -> list[str]:
    i, m = sym(spec, rule.roots_param), sym(spec, rule.branching_param)
    a, t, v = sym(spec, rule.exponent_param), sym(spec, rule.tasks_param), sym(spec, rule.reward_param)
    return [
        f"{i} people hear about the search directly and sign up.",
        f"Each person who signs up recruits some friends: most recruit nobody, a few "
        f"recruit very many (a power law with exponent {a}), {m} on average. Recruits do "
        "the same, a generation at a time, until no one recruits any more.",
        f"Then each of {t} balloons is spotted by a random member.",
        f"The finder gets half the prize {v}, the person who recruited them a quarter, "
        "the one above an eighth, and so on up to the person who first signed up.",
    ]


def _recruitment_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "people recruited: grows quickly at first, then levels off because each person "
        "brings in fewer than one other on average.",
        "trees still growing: most referral trees die out at once; a few keep growing for "
        "many generations.",
        "After the last generation, the payments: the total stays below the prize money "
        "however long the chains are.",
    ]


HOW["recursive-incentive"] = _recruitment_how
WATCH["recursive-incentive"] = _recruitment_watch


# ------------------------------------------------------------------ PM-348 message mutation
def _meme_how(spec: ModelSpec, rule: Any) -> list[str]:
    mu, sf = sym(spec, rule.mutation_param), sym(spec, rule.fitness_spread_param)
    n = sym(spec, rule.copies_param)
    return [
        "A message starts as a single post.",
        "Each new post copies an existing post picked at random, so versions with many "
        f"posts are copied more often. Versions can differ in catchiness (spread {sf} "
        "around 1; 0 makes them all equal), and catchier ones are picked more.",
        f"With chance {mu} the person changes the message, starting a new version; "
        "otherwise the copy is exact.",
        f"This is repeated until there are {n} copies.",
    ]


def _meme_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "variants: grows in step with the copies, at the mutation rate.",
        "Gini coefficient of variant sizes: near 1 when one version dominates, lower when "
        "the message mutates often; about (1 - mu)/(1 + mu) for small mu.",
        "share of the top variant: the original keeps a large share when mutation is rare.",
    ]


HOW["meme-mutation"] = _meme_how
WATCH["meme-mutation"] = _meme_watch


# ------------------------------------------------------------------ PM-461 fitness wave
def _wave_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, u = sym(spec, rule.population_param), sym(spec, rule.mutation_param)
    s = sym(spec, rule.selection_param)
    return [
        f"An asexual population of {n} starts identical.",
        f"Each generation, every individual is replaced by offspring of parents picked "
        f"in proportion to their fitness; each beneficial mutation a lineage carries adds "
        f"{s} to its fitness.",
        f"Each offspring gains a new beneficial mutation with chance {u}.",
        "Lineages that pick up several mutations pull ahead; the rest fall behind and die "
        "out.",
    ]


def _wave_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "mean beneficial mutations: after a short start it climbs in a straight line; its "
        "slope times s is the speed of adaptation, close to Eq. 43.",
        "lead q: how many more mutations the fittest carry than the average; it settles to "
        "a few, so the wave keeps its width as it moves.",
        "classes occupied: the width of the fitness distribution.",
    ]


HOW["fitness-wave"] = _wave_how
WATCH["fitness-wave"] = _wave_watch
