"""Plain-language explanation of the cultural market model (PM-270).  Hooked
into :mod:`unde.explain`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import ModelSpec, PopularityMarketRule


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, PopularityMarketRule):
        return None
    social, alone = spec.param(rule.condition).choices
    return [
        "There is no network. A number of songs is offered in several separate worlds; the worlds have "
        "the same songs but do not see each other. Every world keeps count of how often each song "
        "has been downloaded in it.",
        "Time moves in listens. One listen has two steps: a song is picked to be tried, and then it "
        "is either downloaded or not.",
        f"Picking, in the '{social}' condition: the chance of a song is proportional to the availability "
        "of its place on the screen times the sum of two things, its download count so far and α times "
        "the appeal of its title. Early on the counts are small and appeal decides; as downloads "
        "accumulate the counts take over. A large α keeps appeal in charge for longer.",
        "Downloading: the picked song is downloaded with a probability equal to its quality. Quality "
        "plays no part in which song is picked, and download counts play no part in whether a picked "
        "song is downloaded.",
        f"In the '{social}' condition the songs are shown in order of their download counts, the most "
        "downloaded first, so a successful song also moves to a place with a different availability. "
        "Songs with equal counts keep their order; before the first download the order is random.",
        f"In the '{alone}' condition nobody sees the counts: the chance of a song is proportional to "
        "availability times appeal only, and the songs are put in a new random order for every listen.",
        "Inequality is the Gini coefficient of a world's download counts (0: all songs equal; close to "
        "1: one song has nearly everything), averaged over the worlds. Unpredictability is how much a "
        "song's market share differs between two worlds, averaged over songs and pairs of worlds.",
        "One step of the run is as many listens as there are songs, in every world. The run ends after "
        "the chosen number of listens per world.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, PopularityMarketRule):
        return None
    return ["Inequality over time: it starts high in either condition, while there are few downloads, "
            "and falls; with visible counts it levels off well above the independent condition, where "
            "songs of equal appeal and quality differ only by chance.",
            "Unpredictability over time: it falls as downloads accumulate, but with visible counts it "
            "settles at a higher level, because each world reinforces its own early leaders.",
            "Run the 'independent' condition with the same inputs for comparison: the difference "
            "between the two is the effect of the social signal.",
            "Give the songs different qualities: the downloads per listen then rise over time in the "
            "social condition, because good songs collect downloads and are tried more often.",
            "The mean market share of every song at the end, next to its appeal and its quality.",
            "Lower α for a stronger social signal, or raise it: with a very large α the social "
            "condition behaves like the independent one (apart from the ordering of the songs)."]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What an exact calculation says about the chosen parameters."""
    rule = spec.rule
    if not isinstance(rule, PopularityMarketRule):
        return []
    try:
        s, listens, alpha = int(float(p[rule.items])), int(float(p[rule.trials])), float(p[rule.signal])
        appeal = np.broadcast_to(np.asarray(p[rule.appeal], np.float64).reshape(-1), (s,))
        quality = np.broadcast_to(np.asarray(p[rule.quality], np.float64).reshape(-1), (s,))
        avail = np.asarray(p[rule.availability], np.float64).reshape(-1)
        mean, _ = analytic.market_download_moments_independent(listens, appeal, quality)
    except (ValueError, TypeError):
        return []  # refused by the parameter check; nothing to say
    if not alpha > 0:
        return []
    out: list[str] = []
    flat = bool(np.all(avail == avail[0]))
    total = float(mean.sum())
    visible = p[rule.condition] == spec.param(rule.condition).choices[0]
    if flat:
        out.append(f"Without visible counts each song's downloads follow a binomial law: after {listens} "
                   f"listens a world has {total:.4g} downloads on average, the song with the most "
                   f"{float(mean.max()):.4g} of them (exact when every place is equally available).")
    if visible:
        if np.all(quality == quality[0]):
            reached = analytic.market_social_weight(total, alpha)
            out.append(f"With α = {alpha:.4g}, download counts make up half of what decides a pick once a "
                       f"world has {alpha:.4g} downloads. At the end of the run (about {total:.4g} "
                       f"downloads) they make up {reached:.0%} and appeal the rest (exact for equal "
                       "availability and equal quality).")
        else:
            out.append(f"With α = {alpha:.4g}, download counts make up half of what decides a pick once a "
                       f"world has {alpha:.4g} downloads; after n downloads their share is n/(n + α) "
                       "(exact for equal availability).")
        if np.all(quality == 1.0) and flat:
            out.append("Every listen ends in a download: the market is a Pólya urn, and each song's count "
                       "after n listens has mean n A and variance n A (1 - A)(n + α)/(1 + α), which is "
                       "(n + α)/(1 + α) times the variance without the social signal (exact).")
    else:
        out.append("α has no effect in the independent condition: the counts are not seen.")
    if not flat:
        out.append("Places differ in availability, so the ordering of the songs matters. The source "
                   "does not say how songs with equal counts are ordered; here they keep their order.")
    return out
