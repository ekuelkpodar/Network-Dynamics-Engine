"""Plain-language explanation of the knowledge barter model (PM-262).  Hooked
into :mod:`unde.explain`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import AgentRule, ModelSpec


def _mine(rule: Any) -> bool:
    return isinstance(rule, AgentRule) and rule.model == "knowledge-barter"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "Every node of the network is an agent. An agent holds K knowledge levels, one for each "
        "category of knowledge (think of K subjects). At the start every level is a random number "
        "between 0 and initial_max.",
        "A few agents are experts: a share expert_share of the agents, picked at random, start with the "
        "level expert_level in one category each. The categories are handed out in rotation, so every "
        "category has the same number of experts. (The source does not say how experts are placed; "
        "this placement is our choice.)",
        "A meeting: one agent is picked at random, then one of its links at random. The two agents "
        "compare their levels category by category.",
        "They trade only if each of them is strictly ahead of the other in at least one category. "
        "If one of them is ahead (or level) in every category, it has nothing to gain and nothing "
        "happens: knowledge is bartered, not given away.",
        "If they trade, each learns in as many categories as the smaller of the two counts 'categories "
        "in which I am ahead'. If one agent is ahead in more categories than the other, the categories "
        "it teaches are picked at random among them.",
        "In a traded category the agent behind gains the share α of the difference: its level V "
        "becomes V + α (V' − V), where V' is the other's level. The agent ahead keeps its level: "
        "knowledge is copied, not handed over.",
        "So no level ever falls, and no level can rise above the highest level any agent started with "
        "in that category.",
        "The run ends after the number of meetings given by the parameter 'meetings', or earlier if no "
        "linked pair can trade any more. One recorded step is as many meetings as there are agents (or "
        "a thousandth of all meetings, if that is more). The run needs no time limit.",
        "The network is yours to choose. The source uses a ring of 500 agents with 10 nearest "
        "neighbours each, in which every link is rewired to a random agent with probability p (the "
        "Watts-Strogatz small-world network), and asks how the result depends on p.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "Mean knowledge over time: it rises quickly at first and then ever more slowly, as fewer "
        "pairs are left that each have something the other lacks.",
        "Compare networks. On a Watts-Strogatz network of 500 nodes with 10 neighbours each, run with "
        "rewiring probability 0.001 (almost a regular ring), 0.1 (a small world) and 1 (random). The "
        "source's result is that the mean knowledge after 50,000 meetings is highest for the small "
        "world. Here it is about 17.5 for 0.001, 21.6 for 0.1 and 20.6 for 1 (averages over many runs; "
        "single runs scatter by about half a unit, so compare ensembles). The source's own levels "
        "are somewhat different (about 19.6, 21.8 and 20).",
        "Early on the random network is ahead: knowledge travels fastest when paths are short. The "
        "small world overtakes it later.",
        "The variance of knowledge among agents: it is also largest for the small world. Knowledge "
        "is spread furthest there, and least evenly.",
        "The dis-similarity of linked agents: how different the knowledge of neighbours is. It grows "
        "with the rewiring probability. Neighbours who differ a lot often cannot trade, because one "
        "of them is ahead in everything.",
        "The share of meetings with a trade: it falls as the run goes on.",
        "The node values after the run: 'expert_category' marks the experts, 'mean_knowledge' shows "
        "who gained. On a ring the high values sit in clusters around the experts.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the rule implies for the chosen parameters and network."""
    if not _mine(spec.rule):
        return []
    try:
        total, share = float(p["meetings"]), float(p["expert_share"])
        k_cat, top, level = int(float(p["categories"])), float(p["initial_max"]), float(p["expert_level"])
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    out: list[str] = []
    n = int(getattr(graph, "n_nodes", 0) or 0)
    links = int(getattr(graph, "n_edges", 0) or 0)
    if n >= 2 and links >= 1:
        linked = int(np.count_nonzero(np.diff(graph.indptr) > 0))
        per_link = analytic.barter_activations_per_link(total, links, n, linked)
        out.append(f"With {total:.0f} meetings and {links} links every link is activated "
                   f"{per_link:.3g} times on average (exact; the source's runs have 20 activations per "
                   "link).")
        experts = analytic.barter_expert_count(share, n)
        out.append(f"{experts} of the {n} agents start as experts"
                   + (f", {experts // k_cat} to {-(-experts // k_cat)} in each of the {k_cat} categories."
                      if experts else "."))
        if 0 < experts < k_cat:
            out.append("There are fewer experts than categories, so some categories have no expert.")
    if level > top:
        out.append(f"No level can ever exceed the highest starting level of its category, here the "
                   f"experts' {level:.4g}: the mean knowledge stays below that (exact). It gets close "
                   "only if nearly every agent learns nearly everything from the experts.")
    else:
        out.append("The experts start no higher than ordinary agents can, so they play no special part.")
    return out
