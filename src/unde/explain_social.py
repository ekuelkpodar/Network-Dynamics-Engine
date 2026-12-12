"""Plain-language explanations of three agent models of engine E12: the
information cascade (PM-052), the civil violence model (PM-238) and the
limited-attention meme model (PM-104).  Hooked into :mod:`unde.explain`.
"""

from __future__ import annotations

from typing import Any

from . import analytic
from .spec import AgentRule, ModelSpec

_MODELS = ("information-cascade", "civil-violence", "meme-competition")


def _model(rule: Any) -> str | None:
    return rule.model if isinstance(rule, AgentRule) and rule.model in _MODELS else None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    model = _model(rule)
    if model == "information-cascade":
        return [
            "There is no network. People stand in a queue (as many as you ask for) and decide one after "
            "another whether to adopt something. Adopting costs 1/2 and is worth either 1 or 0, the same "
            "for everyone; before anything is known the two are equally likely.",
            "Each person gets a private signal, high or low. With probability p the signal is right: high "
            "when adopting is worth 1, low when it is worth 0. Nobody sees anyone else's signal.",
            "Each person sees what everybody before decided, works out from those decisions and its own "
            "signal how likely it is that adopting is worth 1, and adopts if that is more than 1/2. If it "
            "is exactly 1/2 the person tosses a fair coin.",
            "The first person simply follows its signal. Decisions made on a signal tell later people what "
            "the signal was. Once adoptions are two ahead of rejections (or two behind), the decisions "
            "seen outweigh any one signal: the next person adopts (or rejects) whatever its own signal.",
            "That is a cascade. From then on decisions carry no information, so everyone after does the "
            "same, even if the first few signals happened to point the wrong way.",
            "One step is one person's decision; the run ends when the last person has decided.",
        ]
    if model == "civil-violence":
        return [
            "There is no network. Agents (the population) and cops live on a square grid whose edges wrap "
            "round; a site holds one of them or is empty. They are placed at random and all agents start "
            "quiet.",
            "Each agent has a hardship H and a risk aversion R, random numbers between 0 and 1 that it "
            "keeps for the whole run. Its grievance is G = H × (1 − L), where L is the legitimacy of "
            "the authority in everyone's eyes.",
            "An agent sees the sites up to its vision away to the north, south, east and west. It counts "
            "the cops C and the active (openly rebellious) agents A there, itself counted as active, and "
            "estimates the probability of arrest as P = 1 − exp(−k C/A). Its net risk is N = R × P.",
            "The agent is active if G − N is greater than the threshold T, and quiet otherwise. So an "
            "aggrieved agent keeps quiet near cops and rebels when they leave, and the more rebels are "
            "around, the safer it is to join them.",
            "A cop looks at the sites within its own vision and arrests one of the active agents there, "
            "picked at random. The arrested agent goes to jail for a random time between 0 and J_max "
            "periods; it then keeps its site but does nothing and is not counted. It comes out quiet "
            "and as aggrieved as before.",
            "One period: every agent and cop is taken once, in random order. It first moves to a random "
            "empty site within its vision (unless movement is switched off), then acts as above.",
            "The model has no end state: the run stops at the step limit.",
        ]
    if model == "meme-competition":
        return [
            "The agents are the nodes of the network. A link from u to v means that v follows u: what u "
            "posts appears on v's screen (on an undirected network every link works both ways). Each "
            "agent also has a memory of its own posts. Every post is about one meme.",
            "At each moment one agent, picked at random, gets a turn. With probability p_n it posts about "
            "a brand-new meme.",
            "Otherwise it reads its screen. Each post there catches its attention with probability p_r. "
            "When one does, the agent usually reposts it (probability 1 − p_m); with probability p_m it "
            "instead posts again about a meme from its own memory, picked at random among the posts "
            "held there (nothing happens if its memory is empty).",
            "Everything an agent posts goes into its memory and onto its followers' screens at once.",
            "Attention is limited: a post disappears from screens and memories t_w time units after it "
            "was made. One time unit is as many turns as there are agents, so every agent gets one turn "
            "per time unit on average. A meme nobody holds any more is gone for good.",
            "All memes are equal: none is better than another. One step of the run is one time unit. "
            "There is no end state; the run stops at the step limit.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    model = _model(rule)
    if model == "information-cascade":
        return ["The number of adopters as the queue is worked through: after a few decisions it either "
                "rises with every person (an UP cascade) or stops rising (a DOWN cascade).",
                "The belief of the public: the probability that adopting is worth 1 given the decisions "
                "so far. It stops moving when a cascade starts, far from certainty.",
                "Which cascade formed and whether it is the correct one (the true value is reported), and "
                "the position in the queue of the first person who ignored its own signal.",
                "Across many runs: the share of wrong cascades. It is large even for accurate signals, "
                "because a cascade rests on the first two or so decisions only."]
    if model == "civil-violence":
        return ["The number of active agents over time: bursts of open rebellion, and how fast cops put "
                "them down.",
                "The number of jailed agents: it builds up until arrests and releases balance.",
                "The peak and the mean number of actives, and the total number of arrests.",
                "Vary the legitimacy L and the cop density: lower legitimacy or fewer cops mean more "
                "rebellion. With no cops every agent with grievance above T is active."]
    if model == "meme-competition":
        return ["Posts per agent in each time unit: the overall activity. It settles at a level set by "
                "p_n and by how many reposts a post causes.",
                "The share of posts about new memes, and how many different memes are in circulation.",
                "Posts per meme and meme lifetimes (the longest run of consecutive time units with a "
                "post): most memes are posted once and vanish, a few are posted many times.",
                "Posts per agent at the end: agents who follow many others repost more.",
                "Vary t_w: a shorter time on screen means fewer posts are seen and memes die sooner."]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What exact results say about the chosen parameters."""
    model = _model(spec.rule)
    out: list[str] = []
    if model == "information-cascade":
        acc = float(p["p"])
        if 0.5 < acc < 1.0:
            right, _, wrong = analytic.cascade_probabilities_given_value(acc, 1000)
            none = analytic.cascade_probabilities(acc, 10)[1]
            out.append(f"With p = {acc:.3g} a long queue ends in the correct cascade with probability "
                       f"p(p + 1)/(2(1 − p + p²)) = {right:.3g} and in the wrong one with probability "
                       f"{wrong:.3g} (Eq. 3 of the source). After 10 people the chance that no cascade "
                       f"has started is (p − p²)^5 = {none:.2g}.")
    if model == "civil-violence":
        legitimacy, threshold, k = float(p["L"]), float(p["T"]), float(p["k"])
        share = analytic.civil_violence_active_share_without_cops(legitimacy, threshold)
        out.append(f"Grievance is at most 1 − L = {1 - legitimacy:.3g}. With no cop in sight an agent is "
                   f"active when its grievance exceeds T = {threshold:.3g}, which holds for a share "
                   f"{share:.3g} of the agents; that is the level of rebellion without cops (exact).")
        out.append(f"One cop in sight and no other rebel puts the estimated arrest probability at "
                   f"1 − exp(−k) = {analytic.civil_violence_arrest_probability(1, 1, k):.3g}; with nine "
                   f"other rebels in sight it is {analytic.civil_violence_arrest_probability(1, 10, k):.3g}.")
    if model == "meme-competition" and getattr(graph, "kind", "none") == "static":
        p_n, p_r, t_w = float(p["p_n"]), float(p["p_r"]), float(p["t_w"])
        if graph.n_nodes > 3 and graph.n_edges > 0:
            top = analytic.meme_reposts_per_post(graph, p_n, p_r, t_w)
            if top < 1.0:
                mean = float(analytic.meme_posting_rates(graph, p_n, p_r, t_w).mean())
                out.append(f"On this network a post causes {top:.3g} further posts on average (below 1), so "
                           f"activity settles. If nothing were posted from memory (p_m = 0) agents would "
                           f"post {mean:.3g} times per time unit on average (exact); posting from memory "
                           "can only lower this, because an empty memory gives no post.")
            else:
                out.append(f"On this network a post causes {top:.3g} further posts on average (1 or more): "
                           "reposting feeds on itself, the number of posts grows without bound and the "
                           "run stops at its size limit unless many calls on memory find it empty. "
                           "Lower p_r or t_w.")
        else:
            out.append("Agents post a new meme with probability p_n per turn; without links nothing is "
                       "ever reposted.")
    return out
