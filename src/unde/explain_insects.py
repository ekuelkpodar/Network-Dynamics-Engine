"""Plain-language explanations of the self-organizing hierarchy (PM-237) and
the Ant System (PM-066).  Hooked into :mod:`unde.explain`; each function
returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_insects as closed
from .spec import AgentRule, ModelSpec

_MODELS = ("contest-hierarchy", "ant-system")


def _kind(rule: Any) -> str | None:
    if isinstance(rule, AgentRule) and rule.model in _MODELS:
        return str(rule.model)
    return None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "contest-hierarchy":
        return [
            "There is no network to supply: the individuals live on a square grid of sites whose "
            "opposite edges are joined. The grid is sized so that it holds the chosen number of "
            "individuals at the chosen density. A site holds at most two individuals.",
            "Every individual has a force, which starts at zero. In each time step every individual "
            "in turn picks one of the four neighbouring sites at random and moves there, unless that "
            "site already holds two.",
            "Then, at every site that holds two individuals, the two fight. The one with the larger "
            "force wins with probability 1 / (1 + exp(−η × difference of the forces)); with equal "
            "forces each wins with probability one half. The winner's force rises by 1 and the "
            "loser's falls by 1.",
            "Then everyone forgets a little: each force moves towards zero by μ tanh(F), which is "
            "about μ F for small forces and at most μ per time step for large ones. With the linear "
            "rule it moves by μ F.",
            "So winning makes further wins likelier and losing further losses, while forgetting "
            "pulls everyone back to equal. Which of the two prevails depends on how often "
            "individuals meet, that is, on the density.",
            "A run has no end of its own; it stops at the step limit. One step of the engine is "
            "steps_per_record time steps.",
            "The source does not say how the limit of two per site is kept, in which order the "
            "individuals move or how they start; the readings used here are listed with the model.",
        ]
    if kind == "ant-system":
        return [
            "There is no network to supply: the towns are the points of a square grid, and every "
            "town is joined to every other by a road whose length is the straight-line distance. "
            "The task is to find a short round trip that visits every town once.",
            "Every road carries an amount of trail, the same small amount c at the start. An ant "
            "starts at its town and builds a round trip town by town. From its current town it goes "
            "to a town it has not visited yet, chosen with probability proportional to "
            "(trail on the road)^α × (1 / length of the road)^β: it prefers roads with much trail "
            "and near towns.",
            "When all ants have completed their round trips, one cycle is over and the trail is "
            "updated. A share 1 − ρ of the trail on every road evaporates. Then each ant adds "
            "Q / (length of its round trip) to every road it used, so a shorter trip leaves more "
            "trail on its roads.",
            "With elitist ants, every road of the best round trip found so far receives a further "
            "e × Q / (its length) in every cycle.",
            "In the next cycle every ant starts again from the same town, with the new trail. "
            "Roads of short trips collect trail and are chosen more often; roads of long trips lose "
            "theirs.",
            "A run ends when all ants make the same round trip in a cycle (the source calls this "
            "stagnation: the search has stopped), or at the step limit. One step is one cycle.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "contest-hierarchy":
        return [
            "The hierarchy variance per individual, σ²/N: the mean squared distance of the dominance "
            "indices from one half, where an individual's dominance index is the share of its fights "
            "it has won since the start. It stays near 0 when nobody stays ahead and approaches "
            "1/12 ≈ 0.083 when the individuals are spread evenly from constant losers to constant "
            "winners.",
            "The force spread. Without a hierarchy the forces stay within a few units of zero; with "
            "one they grow steadily apart.",
            "The share of individuals that fight per time step: it is set by the density alone.",
            "Lower the density below about 0.1 (with η = 5 and μ = 0.1) and the hierarchy does not "
            "form. With a small η, such as 0.05, a higher density is needed and the change is "
            "steeper.",
            "The dominance index counts all fights since the start, so σ²/N changes slowly; near "
            "the critical density it is still moving after 100 000 time steps.",
            "For every individual at the end: its force, dominance index, wins, losses and site.",
        ]
    if kind == "ant-system":
        return [
            "The best tour length found so far. It falls quickly in the first cycles and then in "
            "rarer steps. On the grid the shortest possible tour is known, so you can see whether "
            "and when it is reached.",
            "The shortest and the mean tour of each cycle: the mean falls as the trail builds up but "
            "stays above the best, because the ants keep trying other tours.",
            "The tour length spread within a cycle. While it is above zero the ants still explore; "
            "when it reaches zero all ants make the same tour and the run ends.",
            "With α = 0 the ants ignore the trail and the search is a repeated greedy guess: compare "
            "the cycles needed with α = 0 and α = 1. A large α makes all ants follow the first good "
            "tour and the run ends early with a poor one.",
            "For every town: its coordinates and its place in the best tour, from which the tour "
            "can be drawn.",
        ]
    return None


def _hierarchy_hints(p: dict[str, Any]) -> list[str]:
    n, rho = int(float(p["individuals"])), float(p["density"])
    eta, mu = float(p["eta"]), float(p["mu"])
    if n < 2 or not 0.0 < rho <= 2.0 or eta < 0 or mu < 0:
        return []
    side = closed.hierarchy_lattice_side(n, rho)
    actual = n / side ** 2
    out = [f"{n} individuals on a {side} × {side} grid: density {actual:.3g}. In a time step about "
           f"{100 * closed.hierarchy_meeting_rate(min(actual, 2.0)):.3g}% of them share a site with "
           "another and fight."]
    if eta == 5.0 and mu == 0.1 and p["relaxation"] == "tanh":
        where = "above" if actual > 0.1 else "not above"
        out.append(f"For η = 5 and μ = 0.1 the source's simulations (its Figs. 5 and 6) show a "
                   f"hierarchy forming above a density of about 0.1. This run is {where} it.")
    if eta > 0:
        mean_field = closed.hierarchy_mean_field_critical_density(mu, eta, n)
        nature = ("continuously" if eta >= closed.hierarchy_tricritical_eta(n) or p["relaxation"] == "linear"
                  else "abruptly")
        out.append(f"The source's mean-field equations, in which everybody meets everybody at the "
                   f"rate ρ, lose their state without hierarchy above ρ = 2μ / [η (1 + 1/(N − 1))] = "
                   f"{mean_field:.3g}, and the hierarchy then appears {nature}. The grid simulation "
                   "does not follow this value closely (for η = 5 and μ = 0.1 it gives 0.04 where "
                   "the simulation shows about 0.1); take it as a guide to the direction only.")
    out.append("A run has no end of its own: it stops at the step limit, after step limit × "
               f"steps_per_record = step limit × {int(float(p['steps_per_record']))} time steps.")
    return out


def _ants_hints(p: dict[str, Any]) -> list[str]:
    side, edge = int(float(p["grid_side"])), float(p["grid_edge"])
    if side < 2 or not edge > 0:
        return []
    towns = side * side
    ants = int(float(p["ants"])) or towns
    out = [f"{towns} towns on a {side} × {side} grid and {ants} ants. The shortest possible tour has "
           f"length {closed.ant_grid_shortest_tour(side, edge):.6g}."]
    rho, q = float(p["rho"]), float(p["Q"])
    if 0.0 <= rho < 1.0 and q > 0:
        best = closed.ant_grid_shortest_tour(side, edge)
        out.append(f"If all ants kept making that tour, the trail on its roads would settle at "
                   f"m Q / (L (1 − ρ)) = {ants * q / (best * (1.0 - rho)):.4g}, and the trail on every "
                   "other road would shrink by the factor ρ per cycle (formula 1 of the source).")
    if float(p["alpha"]) == 0.0:
        out.append("α = 0: the ants ignore the trail. Each cycle is an independent greedy guess "
                   "(the source's 'stochastic greedy algorithm with multiple starting points').")
    if float(p["beta"]) == 0.0:
        out.append("β = 0: the ants ignore distances and follow the trail alone.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Statements about the chosen parameters from the closed forms of the sources."""
    kind = _kind(spec.rule)
    try:
        if kind == "contest-hierarchy":
            return _hierarchy_hints(p)
        if kind == "ant-system":
            return _ants_hints(p)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    return []
