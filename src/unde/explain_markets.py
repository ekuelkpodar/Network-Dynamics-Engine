"""Explanations for the markets package: contagion through overlapping
portfolios (PM-136), diffusion in the product space (PM-226) and the
log-periodic power law (PM-192).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import analytic_markets as am
from .spec import ActivationRule, ModelSpec, OdeRule, PortfolioContagionRule


def _kind(rule: Any) -> str | None:
    if isinstance(rule, PortfolioContagionRule):
        return "portfolio"
    if isinstance(rule, ActivationRule) and rule.mechanism == "edge-weight-cutoff":
        return "product-space"
    if isinstance(rule, OdeRule) and rule.system == "log-periodic":
        return "log-periodic"
    return None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    kind = _kind(rule)
    if kind == "portfolio":
        return [
            "The network has two kinds of node: banks and assets. An arrow from a bank to an "
            "asset means the bank holds it. If the links carry weights, a weight is the amount "
            "held; otherwise every bank has the same total and splits it equally over its assets.",
            "Every asset starts at the price 1. A bank's equity is what it holds divided by its "
            "leverage λ: with λ = 20 a bank is wiped out when its holdings lose more than 5% of "
            "their value.",
            "The run starts with a shock: a starting asset loses a fixed share of its price, a "
            "starting bank fails outright.",
            "A bank that fails sells everything it holds. An asset of which the share x has been "
            "sold (the holdings of all failed banks over the holdings of all banks) is worth "
            "exp(-α x) of its price, times what the initial shock left of it.",
            "Each round, every bank whose holdings have lost more than its equity at the current "
            "prices fails; all of them sell together and the prices are computed anew. A bank "
            "that has lost exactly its equity survives.",
            "The run ends when a round brings no new failure. Failed banks stay failed and prices "
            "never recover, so the order in which failures are handled does not change who has "
            "failed at the end.",
            "Nothing is random apart from the choice of the node that is shocked.",
        ]
    if kind == "product-space":
        return [
            "Nodes are products. The weight of a link is the proximity of two products: how "
            "likely a country that exports one with comparative advantage is to export the "
            "other as well (the smaller of the two conditional probabilities).",
            "The run starts with the products a country exports now. A product, once held, stays.",
            f"Each round the country takes up every product whose proximity to a product it "
            f"already holds is greater than the threshold {_sym(spec, 'proximity_threshold')}.",
            "The run ends when nothing more can be reached, or after 20 rounds if no other limit "
            "is given (the number the source uses).",
            "Nothing is random once the starting products are fixed. A link whose proximity "
            "equals the threshold exactly does not carry.",
        ]
    if kind == "log-periodic":
        return [
            "One quantity is followed: a price, or its logarithm. There is no network and no "
            "randomness.",
            "In the source's model the asset can crash at any moment, and investors hold it only "
            "if the price grows fast enough to pay for that risk: the growth rate of the "
            "(logarithm of the) price is the size of the crash times its probability per unit "
            "of time, the hazard rate.",
            "The hazard rate comes from traders who imitate each other. As imitation "
            "strengthens towards a critical time t_c, the hazard rate grows like a power of the "
            "time left, t_c - t, and, when traders are organised in a hierarchy, with swings that "
            "are periodic in the logarithm of the time left.",
            "The level therefore follows y = A + B (t_c - t)^β + C (t_c - t)^β cos(ω ln(t_c - t) + φ): "
            "a power-law climb towards A with swings that come at ever shorter intervals, each "
            "shorter than the one before by the factor exp(2π/ω). The engine integrates the "
            "growth law itself; this formula is its solution.",
            "A run needs a time limit, and the limit must be smaller than critical_time - "
            "start_time: at the critical time the growth rate is infinite and the model ends. "
            "The critical time is the most probable moment of the crash, not the crash; the "
            "crash itself is not simulated.",
        ]
    return None


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    kind = _kind(rule)
    if kind == "portfolio":
        return [
            "failed_banks and failed_share: how many banks have failed, and their share of all "
            "banks. A cascade either stops after a few banks or takes most of them.",
            "global_cascade (in the summary): 1 when more than 5% of the banks failed, the "
            "source's definition. Its average over an ensemble is the probability of contagion; "
            "failed_share averaged over the runs with a global cascade is its extent.",
            "devalued_assets: how many assets are below their initial price.",
            "lowest_price: the price of the hardest-hit asset.",
            "Per node, a single run stores the round in which each bank failed and the final "
            "price of each asset (for a bank: what its holdings are still worth).",
            "Across many runs the outcome is all or nothing: look at how often a global cascade "
            "happens and how large it is when it does, not at the average size.",
        ]
    if kind == "product-space":
        return [
            "Nodes ever reached (cascade size): how many products the country holds at the end, "
            "the starting ones included.",
            "Rounds until nothing changed. The round in which each product was reached is stored "
            "per node.",
            "Whether the run stopped because nothing more could be reached or because the limit "
            "of rounds was hit.",
        ]
    if kind == "log-periodic":
        return [
            "level: the quantity itself (with the default values, the S&P 500 index in points).",
            "rate: its growth rate. When the level is the logarithm of a price this is the crash "
            "size times the hazard rate, and should not be negative.",
            "time_to_critical: the time left until the critical time.",
            "scaling_ratio (in the summary): exp(2π/ω), the factor by which successive swings "
            "shorten. peaks_recorded counts the local maxima seen in the recorded points; the "
            "last swings before the critical time are too short to show at 200 points.",
        ]
    return None


def _portfolio_hints(graph: Any, p: dict[str, Any]) -> list[str]:
    from .engines.e2_portfolio import holdings

    try:
        h, is_bank = holdings(graph, int(float(p["banks"])))
    except (ValueError, TypeError, KeyError) as err:
        return [f"This network cannot be used: {err}."]
    n_banks = int(is_bank.sum())
    n_assets = int(graph.n_nodes - n_banks)
    degree = np.diff(h.indptr)[is_bank]
    mean_degree = float(degree.mean())
    crowding = n_banks / max(n_assets, 1)
    out = [f"{n_banks} banks and {n_assets} assets: {mean_degree:.3g} assets per bank on average, "
           f"crowding (banks per asset) {crowding:.3g}."]
    onset = am.portfolio_contagion_onset(crowding)
    out.append(
        f"Below about {onset:.3g} assets per bank (1/√crowding) a random network of this kind "
        "has no giant connected part and no shock can spread far (the source's lower transition, "
        f"Sec. 4.1); this network is {'below' if mean_degree < onset else 'above'} it. The "
        "estimate is for the source's random networks.")
    leverage = np.asarray(p["leverage"], np.float64)
    if leverage.ndim != 0 or graph.weights is not None:
        return out
    lam, alpha, shock = float(leverage), float(p["market_impact"]), float(p["shock"])
    if degree.size and degree.min() == degree.max() and degree[0] > 0:
        k = int(degree[0])
        number = am.portfolio_branching_number(k, crowding, lam, alpha)
        out.append(
            f"Every bank holds {k} assets. On a large random network of this kind one failure "
            f"brings down {number:.3g} other banks directly on average (the source's Eq. 18): "
            f"{'more' if number > 1 else 'not more'} than 1, the condition for cascades that take "
            "a finite share of all banks. The condition is sufficient, not necessary.")
    if p["shock_side"] == "asset" and shock > 0:
        most = math.ceil(shock * lam) - 1
        out.append(
            f"A {shock:.0%} fall of one asset wipes out the holders that have at most {most} "
            "assets (the asset's share of their holdings times the fall must exceed 1/λ); "
            "if the shocked asset has no such holder, nothing happens.")
    return out


def _product_hints(graph: Any, p: dict[str, Any]) -> list[str]:
    if graph.weights is None:
        return ["This network has no link weights. The model needs the proximity of two products "
                "as the weight of their link."]
    w = np.asarray(graph.weights, np.float64)
    if not w.size:
        return []
    phi = float(p["proximity_threshold"])
    share = float(np.count_nonzero(w > phi)) / w.size
    out = [f"{share:.1%} of the links have a proximity above {phi:g} and can carry the diffusion; "
           "the others play no part."]
    if w.min() < 0 or w.max() > 1:
        out.append("Some link weights lie outside 0 to 1: proximities are probabilities.")
    if share == 0:
        out.append("No link is above the threshold: nothing can be reached from any start.")
    return out


def _log_periodic_hints(p: dict[str, Any]) -> list[str]:
    try:
        b, c = float(p["power_law_amplitude"]), float(p["oscillation_amplitude"])
        m, omega = float(p["exponent"]), float(p["omega"])
        left = float(p["critical_time"]) - float(p["start_time"])
    except (ValueError, TypeError, KeyError):
        return []
    out = [f"The critical time is {left:g} after the start: the time limit of a run must be "
           "smaller than that."]
    if omega > 0:
        out.append(f"Successive swings shorten by the factor exp(2π/ω) = "
                   f"{am.log_periodic_scaling_ratio(omega):.3g} (the source's Eq. 19).")
    if abs(c) * math.hypot(m, omega) > -b * m:
        out.append(
            "With these values the level falls at times (|C| √(β² + ω²) is larger than -B β). "
            "Read as the source's model, where the growth rate is the crash size times the "
            "hazard rate, that would be a negative probability; the source's own fit of Fig. 3, "
            "the default here, is of this kind. As a description of a price curve the formula "
            "is unaffected.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' analyses say about the chosen parameters and network."""
    kind = _kind(spec.rule)
    if kind == "log-periodic":
        return _log_periodic_hints(p)
    if kind is None or getattr(graph, "kind", "none") != "static":
        return []
    return _portfolio_hints(graph, p) if kind == "portfolio" else _product_hints(graph, p)


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of one of these models before it starts, as sentences
    for the check an interface makes: a network of the wrong shape, an
    exponent out of range, a time limit beyond the critical time.  Empty for
    every other model."""
    kind = _kind(rule)
    out: list[str] = []
    if kind == "portfolio" and getattr(graph, "directed", False):
        from .engines.e2_portfolio import holdings

        try:
            holdings(graph, int(float(p[rule.banks])))
        except (ValueError, TypeError) as err:
            out.append(f"This network cannot be used: {err}.")
    elif kind == "product-space" and getattr(graph, "weights", None) is None:
        out.append(f"{spec.name} needs a network with link weights: the weight of a link is the "
                   "proximity of the two products.")
    elif kind == "log-periodic":
        left = float(p["critical_time"]) - float(p["start_time"])
        if not 0.0 < float(p["exponent"]) < 1.0:
            out.append("The exponent must lie strictly between 0 and 1.")
        if left <= 0:
            out.append("The critical_time must be later than the start_time.")
        elif max_time is not None and max_time >= left:
            out.append(f"The run would reach the critical time, where the growth rate is infinite and "
                       f"the model ends: set a time limit below {left:g} (critical_time - start_time).")
    return out
