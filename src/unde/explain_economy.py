"""Plain-language explanation of the production-network shock model (PM-140).
Hooked into :mod:`unde.explain`; each function returns ``None`` (or nothing)
for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .spec import ModelSpec, ProductionNetworkRule


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, ProductionNetworkRule):
        return None
    return [
        "Every node is a sector of an economy. A link from one sector to another says that the "
        "first supplies the second; the weights of the links into a sector say how its spending on "
        "goods is divided among its suppliers. On an undirected network each of the two sectors "
        "supplies the other.",
        "Every sector produces from labour and from the goods it buys. The share α of its costs "
        "goes to labour and the rest, 1 − α, to goods. A sector may also use part of its own "
        "product (own_share); a sector that nobody supplies uses its own product only.",
        "Every sector gets its own random productivity shock, drawn once per run, independently of "
        "the others, with mean 0 and standard deviation σ. A shock makes the sector's product "
        "cheaper or dearer, and so reaches its customers, their customers, and so on.",
        "The model is not a process in time but an equilibrium in which all markets clear. In it "
        "the change of total output (the logarithm of real value added) is the sum of the shocks, "
        "each multiplied by the sector's influence. A sector's influence is also its share of all "
        "sales; the influences add up to 1.",
        "A run builds the influences one order of interconnection at a time: step 1 adds the direct "
        "customers of every sector, step 2 the customers of those, and so on, each order counting "
        "1 − α times less than the one before. The step axis is that order, not time. The run ends "
        "by itself when further orders change nothing, after about 30/α steps; no time limit is "
        "needed.",
        "The values reported at the end (influences, aggregate output and volatility) do not depend "
        "on how many steps were run: they come from solving the equilibrium equations directly. "
        "There is no initial condition. Runs differ only in the shocks drawn, so an ensemble shows "
        "how aggregate output is distributed.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, ProductionNetworkRule):
        return None
    return [
        "The node value 'influence': sectors that supply many others, or supply sectors that do, "
        "carry most of it. Compare it with 'degree' (direct customers) and 'second_order_degree' "
        "(customers of customers).",
        "The scalar aggregate_volatility, the standard deviation of total output, and "
        "amplification, which compares it with an economy of equally important sectors (1 means "
        "the shocks average out as fast as they can).",
        "Aggregate volatility as orders of interconnection are added: on a network with a few "
        "large suppliers it keeps rising well beyond the first order.",
        "The same model on networks of growing size: with equally important sectors volatility "
        "falls like 1/√n; on a star, or on a network with a heavy-tailed degree distribution, it "
        "falls more slowly or not at all.",
        "An ensemble of runs: the spread of aggregate_output equals aggregate_volatility. With "
        "shock_law 'uniform' or 'laplace' on a network dominated by one sector, the distribution of "
        "aggregate output is visibly not a normal one.",
    ]


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the results of the source say about the chosen network and parameters."""
    rule = spec.rule
    if not isinstance(rule, ProductionNetworkRule):
        return []
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 1:
        return []
    from .engines.e3_production import ProductionNetworkEngine

    engine = ProductionNetworkEngine()
    try:
        engine.check_params(spec, p, rule)
        data = engine._check(spec, graph, p, rule)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    n = int(graph.n_nodes)
    alpha, sigma = float(data["alpha"]), float(data["sigma"])
    v, d = data["influence"], data["degree"]
    norm = float(np.sqrt(v @ v))
    top = int(np.argmax(v))
    out = [
        f"Aggregate volatility is σ × ‖v‖₂ = {_fmt(sigma * norm)} (exact, the source's Sec. 3.1), "
        f"{_fmt(norm * np.sqrt(n))} times the value σ/√n = {_fmt(sigma / np.sqrt(n))} of an economy "
        f"of {n} equally important sectors.",
        f"The most influential sector is node {top}, with {_fmt(100 * float(v[top]))}% of all sales; "
        f"a shock to it moves total output by that fraction of the shock (the source's Eqs. 3 "
        "and 5).",
    ]
    bound = float(np.sqrt(alpha**2 * (3 - 2 * alpha) / n + alpha**2 * (1 - alpha) ** 2 * float(d @ d) / n**2))
    out.append(
        f"From the degrees alone ‖v‖₂ is at least {_fmt(bound)} (the proof of the source's "
        f"Theorem 2); the degrees have a coefficient of variation of {_fmt(float(data['cv']))} and "
        f"the largest is {_fmt(float(d.max()))} (the average is 1).")
    if float(d.max()) - float(d.min()) < 1e-9:
        out.append("All sectors have the same degree: the influences are all 1/n and the shocks "
                   "average out at the rate 1/√n, whatever α (a balanced economy, the source's "
                   "Theorem 4).")
    lonely = int(np.count_nonzero(np.asarray(graph.in_degree) == 0))
    if lonely:
        out.append(f"{lonely} of the {n} sectors have no supplier and use their own product only.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of this model before it starts and depends on the
    network as well as on the parameters (negative link weights, a list of own
    shares of the wrong length), as sentences for the check an interface
    makes.  Empty for every other model."""
    if not isinstance(rule, ProductionNetworkRule):
        return []
    if getattr(graph, "kind", "none") != "static" or not graph.n_nodes:
        return []
    from .engines.e3_production import ProductionNetworkEngine

    engine = ProductionNetworkEngine()
    try:
        engine.check_params(spec, p, rule)
    except ValueError:
        return []  # reported by the general parameter check
    try:
        engine._check(spec, graph, p, rule)
    except ValueError as exc:
        return [str(exc).removeprefix(f"{spec.id}: ").capitalize() + "."]
    return []
