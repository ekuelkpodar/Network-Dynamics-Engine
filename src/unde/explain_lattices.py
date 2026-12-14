"""Plain-language explanation of the two morphogens that react in cells and
diffuse between them (PM-032).  Hooked into :mod:`unde.explain`; each function
returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_lattices as closed
from .spec import ModelSpec, OdeRule

#: largest network for which the hints work out the modes of the network itself
_MAX_NODES_FOR_MODES = 600


def _mine(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "morphogens"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "Every node of the network is a cell. A cell holds some amount (a concentration) of each of "
        "two substances, X and Y, which the source calls morphogens.",
        "Inside a cell the two substances react: how fast each is made or used up depends on how "
        "much of both that cell holds. Three reaction systems of the source can be chosen: its two "
        "worked examples, and rates that change in proportion to the concentrations.",
        "Between two linked cells each substance leaks from the fuller cell to the emptier one, at a "
        "rate proportional to the difference: μ times the difference for X, ν times it for Y.",
        "A concentration cannot fall below zero: a substance that has run out in a cell is used up "
        "there only as fast as it arrives. In the first example the reaction that then runs short is "
        "the one that turns Y into X, so that cell also makes less X.",
        "If every cell holds the same amounts and the reactions balance, nothing changes: the uniform "
        "state. Diffusion alone would even out any difference. With reactions, and with one "
        "substance leaking faster than the other, small differences between cells can instead grow "
        "by themselves into a pattern of rich and poor cells. This is the instability the source "
        "describes.",
        "In the first example the amount of a catalyst, written γ, decides whether the uniform state "
        "is stable (γ below 0) or not (γ above 0). By default γ follows the source: it rises slowly "
        "from -1/4 to 1/16, falls back to 0 and stays there. The pattern that has formed meanwhile "
        "then stays, although the uniform state would be stable again.",
        "The cells start in the uniform state, each concentration displaced by a small random amount. "
        "Nothing else is random; the source's continuing molecular noise is not included.",
        "The equations are integrated in continuous time; the run needs a time limit and stops there. "
        "(A run of the linear system whose concentrations grow beyond all bounds, or a run that would "
        "take very long, is ended early and says so.)",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "spread_X and spread_Y: the difference between the richest and the poorest cell. They stay "
        "near zero while the tissue is uniform and rise when a pattern forms.",
        "empty_cells: the number of cells in which Y has run out. In the source's examples the "
        "growth of the pattern stops only when this happens in some cells.",
        "max_rate: the fastest change of any concentration. It falls to zero when the pattern has "
        "settled.",
        "mean_X and mean_Y, the averages over all cells, and gamma, the current value of γ.",
        "X and Y of every cell at the end (stored with a single run). On a ring, count the groups of "
        "neighbouring cells rich in Y: the source's first example gives three, sometimes four, on "
        "20 cells.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Whether the uniform state is stable for the chosen values, and with what spacing it breaks up."""
    if not _mine(spec.rule):
        return []
    reactions, mu, nu = str(p["reactions"]), float(p["mu"]), float(p["nu"])
    ramp = reactions == "example-1" and float(p["gamma_rate"]) > 0
    gamma = float(p["gamma_peak"] if ramp else p["gamma"])
    try:
        a, b, c, d = closed.turing_marginal_rates(
            reactions, gamma=gamma, beta=float(p["beta"]), a=float(p["a"]), b=float(p["b"]),
            c=float(p["c"]), d=float(p["d"]))
    except ValueError:
        return []
    out: list[str] = []
    at = f" (at the top of the ramp, γ = {gamma:.4g})" if ramp else ""
    if mu > 0 or nu > 0:
        case, rate = closed.turing_case(a, b, c, d, mu, nu)
        kinds = {"a": "all cells drift away from the uniform state together",
                 "b": "all cells oscillate together",
                 "c": "neighbouring cells drift in opposite directions",
                 "d": "stationary waves of a definite wave-length"}
        text = (f"In a large tissue{at} the fastest-changing departure from the uniform state is of the "
                f"source's case ({case}): {kinds[case]}. Its rate is {rate:.4g} per unit of time: "
                + ("positive, so the uniform state is unstable and the departure grows."
                   if rate > 1e-12 else
                   "not positive, so small departures from the uniform state die out."))
        if case == "d":
            wave = closed.turing_chemical_wave(a, b, c, d, mu, nu)[2]
            text += (f" The wave-length is {wave:.3g} cells along a line or ring of cells (the source's "
                     "Eq. 9.3).")
        out.append(text)
    n = int(getattr(graph, "n_nodes", 0) or 0)
    if graph is not None and 2 <= n <= _MAX_NODES_FOR_MODES and not getattr(graph, "directed", False):
        adjacency = graph.to_scipy().toarray()
        laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
        values = np.linalg.eigvalsh(0.5 * (laplacian + laplacian.T))
        rates = closed.turing_growth_rates(a, b, c, d, mu, nu, values)[:, 0].real
        best = int(np.argmax(rates))
        out.append(f"On this network of {n} cells{at} the fastest of its {n} patterns of departure "
                   f"changes at the rate {rates[best]:.4g}"
                   + (", so the uniform state is unstable here." if rates[best] > 1e-12 else
                      ", so the uniform state is stable here against small disturbances; a large "
                      "disturbance can still reach a patterned state where one exists."))
    if reactions == "example-2":
        out.append("For this reaction system the source prints that the uniform state is unstable when "
                   "k = 16 − β is outside 4.98 to 12.8; its own formulae give instability only for k "
                   "below 4 (β above 12), which is what the lines above use and what the simulation "
                   "shows.")
    if reactions == "linear":
        out.append("With linear reaction rates nothing limits the growth of an unstable pattern except "
                   "that concentrations cannot fall below zero; expect the run to end early with the "
                   "reason size-limit if the uniform state is unstable.")
    return out
