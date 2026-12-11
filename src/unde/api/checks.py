"""Experiment Builder checks: validate a configuration and explain where it sits.

Hints compare the chosen parameters with known thresholds.  Each says which
approximation it rests on; none of them changes the run.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import analytic, models
from ..spec import LinearRule
from ..substrates import StaticGraph, metrics


def check(model: str, graph: StaticGraph, params: dict[str, Any], variant: str | None,
          max_time: float | None, max_steps: int | None) -> dict[str, Any]:
    errors: list[str] = []
    hints: list[dict[str, str]] = []

    def hint(level: str, text: str) -> None:
        hints.append({"level": level, "text": text})

    try:
        spec = models.get(model)
    except KeyError as exc:
        return {"ok": False, "errors": [str(exc).strip("'\"")], "hints": []}
    try:
        p = spec.resolve_params(dict(params))
        rule = spec.rule_for(variant)
    except (ValueError, KeyError) as exc:
        return {"ok": False, "errors": [str(exc).strip("'\"")], "hints": []}

    if isinstance(rule, LinearRule):
        if rule.mode == "flow" and max_time is None:
            errors.append("This model runs in continuous time with no end state: set a time limit.")
        if rule.mode != "flow" and np.any(graph.out_degree == 0) and rule.operator != "L-left":
            errors.append("Some nodes have no links, so a walk from them is undefined. "
                          "Use a connected network.")
    recurrent = spec.id in {"PM-002", "PM-004", "PM-006"}
    if recurrent and max_time is None and max_steps is None:
        hint("warn", "This model can stay active indefinitely. Without a time limit it runs until "
             "it dies out or reaches the default limit of 50 million events.")

    k1, k2 = metrics.degree_moments(graph)
    tree = "estimate for random networks without short loops or degree correlations"
    if spec.id in {"PM-003", "PM-005"} and k2 > 2 * k1 and float(p["gamma"]) > 0:  # type: ignore[arg-type]
        lam = float(p["beta"]) / float(p["gamma"])  # type: ignore[arg-type]
        lam_c = analytic.sir_threshold_tree(graph)
        side = "above" if lam > lam_c else "below"
        what = ("large outbreaks are possible" if lam > lam_c
                else "outbreaks are expected to stay small")
        hint("info", f"β/γ = {lam:.3g} is {side} the epidemic threshold {lam_c:.3g} ({tree}): {what}.")
    if spec.id == "PM-002" and graph.n_edges <= 5_000_000 and float(p["mu"]) > 0:  # type: ignore[arg-type]
        lam = float(p["beta"]) / float(p["mu"])  # type: ignore[arg-type]
        bound = analytic.sis_threshold_lower_bound(graph)
        if lam < bound:
            hint("info", f"β/μ = {lam:.3g} is below 1/λmax = {bound:.3g}, a rigorous lower bound "
                 "on the threshold: the infection will die out.")
        else:
            hint("info", f"β/μ = {lam:.3g} is above 1/λmax = {bound:.3g}. That value is the "
                 "mean-field threshold and a lower bound on the true one, so persistence is "
                 "possible but not guaranteed on a sparse network.")
    if spec.id == "PM-015" and p.get("edge_probabilities") == "uniform" and k2 > k1:
        pc = analytic.bond_percolation_threshold(graph)
        prob = float(p["p"])  # type: ignore[arg-type]
        side = "above" if prob > pc else "below"
        hint("info", f"p = {prob:.3g} is {side} the percolation threshold {pc:.3g} ({tree}).")
    if spec.id == "PM-020" and np.isscalar(p["phi"]):
        phi = float(p["phi"])  # type: ignore[arg-type]
        window = analytic.watts_cascade_window_poisson(phi) if 0 < phi < 1 else None
        if window is None:
            hint("info", f"With threshold φ = {phi:.3g} no mean degree allows global cascades "
                 "on a Poisson random graph (Watts' cascade condition).")
        else:
            inside = window[0] < k1 < window[1]
            hint("info", f"Watts' cascade condition for a Poisson random graph with φ = {phi:.3g} "
                 f"allows global cascades for mean degree between {window[0]:.2f} and "
                 f"{window[1]:.2f}. This network's mean degree is {k1:.2f}: "
                 f"{'inside' if inside else 'outside'} that window. The condition is exact only "
                 "for Poisson random graphs.")
    if spec.source.substitute:
        hint("info", "Implemented from a substitute source: the registry's own source could not "
             "be read or does not define this process. See the model's details.")
    return {"ok": not errors, "errors": errors, "hints": hints}
