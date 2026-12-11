"""Plain-language explanations of a model, generated from its specification.

Nothing here is free text about a particular model: the steps are derived
from the same rule the engine runs, so the explanation cannot drift from the
simulation.  Threshold statements come from :mod:`unde.analytic` and each says
which approximation it rests on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import analytic, models
from .registry import load_registry
from .spec import ActivationRule, CompartmentalRule, Contact, LinearRule, ModelSpec
from .substrates import StaticGraph, metrics

STATE_NAMES = {"S": "susceptible", "I": "infected", "R": "removed", "E": "exposed"}


def _state(code: str) -> str:
    return STATE_NAMES.get(code, code)


def _sym(spec: ModelSpec, name: str | None) -> str:
    if name is None:
        return ""
    if name.startswith("1-"):
        return f"1 − {_sym(spec, name[2:])}"
    try:
        return spec.param(name).symbol or name
    except KeyError:
        return name


def _a(word: str) -> str:
    return ("An " if word[0] in "aeiou" else "A ") + word


def how_it_works(spec: ModelSpec, variant: str | None = None) -> list[str]:
    """The model's rule as a list of plain sentences."""
    rule = spec.rule_for(variant)
    out: list[str] = []
    if isinstance(rule, CompartmentalRule):
        names = ", ".join(f"{_state(s)} ({s})" for s in rule.states)
        out.append(f"Every node is in one of {len(rule.states)} states: {names}.")
        for t in rule.transitions:
            if isinstance(t, Contact):
                out.append(
                    f"{_a(_state(t.src))} node becomes {_state(t.dst)} at rate {_sym(spec, t.rate)} "
                    f"for each {_state(t.by)} neighbour it has (times the link weight, on a "
                    "weighted network).")
            else:
                out.append(f"{_a(_state(t.src))} node becomes {_state(t.dst)} at rate "
                           f"{_sym(spec, t.rate)}, whatever its neighbours are doing.")
        out.append("Time is continuous. A rate r means the waiting time is random with mean 1/r "
                   "(exponentially distributed), so events happen one at a time, in random order.")
        out.append(f"The run starts with the chosen nodes {_state(rule.seed_state)} and all "
                   f"others {_state(rule.states[0])}. It ends when no further change is possible "
                   "or a limit is reached.")
    elif isinstance(rule, ActivationRule):
        out.append("Every node is either inactive or active. An active node stays active.")
        if rule.mechanism == "edge-probability":
            src = (f" The choice parameter '{rule.probability_source_param}' selects one "
                   "probability for all links or the link weights as probabilities."
                   if rule.probability_source_param else "")
            out.append(
                "When a node becomes active it gets exactly one chance to activate each inactive "
                f"neighbour it points to, succeeding with probability {_sym(spec, rule.probability)}, "
                f"independently for each link.{src}")
        else:
            if rule.influence == "inverse-in-degree":
                infl = "the fraction of its neighbours that are active"
            elif rule.influence == "edge-weight":
                infl = "the total weight of the links from its active neighbours"
            else:
                infl = ("the influence of its active neighbours (their fraction, or the total "
                        f"weight of their links, selected by '{rule.influence_param}')")
            if rule.thresholds == "uniform01":
                thr = ("its threshold, a number drawn uniformly between 0 and 1 for each node at "
                       "the start of each run")
            else:
                thr = f"its threshold {_sym(spec, rule.threshold_param)}"
            out.append(f"An inactive node becomes active as soon as {infl} is at least {thr}.")
        out.append("Time advances in rounds: all nodes that can activate in a round do so together. "
                   "The run ends in the first round in which nothing changes.")
    else:
        assert isinstance(rule, LinearRule)
        op = {
            "T-left": "moves along a link chosen in proportion to its weight (each node passes "
                      "its content to its neighbours in equal shares on an unweighted network)",
            "W-row": "replaces each node's value by the weighted average of its neighbours' values",
            "W-sym": "mixes each node's value with its neighbours', using the symmetric "
                     "normalisation D^-1/2 A D^-1/2",
            "L-left": "moves content along every link in proportion to the difference between "
                      "its two ends",
            "parameter": f"mixes values between neighbours, normalised as selected by "
                         f"'{rule.operator_param}'",
        }[rule.operator]
        if rule.mode == "walker":
            out.append(f"A single walker sits on one node and at every step {op.split(' (')[0]}.")
            if rule.restart:
                out.append(f"Before each step, with probability {_sym(spec, rule.restart)} it jumps "
                           "back to its start node instead.")
            out.append("The run records where the walker has been.")
        elif rule.mode == "flow":
            out.append("Every node holds a number. In continuous time the dynamics "
                       f"{op}, at rate {_sym(spec, rule.rate)}.")
            out.append("There is no randomness: the same start always gives the same result. "
                       "The solution is computed exactly at the requested times, not by small "
                       "time steps.")
        else:
            gain = "" if rule.gain == "1" else f", scaled by {_sym(spec, rule.gain) or rule.gain}"
            out.append(f"Every node holds a number. Each iteration {op}{gain}.")
            if rule.source_gain != "0":
                out.append(f"Then a share {_sym(spec, rule.source_gain)} of each node's starting value is added back.")
            out.append("There is no randomness. The run ends when the values stop changing "
                       "(to within numerical precision) or at the iteration limit.")
        if rule.conserves_sum:
            out.append("The total over all nodes stays constant.")
    return out


def threshold_hints(spec: ModelSpec, graph: StaticGraph, p: dict[str, Any]) -> list[dict[str, str]]:
    """Where the chosen parameters sit relative to known thresholds on this
    network.  Each statement names the approximation it rests on."""
    hints: list[dict[str, str]] = []

    def hint(text: str) -> None:
        hints.append({"level": "info", "text": text})

    k1, k2 = metrics.degree_moments(graph)
    tree = "estimate for random networks without short loops or degree correlations"
    if spec.id in {"PM-003", "PM-005"} and k2 > 2 * k1 and float(p["gamma"]) > 0:
        lam = float(p["beta"]) / float(p["gamma"])
        lam_c = analytic.sir_threshold_tree(graph)
        side = "above" if lam > lam_c else "below"
        what = ("large outbreaks are possible" if lam > lam_c
                else "outbreaks are expected to stay small")
        hint(f"β/γ = {lam:.3g} is {side} the epidemic threshold {lam_c:.3g} ({tree}): {what}.")
    if spec.id == "PM-002" and graph.n_edges <= 5_000_000 and float(p["mu"]) > 0:
        lam = float(p["beta"]) / float(p["mu"])
        bound = analytic.sis_threshold_lower_bound(graph)
        if lam < bound:
            hint(f"β/μ = {lam:.3g} is below 1/λmax = {bound:.3g}, a rigorous lower bound "
                 "on the threshold: the infection will die out.")
        else:
            hint(f"β/μ = {lam:.3g} is above 1/λmax = {bound:.3g}. That value is the "
                 "mean-field threshold and a lower bound on the true one, so persistence is "
                 "possible but not guaranteed on a sparse network.")
    if spec.id == "PM-015" and p.get("edge_probabilities") == "uniform" and k2 > k1:
        pc = analytic.bond_percolation_threshold(graph)
        prob = float(p["p"])
        side = "above" if prob > pc else "below"
        hint(f"p = {prob:.3g} is {side} the percolation threshold {pc:.3g} ({tree}).")
    if spec.id == "PM-020" and np.isscalar(p["phi"]):
        phi = float(p["phi"])  # type: ignore[arg-type]
        window = analytic.watts_cascade_window_poisson(phi) if 0 < phi < 1 else None
        if window is None:
            hint(f"With threshold φ = {phi:.3g} no mean degree allows global cascades "
                 "on a Poisson random graph (Watts' cascade condition).")
        else:
            inside = window[0] < k1 < window[1]
            hint(f"Watts' cascade condition for a Poisson random graph with φ = {phi:.3g} "
                 f"allows global cascades for mean degree between {window[0]:.2f} and "
                 f"{window[1]:.2f}. This network's mean degree is {k1:.2f}: "
                 f"{'inside' if inside else 'outside'} that window. The condition is exact only "
                 "for Poisson random graphs.")
    return hints


def what_to_watch(spec: ModelSpec, variant: str | None = None) -> list[str]:
    """The quantities a run reports, in words."""
    rule = spec.rule_for(variant)
    if isinstance(rule, CompartmentalRule):
        act = _state(rule.activation_state)
        return [
            "Nodes ever reached (cascade size): how many nodes were ever "
            f"{act}, initial ones included.",
            f"Peak {act}: the largest number of nodes {act} at the same time, and when.",
            "Time of last change: when the run stopped moving.",
            "Across many runs these vary: look at the whole distribution, not the average. Near "
            "a threshold most runs die out early and a few become large.",
        ]
    if isinstance(rule, ActivationRule):
        return [
            "Nodes ever reached (cascade size): how many nodes ended active, seeds included.",
            "Rounds until nothing changed.",
            "Across many runs cascade sizes are often split between small ones and ones that "
            "take over most of the network; the average describes neither.",
        ]
    if rule.mode == "walker":
        return ["Nodes visited at least once.", "Where the walker ended.",
                "How often each node was visited: in the long run proportional to its degree "
                "(strength, on a weighted network) on an undirected connected network."]
    return ["Smallest, largest and spread (standard deviation) of the node values over time.",
            "The total over all nodes" + (", which should stay constant." if rule.conserves_sum
                                           else ".")]


@dataclass
class Explanation:
    """Everything the Explain panel shows, also printable as text."""

    id: str
    name: str
    summary: str
    family: str
    engine: str
    mechanism: str
    steps: list[str]
    parameters: list[dict[str, Any]]
    watch: list[str]
    source: dict[str, Any]
    thresholds: list[str] = field(default_factory=list)
    notes: str = ""
    variant: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def __str__(self) -> str:
        lines = [f"{self.id}  {self.name}", self.summary, "", "How it works"]
        lines += [f"  - {s}" for s in self.steps]
        lines += ["", "Parameters"]
        for p in self.parameters:
            default = "no default, you must give a value" if p["default"] is None else (
                f"default {p['default']} ({'from the source' if p['origin'] == 'source' else 'chosen here'}: "
                f"{p['reason']})")
            label = f"{p['symbol']} ({p['name']})" if p["symbol"] else p["name"]
            lines.append(f"  - {label}: {p['meaning']}; {default}")
        lines += ["", "What to look at"] + [f"  - {s}" for s in self.watch]
        if self.thresholds:
            lines += ["", "On this network"] + [f"  - {s}" for s in self.thresholds]
        lines += ["", "Source", f"  {self.source['implemented_from']}",
                  f"  read: {self.source['locations']}"]
        if self.source.get("substitute"):
            lines.append(f"  (substitute for the registry's source: {self.source['registry_source']})")
        if self.notes:
            lines += ["", "Notes", f"  {self.notes}"]
        return "\n".join(lines)


def explain(model: str | ModelSpec, graph: StaticGraph | None = None,
            params: dict[str, Any] | None = None, variant: str | None = None,
            **param_kwargs: Any) -> Explanation:
    """Explain an implemented model.  With a graph, adds where the parameters
    (given, or the defaults) sit relative to known thresholds on it."""
    spec = model if isinstance(model, ModelSpec) else models.get(model)
    row = load_registry().get(spec.id)
    thresholds: list[str] = []
    if graph is not None:
        given = {**(params or {}), **param_kwargs}
        try:
            resolved = spec.resolve_params(given)
        except ValueError:
            resolved = None  # a parameter without a default was not given: no statement possible
        if resolved is not None:
            thresholds = [h["text"] for h in threshold_hints(spec, graph, resolved)]
    return Explanation(
        id=spec.id, name=spec.name, summary=spec.summary, family=row.family, engine=spec.engine,
        mechanism=row.mechanism, steps=how_it_works(spec, variant),
        parameters=[{"name": p.name, "symbol": p.symbol, "meaning": p.meaning, "default": p.default,
                     "origin": p.default_origin, "reason": p.default_reason,
                     "lower": p.lower, "upper": p.upper} for p in spec.params],
        watch=what_to_watch(spec, variant), source=spec.source.model_dump(),
        thresholds=thresholds, notes=spec.notes, variant=variant,
    )
