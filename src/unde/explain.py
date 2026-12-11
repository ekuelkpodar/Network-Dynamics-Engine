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
from .spec import (
    ActivationRule,
    BranchingRule,
    CompartmentalRule,
    Contact,
    LinearRule,
    LoadRule,
    ModelSpec,
    OdeRule,
    PointProcessRule,
    StructuralRule,
)
from .substrates import metrics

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
    elif isinstance(rule, OdeRule | PointProcessRule | BranchingRule | LoadRule | StructuralRule):
        out.extend(_how_phase4(spec, rule))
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


def _how_phase4(spec: ModelSpec, rule: Any) -> list[str]:
    """Sentences for the rules of engines E4-E7 and E10."""
    if isinstance(rule, OdeRule) and rule.system == "kuramoto":
        return [
            "Every node is an oscillator. Its state is a phase, an angle that keeps turning.",
            "Left alone, each oscillator turns at its own natural frequency. The natural "
            "frequencies are drawn at random from the chosen distribution "
            f"({_sym(spec, 'frequencies')}, centred on 0, width {_sym(spec, 'frequency_width')}), "
            "or are the values you give.",
            "Every link pulls the two oscillators it joins towards each other: an oscillator's "
            f"speed is its natural frequency plus {_sym(spec, 'coupling')} times the sum, over "
            "its neighbours, of the sine of (the neighbour's phase minus its own phase), times "
            "the weight of the link if links have weights. The coupling can be divided by the "
            "number of nodes or by the mean degree first.",
            "The run starts from phases drawn uniformly at random around the circle, unless "
            "you give the starting phases.",
            "The order parameter r measures how much the oscillators are in step: it is the "
            "length of the average of all phases seen as points on a circle. 0 means spread "
            "evenly, 1 means all at the same phase.",
            "Once frequencies and starting phases are drawn there is no further randomness. "
            "The equations are integrated numerically to high accuracy up to the time limit you set.",
        ]
    if isinstance(rule, PointProcessRule) and rule.process == "hawkes":
        return [
            "The model produces events in time. Without a network there is one stream of "
            "events; on a network every node has its own stream.",
            f"Every stream has a constant background rate {_sym(spec, 'lam')} of events.",
            f"Each event raises the rate of its own stream by {_sym(spec, 'alpha')}"
            f" and, on a network, the rate of every neighbouring node by {_sym(spec, 'alpha_cross')}"
            " (times the weight of the link if links have weights).",
            f"Every such rise then fades exponentially at rate {_sym(spec, 'beta')}. The rises "
            "from different events add up.",
            "The run starts at time 0 with no earlier events. Event times are sampled exactly, "
            "one event at a time, not on a time grid. For each event the run records whether it "
            "came from the background rate or was triggered by earlier events.",
        ]
    if isinstance(rule, OdeRule):
        return [
            "There is no network: the model follows one number, the fraction F of eventual "
            "buyers who have already bought.",
            f"Someone who has not bought yet buys at rate {_sym(spec, 'p')} + {_sym(spec, 'q')} × F: "
            f"a constant part ({_sym(spec, 'p')}, innovation) plus a part that grows with the "
            f"share who have already bought ({_sym(spec, 'q')}, imitation).",
            f"Sales at any time are {_sym(spec, 'm')} times the rate at which F grows.",
            "There is no randomness: the same parameters always give the same curve. The "
            "equation is integrated numerically to high accuracy up to the time limit you set.",
        ]
    if isinstance(rule, PointProcessRule):
        return [
            "There is no network: the model produces a stream of events in time.",
            f"Events arrive at a rate with two parts: a constant background {_sym(spec, 'mu')}, "
            "and a contribution from every earlier event that starts at "
            f"{_sym(spec, 'kappa')} × {_sym(spec, 'theta')} and decays exponentially at rate "
            f"{_sym(spec, 'theta')}. Each event therefore triggers {_sym(spec, 'kappa')} further "
            "events on average while the population is far from used up.",
            f"The whole rate is multiplied by the share of the population {_sym(spec, 'population')} "
            "that has not yet produced an event, so it falls to zero as the population is exhausted.",
            "Event times are sampled exactly, one event at a time, not on a time grid.",
        ]
    if isinstance(rule, BranchingRule):
        return [
            "There is no network: the model follows the size of successive generations.",
            "Every individual of a generation independently has 0, 1, 2, ... offspring with the "
            f"probabilities given in {_sym(spec, rule.offspring)}; the offspring form the next generation.",
            "The run ends when a generation is empty (the line is extinct) or at the generation limit.",
        ]
    if isinstance(rule, LoadRule):
        return [
            "One unit of traffic travels between every pair of connected nodes along the "
            "shortest path between them (split equally if there are several). A node's load is "
            "the amount passing through it.",
            f"Each node can carry (1 + {_sym(spec, rule.tolerance)}) times the load it has in the intact network.",
            "The chosen node(s) are removed. Paths reroute, loads are recomputed, and every node "
            "now above its capacity fails and is removed, all at once.",
            "This repeats until no node is overloaded. The damage is measured by G: the size of "
            "the largest connected part afterwards divided by its size before.",
        ]
    assert isinstance(rule, StructuralRule)
    q = _sym(spec, rule.occupation)
    if rule.process == "site-percolation":
        return [f"Every node is kept with probability {q}, independently, and removed otherwise.",
                "What is left falls into connected pieces. The run reports the largest one."]
    if rule.process == "bond-percolation":
        return [f"Every link is kept with probability {q}, independently, and removed otherwise. "
                "All nodes stay.",
                "What is left falls into connected pieces. The run reports the largest one."]
    if rule.process == "k-core":
        return [f"First every node is kept with probability {q} (1 means no damage).",
                f"Then every node with fewer than {_sym(spec, rule.k)} remaining neighbours is "
                "removed. Removing nodes lowers the count for others, so this is repeated until "
                "every remaining node has enough neighbours.",
                "What remains is the k-core. It can be empty."]
    return [
        "There are two networks, A and B, on the same set of nodes. A node works only if it "
        "is connected in both.",
        f"A fraction 1 − {q} of the nodes is removed at the start.",
        "The remaining nodes fall into clusters in network A. Links of B that join different "
        "A-clusters are cut. That splits B's clusters, so links of A that join different "
        "B-clusters are cut, and so on in turn.",
        "The run ends when nothing splits any more. The largest cluster left is connected in "
        "both networks; the run reports its size.",
    ]


def _phase4_hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    out: list[str] = []
    kind = getattr(graph, "kind", "none")
    if spec.id in {"PM-073", "PM-074"} and kind == "static":
        k1, k2 = metrics.degree_moments(graph)
        if k2 > k1:
            qc = analytic.bond_percolation_threshold(graph)
            q = float(p["occupation"])
            out.append(f"q = {q:.3g} is {'above' if q > qc else 'below'} the percolation threshold "
                       f"{qc:.3g} = 1/G₁′(1) (estimate for random networks without short loops or "
                       f"degree correlations): {'a giant component is expected' if q > qc else 'only small pieces are expected'}.")
    if spec.id == "PM-080" and kind == "multilayer":
        ka, kb = (2 * g.n_edges / g.n_nodes for g in graph.layers[:2])
        if abs(ka - kb) <= 0.05 * max(ka, kb) and ka > 0:
            pc = analytic.mutual_percolation_er_threshold((ka + kb) / 2)
            pv = float(p["p"])
            if pc >= 1:
                out.append(f"With mean degree {ka:.2f} the two networks cannot support each other "
                           "even with no nodes removed, if they are random graphs (p_c = 2.4554/⟨k⟩ > 1).")
            else:
                out.append(f"p = {pv:.3g} is {'above' if pv > pc else 'below'} the collapse threshold "
                           f"p_c = 2.4554/⟨k⟩ = {pc:.3g}, which holds for two random (Erdős–Rényi) "
                           "networks of equal mean degree. Below it the system fragments completely; "
                           "the change at the threshold is abrupt.")
    if spec.id == "PM-082":
        t = np.asarray(p["offspring"], float)
        mean = float(np.arange(t.size) @ t)
        ext = analytic.galton_watson_ultimate_extinction(t)
        out.append(f"The mean number of offspring is {mean:.3g}. A line started by one individual "
                   f"eventually dies out with probability {ext:.3g}"
                   + (" (certain, because the mean is at most 1)." if mean <= 1 else "."))
    if spec.id == "PM-024" and float(p["q"]) > float(p["p"]) > 0:
        ts, ss = analytic.bass_peak(float(p["p"]), float(p["q"]), float(p["m"]))
        out.append(f"Sales peak at time T* = ln(q/p)/(p+q) = {ts:.3g} with size m(p+q)²/4q = {ss:.4g}.")
    if spec.id == "PM-024" and float(p["q"]) <= float(p["p"]):
        out.append("With q ≤ p sales are highest at the start and fall from then on.")
    if spec.id == "PM-094":
        alpha, cross, beta = float(p["alpha"]), float(p["alpha_cross"]), float(p["beta"])
        if kind == "static" and graph.n_edges <= 5_000_000:
            n = analytic.hawkes_network_branching_ratio(graph, alpha, cross, beta)
            what = (f"The largest eigenvalue of the matrix (α + α× × links)/β is {n:.3g}: it plays "
                    "the role the branching ratio α/β plays for one stream (our extension of the "
                    "source's one-stream argument).")
        else:
            n = analytic.hawkes_branching_ratio(alpha, beta)
            what = f"Each event triggers n = α/β = {n:.3g} further events directly on average."
        if n < 1:
            what += " That is below 1, so the event rate settles down"
            if np.isscalar(p["lam"]) and (kind != "static" or cross == 0):
                rate = analytic.hawkes_stationary_rate(float(p["lam"]), alpha, beta)  # type: ignore[arg-type]
                what += (f" to λ/(1 − n) = {rate:.3g} per stream, and a share n of all events "
                         "is triggered by earlier events")
            what += "."
        else:
            what += (" That is 1 or more, so the event rate grows without bound: keep the time "
                     "limit short.")
        out.append(what)
    if spec.id == "PM-058" and kind == "static" and p["frequencies"] != "given" \
            and float(p["frequency_width"]) > 0 and graph.n_edges > 0:
        dist, width = str(p["frequencies"]), float(p["frequency_width"])
        n_nodes = graph.n_nodes
        scale = {"none": 1.0, "size": 1.0 / n_nodes,
                 "mean-degree": n_nodes / (2.0 * graph.n_edges)}[str(p["normalisation"])]
        k = float(p["coupling"]) * scale
        if graph.weights is None and graph.n_edges == n_nodes * (n_nodes - 1) // 2:
            kc = analytic.kuramoto_critical_coupling(dist, width) / n_nodes
            out.append(f"Every pair of nodes is linked. Coupling per link {k:.3g} is "
                       f"{'above' if k > kc else 'at or below'} the critical value 2/(π g(0) N) = {kc:.3g} "
                       "(exact for very many oscillators): "
                       + ("partial synchronisation is expected." if k > kc
                          else "the oscillators are expected to stay out of step."))
        elif graph.n_edges <= 5_000_000:
            est = analytic.kuramoto_network_critical_coupling(graph, dist, width)
            lo, hi = sorted(est.values())
            side = "above both" if k > hi else "below both" if k < lo else "between the"
            out.append(f"Coupling per link {k:.3g} is {side} estimates of the critical coupling: "
                       f"{est['eigenvalue']:.3g} (2/(π g(0)) divided by the largest adjacency "
                       f"eigenvalue) and {est['mean-field']:.3g} (2/(π g(0)) × ⟨k⟩/⟨k²⟩). Both are "
                       "approximations for well-connected networks without communities.")
    if spec.id == "PM-146":
        kappa = float(p["kappa"])
        out.append(f"Each event triggers κ = {kappa:.3g} further events on average at the start. "
                   + ("That is above 1, so a cascade can grow until the population limits it."
                      if kappa > 1 else "That is at most 1, so cascades stay small."))
    return out


def threshold_hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[dict[str, str]]:
    """Where the chosen parameters sit relative to known thresholds on this
    network.  Each statement names the approximation it rests on."""
    hints: list[dict[str, str]] = []

    def hint(text: str) -> None:
        hints.append({"level": "info", "text": text})

    for text in _phase4_hints(spec, graph, p):
        hint(text)
    if getattr(graph, "kind", "none") != "static":
        return hints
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
    if isinstance(rule, OdeRule) and rule.system == "kuramoto":
        return ["r, the order parameter, over time: near 0 the oscillators are out of step, "
                "near 1 they move together.",
                "The average of r over the second half of the run, as a summary of where it settles.",
                "Each node's final phase, and its average speed over the run next to its natural "
                "frequency: oscillators that have locked together share the same average speed.",
                "Repeat with stronger coupling: r stays small up to a critical coupling and rises beyond it."]
    if isinstance(rule, PointProcessRule) and rule.process == "hawkes":
        return ["Number of events and the average event rate over the run.",
                "The total event rate over time: bursts follow events.",
                "How many events came from the background rate and how many were triggered by "
                "earlier events.",
                "On a network: how many events each node produced."]
    if isinstance(rule, OdeRule):
        return ["F: the fraction of eventual buyers who have bought so far.",
                "Sales over time: they rise to a peak and fall when imitation outweighs "
                "innovation (q > p); otherwise they fall from the start.",
                "The time and size of the sales peak."]
    if isinstance(rule, PointProcessRule):
        return ["Number of events (cascade size) and when the last one happened.",
                "The event rate over time: bursts follow events.",
                "Across many runs: with κ above 1 a run either dies out after a few events or "
                "takes over most of the population."]
    if isinstance(rule, BranchingRule):
        return ["Whether the line died out, and in which generation.",
                "The size of each generation and the total number of individuals.",
                "Across many runs: the fraction extinct by each generation. With mean offspring "
                "above 1 a fraction of lines never dies out and grows without bound."]
    if isinstance(rule, LoadRule):
        return ["G: the largest connected part after the cascade, relative to before. 1 means no damage.",
                "How many nodes failed from overload, and in how many rounds.",
                "Compare the three ways of choosing the first node: on networks with hubs, "
                "removing one high-load node does far more damage than removing a random one."]
    if isinstance(rule, StructuralRule):
        if rule.process == "k-core":
            return ["The size of the k-core as a fraction of all nodes.",
                    "For k of 3 or more the core does not shrink smoothly as damage increases: "
                    "it disappears suddenly."]
        if rule.process == "mutual-percolation":
            return ["The size of the largest cluster connected in both networks, as a fraction of all nodes.",
                    "The number of stages the collapse took.",
                    "Vary p: unlike a single network, the system breaks down abruptly at a threshold."]
        return ["The size of the largest connected piece (giant component) as a fraction of all nodes.",
                "Vary the probability: below a threshold only small pieces remain; above it one "
                "piece spans a finite share of the network."]
    assert isinstance(rule, LinearRule)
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


def explain(model: str | ModelSpec, graph: Any = None,
            params: dict[str, Any] | None = None, variant: str | None = None,
            **param_kwargs: Any) -> Explanation:
    """Explain an implemented model.  With a graph, adds where the parameters
    (given, or the defaults) sit relative to known thresholds on it."""
    spec = model if isinstance(model, ModelSpec) else models.get(model)
    row = load_registry().get(spec.id)
    thresholds: list[str] = []
    if graph is None and "none" in spec.substrates:
        from .substrates import NoGraph

        graph = NoGraph()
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
