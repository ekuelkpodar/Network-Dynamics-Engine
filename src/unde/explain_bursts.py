"""Explanations for the network of spiking neurons of Izhikevich (PM-121) and
the SEIZ model of news and rumours (PM-165).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic
from .spec import ModelSpec, OdeRule


def _kind(rule: Any) -> str:
    if isinstance(rule, OdeRule) and rule.system in ("izhikevich-network", "seiz"):
        return str(rule.system)
    return ""


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "izhikevich-network":
        return [
            "Every neuron has two numbers: its membrane potential v, in millivolts, and a recovery "
            "variable u that follows v slowly and holds it back.",
            "Between spikes the potential changes at the rate 0.04 v² + 5 v + 140 − u + I, where I is "
            "the input the neuron receives, and u moves towards b·v at the rate a. A neuron with "
            "little input rests near −70 to −60 mV; with enough input its potential runs away "
            "upwards: a spike.",
            "When the potential has reached +30 mV the neuron has fired. Its potential is set back to "
            "c and its recovery variable is raised by d. The four numbers a, b, c, d decide the "
            "firing pattern: regular spiking with spikes that slow down, bursts, or fast spiking.",
            "A spike of one neuron changes the input of every other neuron at once, by the strength "
            "of the connection: upwards from an excitatory neuron, downwards from an inhibitory "
            "one. All neurons are connected to all, with strengths drawn at random.",
            "Every neuron also receives a noisy input, drawn afresh every millisecond, which stands "
            "for the input from the thalamus. A constant current can be added.",
            "The neurons of one kind differ from each other when heterogeneity is above 0: the "
            "excitatory ones range from regular spiking to chattering cells, the inhibitory ones "
            "from low-threshold spiking to fast spiking cells.",
            "Time advances in steps of one millisecond, exactly as in the program printed in the "
            "source. A run has no natural end: it needs a time limit, in milliseconds.",
        ]
    if kind == "seiz":
        return [
            "The population is divided into four groups. Susceptible individuals (S) have not heard "
            "the story. Infected individuals (I) have posted about it. Skeptics (Z) have heard it "
            "and do not post. Exposed individuals (E) have heard it and have not posted yet.",
            "A susceptible individual meets infected ones at the rate β times the infected share of "
            "the population. With probability p it becomes infected at once; otherwise it becomes "
            "exposed.",
            "A susceptible individual meets skeptics at the rate b times the share of skeptics. With "
            "probability l it becomes a skeptic; otherwise it becomes exposed.",
            "An exposed individual becomes infected in two ways: by meeting infected individuals, at "
            "the rate ρ times their share, or by itself, at the rate ε (after a delay of 1/ε on "
            "average).",
            "Infected individuals and skeptics stay what they are, and nobody enters or leaves: the "
            "four numbers always add up to the same population N.",
            "There is no network and no randomness: everyone can meet everyone, and the four numbers "
            "follow four differential equations. A run has no natural end and needs a time limit.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "izhikevich-network":
        return [
            "rate_excitatory and rate_inhibitory: spikes per neuron per second (Hz) of the two kinds "
            "of neurons, over the time since the previous row. Sharp peaks are moments at which "
            "many neurons fire together.",
            "mean_potential: the mean membrane potential in mV, a spike counted as +30 mV. With a "
            "single neuron it is that neuron's potential, sampled once per row.",
            "mean_rate_excitatory, mean_rate_inhibitory, mean_rate (in the summary): the rates over "
            "the whole run. The source reports about 8 Hz for its network.",
            "A single run also stores, for every neuron, its kind, its a, b, c, d and its number of "
            "spikes, and the list of all spikes (time and neuron) from which a raster plot can be "
            "drawn.",
            "Choose the time limit so that a row covers a whole number of milliseconds: a limit of "
            "1000 ms gives rows of 5 ms, a limit of 200 ms rows of 1 ms.",
        ]
    if kind == "seiz":
        return [
            "susceptible, exposed, infected, skeptic: the numbers in the four groups over time. The "
            "infected number is what the source compares with the number of tweets.",
            "Susceptible individuals only decrease; infected individuals and skeptics only increase; "
            "the exposed group first fills and then empties into the infected group.",
            "exposed_ratio (in the summary): the source's ratio R_SI of the rates into the exposed "
            "group to the rates out of it; peak_exposed: the largest size of the exposed group; "
            "final_infected_share: the infected share of the population at the end of the run.",
        ]
    return None


def _izhikevich_hints(p: dict[str, Any]) -> list[str]:
    ne, ni = int(float(p["n_excitatory"])), int(float(p["n_inhibitory"]))
    out = []
    for label, count, a, b in (("excitatory", ne, float(p["a_excitatory"]), float(p["b_excitatory"])),
                               ("inhibitory", ni, float(p["a_inhibitory"]), float(p["b_inhibitory"]))):
        if not count:
            continue
        rest = analytic.izhikevich_rest_potential(b)
        need = analytic.izhikevich_threshold_current(a, b)
        out.append(f"An {label} neuron with r = 0 and no input rests at {rest:.1f} mV; it fires "
                   f"repeatedly when its constant input is above about {need:.2f} (own algebra from "
                   "the source's Eqs. 1-2, for the differential equations; the 1 ms steps shift "
                   "the value slightly).")
    current = float(p["constant_input"])
    if current != 0:
        out.append(f"The constant input is {current:g}.")
    if ne and ni:
        drive = 0.5 * float(p["excitatory_weight"]) * ne
        brake = 0.5 * float(p["inhibitory_weight"]) * ni
        out.append(f"If every neuron fired once, a neuron would receive +{drive:g} mV from the "
                   f"excitatory and −{brake:g} mV from the inhibitory neurons on average (mean "
                   "strength times number). The source makes the inhibitory connections stronger "
                   "because there are four times fewer inhibitory neurons.")
    out.append("The run needs a time limit in milliseconds; the source simulates 1000 ms and reports "
               "irregular firing at about 8 Hz with rhythms near 10 and 40 Hz.")
    return out


def _seiz_hints(p: dict[str, Any]) -> list[str]:
    beta, b = float(p["contact_rate"]), float(p["skeptic_contact_rate"])
    rho, eps = float(p["exposed_contact_rate"]), float(p["incubation_rate"])
    prob, ell = float(p["adoption_probability"]), float(p["skeptic_probability"])
    out = []
    if rho + eps > 0:
        ratio = analytic.seiz_exposed_ratio(beta, b, rho, eps, prob, ell)
        out.append(f"R_SI = {ratio:.3g} (the source's Eq. 3): the rates into the exposed group over "
                   "the rates out of it. In the source's eight events the news stories mostly had "
                   "larger values than the rumours.")
    else:
        out.append("ρ and ε are both 0: exposed individuals never become infected.")
    out.append(f"Effective rates (the source's Table 2): susceptible to infected β·p = {beta * prob:.3g}, "
               f"to skeptic b·l = {b * ell:.3g}, to exposed through the infected β·(1−p) = "
               f"{beta * (1 - prob):.3g} and through skeptics b·(1−l) = {b * (1 - ell):.3g}.")
    if float(p["infected_0"]) == 0 and float(p["skeptic_0"]) == 0 and not (float(p["exposed_0"]) > 0 and eps > 0):
        out.append("Nobody is infected or skeptic at the start and no exposed individual can become "
                   "infected: nothing will change.")
    out.append("The run needs a time limit, in the unit of time of the rates.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' formulas say about the chosen parameters."""
    kind = _kind(spec.rule)
    try:
        if kind == "izhikevich-network":
            return _izhikevich_hints(p)
        if kind == "seiz":
            return _seiz_hints(p)
    except (ValueError, TypeError, KeyError):
        return []
    return []
