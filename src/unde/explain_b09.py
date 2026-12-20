"""Explanations for the models of batch B09 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b08`; each
function returns ``None`` for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    AuxinTransportRule,
    DynamicalSynapseRule,
    IdiotypicNetworkRule,
    KineticProofreadingRule,
    LeakyAccumulatorRule,
    ModelSpec,
    PlanarPolarityRule,
    PredictiveCodingRule,
    QuorumSensingRule,
    SelfOrganizingMapRule,
    StdpRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, LeakyAccumulatorRule):
        k, beta = _sym(spec, rule.leak_param), _sym(spec, rule.inhibition_param)
        theta = _sym(spec, rule.threshold_param)
        lines = [
            f"Every alternative has an accumulator. On each step it takes in its own evidence, loses a "
            f"share {k} of what it already holds, and is pushed down by {beta} times the total held by "
            "all the others.",
            "Noise is added to each accumulator on every step, so two alternatives with almost the same "
            "evidence can come out either way.",
        ]
        if not rule.linear:
            lines.append("An accumulator that falls to zero is held there, so a unit that has lost the "
                         "race cannot push its rivals up.")
        if rule.difference_criterion:
            lines.append(f"The choice is made when the leading accumulator is ahead of the next one "
                         f"by the threshold {theta}, not when it reaches that threshold itself.")
        else:
            lines.append(f"The choice is made when an accumulator reaches the threshold {theta}; "
                         f"with a threshold of zero the run lasts its whole length and the most "
                         f"active accumulator wins.")
        return lines
    if isinstance(rule, StdpRule):
        a_plus, ratio = _sym(spec, rule.a_plus_param), _sym(spec, rule.ratio_param)
        lines = [
            "One cell listens to a thousand excitatory inputs and a couple of hundred inhibitory "
            "ones, all firing at random, and fires whenever enough of them arrive together.",
            f"A synapse that fires just before the cell does is strengthened by {a_plus}; one that "
            f"fires just after is weakened by {ratio} times as much, so chance pairings weaken a "
            "synapse on balance.",
            "Nothing else holds the synapses in check: each is only kept inside zero and its "
            "largest allowed strength.",
        ]
        if rule.correlated:
            lines.append("The inputs do not fire independently: each carries a correlation "
                         "parameter, and those with larger ones fire together more often.")
        if rule.rate_spread:
            lines.append("The inputs fire at different rates, spread evenly from the lowest to "
                         "the highest.")
        if rule.frozen:
            lines.append("In this variant the synapses are frozen, so the cell simply responds to "
                         "its inputs with whatever strengths it started with.")
        return lines
    if isinstance(rule, QuorumSensingRule):
        rho = _sym(spec, rule.rho_param)
        lines = [
            "Each cell makes a signal molecule at a steady trickle, and makes much more of it when "
            "the signal is already there, so the production feeds on itself.",
            f"The signal leaks through the cell wall into the space between the cells, where the "
            f"room left for it depends on how tightly the cells are packed, {rho}.",
        ]
        if rule.well_mixed:
            lines.append("The space outside is treated as well mixed, so the whole colony is one "
                         "pair of numbers: how much signal is inside a cell and how much outside.")
        else:
            lines.append("Outside, the signal spreads along the layer of cells, decays, and "
                         "escapes from the top of the layer into the water above.")
        if rule.growing:
            lines.append("The layer thickens towards its final depth, and a detachment event can "
                         "shear part of it away.")
        return lines
    if isinstance(rule, SelfOrganizingMapRule):
        gain = _sym(spec, rule.gain_param)
        lines = [
            "Every unit in the array starts with random weights, and answers a signal by how well "
            "its weights line up with it.",
            f"The unit that answers most strongly turns its weights a little further towards that "
            f"signal, by the gain {gain}, and so do the units next to it in the array.",
            "The gain falls as the run goes on, so the array is thrown about early and settles "
            "later.",
        ]
        if rule.frequency:
            lines.append("The signals are sinusoids of random frequency, heard through a bank of "
                         "resonators; each unit listens to a handful of them, chosen at random, so "
                         "nothing in the wiring says which unit should prefer which frequency.")
        if rule.winner_only:
            lines.append("In this variant only the winning unit adapts, which is the comparison "
                         "that shows what the neighbours are for.")
        if rule.constant_gain:
            lines.append("In this variant the gain does not fall, so the array never settles.")
        return lines
    if isinstance(rule, DynamicalSynapseRule):
        return [
            "Every neuron holds a potential below the threshold of one, and nothing happens "
            "until an outside input nudges one of them over it.",
            "A neuron that crosses the threshold fires: it drops back by one and passes a share "
            "of each of its synapses on to every other neuron, which can carry them over in "
            "turn, so one nudge can set off an avalanche that runs out within the step.",
            "Each firing leaves its synapses short of transmitter, by the fraction u of what "
            "they had, so a busy neuron speaks more quietly next time.",
            "While a neuron is quiet its synapses refill towards their full strength over the "
            "slow time nu N, so the coupling of the network rises again.",
            "Those two pulls meet at one mean coupling, and it is close to the value at which an "
            "avalanche is as likely to grow as to die, which is why avalanches of every size "
            "appear without anyone tuning the network for them.",
        ]
    if isinstance(rule, PredictiveCodingRule):
        return [
            "Each small patch of the image is coded by a group of units whose activity, read "
            "through their learned basis, is the group's best guess at what the patch looks like.",
            "A unit one level up does the same for several neighbouring groups at once, and "
            "sends down its own guess at what their activity should be.",
            "Each group settles where the mismatch with the patch below and the mismatch with "
            "the guess from above are together as small as they can be, the guess from above "
            "counting for less the noisier it is taken to be.",
            "What is left over, the part of the activity the level above did not predict, is "
            "what the error-detecting units carry upwards; the bases are then nudged to make "
            "that leftover smaller next time.",
            "A short bar is a poor fit to what the level above expects of a natural scene, so "
            "the leftover is large, while a bar that runs on past the patch is exactly what it "
            "expects, so the leftover falls away and the unit looks endstopped.",
        ]
    if isinstance(rule, KineticProofreadingRule):
        return [
            "The right building block and a look-alike both bind the enzyme at the same rate, "
            "and the only difference between them is that the wrong one falls off again sooner.",
            "A bound block is not used straight away: the enzyme spends energy to push it into a "
            "short-lived intermediate, and the push is the same for either block.",
            "From that intermediate the block can still fall off, and again the wrong one falls "
            "off sooner, so the same single reading is applied a second time.",
            "Because the push costs energy and the way back is kept shut, the second reading is "
            "not undone by the first, and the error rate becomes the product of the two, that "
            "is, the square of what one reading gives.",
            "Stacking further driven intermediates in series raises the discrimination to a "
            "higher power still.",
        ]
    if isinstance(rule, AuxinTransportRule):
        return [
            "Every cell holds some auxin, and some of it leaks to the neighbours by itself.",
            "Each cell also pumps auxin out, and it puts its pumps on the side facing whichever "
            "neighbour holds the most, in proportion to that neighbour's share.",
            "So a cell that happens to be a little ahead is pumped at from all sides and gets "
            "further ahead, while its neighbours are drained.",
            "The leaking works against that, smoothing the differences out, and the balance "
            "between the two sets how far apart the peaks end up.",
            "If the leaking is strong enough, more than half the pumping, no pattern forms at "
            "all and the auxin stays even.",
        ]
    if isinstance(rule, IdiotypicNetworkRule):
        return [
            "Every clone of B cells carries one antibody shape, and an antibody recognises any "
            "other whose shape complements its own, so the clones stimulate each other.",
            "A clone answers the total of the antibody aimed at it, but only within a window: "
            "too little and it does nothing, too much and it is suppressed, so the response is "
            "bell-shaped.",
            "A stimulated clone multiplies and, after gearing up over a few days, pours out "
            "antibody, which is lost both by decaying and by binding into complexes with the "
            "antibody it recognises.",
            "The bone marrow keeps sending fresh clones with random shapes, and a clone that "
            "fails to expand is dropped again.",
            "Although the supply never stops, the network settles at a size of its own: "
            "newcomers must compete to stay, and the ones that do are a selection of the "
            "repertoire the animal keeps.",
        ]
    if isinstance(rule, PlanarPolarityRule):
        return [
            "Cells stand in a row, each with a near (proximal) and a far (distal) face.",
            "Frizzled on one cell's face binds Van Gogh on the face across the junction, so "
            "the two proteins pair up with their neighbours rather than with each other.",
            "Dishevelled binds Frizzled, and Prickle binds Van Gogh.",
            "Prickle and Van Gogh sitting on a face make Dishevelled fall off the Frizzled "
            "there faster, which is the feedback: whichever face is ahead drives the other "
            "protein out of it.",
            "A global signal makes Dishevelled a little harder to shake off the far face than "
            "the near one, which is all that decides which way the cell ends up pointing.",
            "Every protein stays inside the cell it started in; the model only moves it "
            "between the two faces and in and out of complexes.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to read in the results, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, LeakyAccumulatorRule):
        return [
            "chose_correct and decision_steps are the two halves of the answer: whether the right "
            "alternative won and how long it took, which is the speed-accuracy trade-off the "
            "threshold sets.",
            "net_leak is k - beta, the one number that decides the shape of the time-accuracy curve: "
            "zero makes the run a plain diffusion whose accuracy keeps improving, positive makes it "
            "level off.",
            "difference is how far the correct accumulator is ahead of the best of the others, and "
            "most_minus_next the same gap for whichever unit happens to lead.",
            "reached_threshold says whether the run ended on the criterion or simply ran out of "
            "steps, which is what tells a decision apart from a time-controlled response.",
        ]
    if isinstance(rule, StdpRule):
        return [
            "strong_synapses and weak_synapses are the shape of the outcome: the synapses end up "
            "at one end or the other, with few left in between, and the share that ends up strong "
            "falls as the inputs fire faster.",
            "excitatory_conductance is what stays put while that happens, which is the point: the "
            "rule holds the total drive on the cell near the level at which it fires on "
            "fluctuations.",
            "output_rate and coefficient_of_variation describe the cell that results: a rate that "
            "hardly moves with the input rate, and intervals as irregular as a random train.",
            "inhibition_excitation_ratio is the balance measure of Fig. 2d, slightly above one "
            "when the cell is in the balanced regime.",
            "input_gradient says whether the synapses that were strengthened are the ones with "
            "the stronger correlations, or the faster rates, depending on the variant.",
        ]
    if isinstance(rule, QuorumSensingRule):
        return [
            "switched_on is the answer in one word, and autoinducer_at_the_substratum the number "
            "behind it: a colony that has switched carries several times the resting signal.",
            "low_state and high_state are the two resting levels the well-mixed model allows at "
            "this density, and bistable says whether both exist, which is where hysteresis lives.",
            "decay_rate is d(rho), the loss of signal from a cell; it is the quantity the density "
            "acts through, so watch it fall as the cells pack in.",
            "thickness matters as much as density in the biofilm: the same colony switches on "
            "once the layer is deep enough for the signal not to escape from the top.",
            "external_stays_below_internal is a check on the model rather than a result: the "
            "signal outside the cells is always the weaker of the two.",
        ]
    if isinstance(rule, SelfOrganizingMapRule):
        return [
            "order_of_the_map is the result in one number: close to one when the units answer to "
            "features in order along the array, either way round, and near zero when they do not.",
            "turns_in_the_map counts the units that break that order, which the source's own maps "
            "also have one or two of.",
            "lowest_preference and highest_preference say how much of the range of signals the "
            "array has spread itself over.",
            "neighbour_similarity is the same thing measured on the weights rather than the "
            "answers, and is the measure to use on a two-dimensional array.",
            "final_gain says how far the adaptation has died away, which is what settles the map.",
        ]
    if isinstance(rule, DynamicalSynapseRule):
        return [
            "The share of avalanches of each size, in the run's events: a straight line on a "
            "log-log plot is the critical state, a steep fall is subcritical, and a bump near "
            "the size of the network is supercritical.",
            "The mean synaptic strength times u, which is the coupling the avalanches actually "
            "see; it settles near one however the recovery parameter alpha is set.",
            "The mean inter-spike interval against that coupling: the two trade off against "
            "each other, and the pair sits where the mean-field curves cross.",
            "The exponent of the best-matching power law, which passes -3/2, the value measured "
            "in cortical recordings, in the middle of the critical range.",
        ]
    if isinstance(rule, PredictiveCodingRule):
        return [
            "The length-tuning curve in the run's events: the response of the error-detecting "
            "units rises with the length of the bar and then falls once the bar passes the "
            "patch, which is endstopping.",
            "How many of the units are endstopped by more than half, and how strongly the "
            "strongest of them is.",
            "The optimisation function and the residual at level 1, which fall as the bases are "
            "learned.",
            "The residual at level 2, which says how much of the activity below the higher "
            "level manages to predict; the smaller it is, the more the feedback can suppress.",
        ]
    if isinstance(rule, KineticProofreadingRule):
        return [
            "The error fraction, against the f0 that one reading affords: driven hard it "
            "approaches f0 squared, and with the rejection path removed it never beats f0.",
            "The driven steps spent per product, which is far higher for the wrong block than "
            "for the right one; the source proposes measuring exactly that as hydrolysis per "
            "incorporation.",
            "The amounts of the intermediates, which settle to the steady state the closed form "
            "of Eq. 5 is read from.",
            "What happens as the driving is weakened towards equilibrium, where the advantage "
            "disappears, since a delay cannot be had without spending free energy.",
        ]
    if isinstance(rule, AuxinTransportRule):
        return [
            "The number of peaks and the spacing between them, which widens as passive "
            "transport is raised towards half the active strength.",
            "The spread of auxin over time: it grows from almost nothing below the threshold "
            "and dies away above it.",
            "The total auxin, which never changes, since the model only moves it about.",
            "The share of a cell's carrier facing each neighbour, which turns around when a "
            "neighbouring peak overtakes the one it had been pointing at.",
        ]
    if isinstance(rule, IdiotypicNetworkRule):
        return [
            "The number of clones over time: a peak early on, then a settled size, although far "
            "more clones were made than stayed.",
            "How that size changes with the chance that two random shapes match: sticky "
            "receptors leave a small network, specific ones a large one.",
            "The average number of connections a clone has, which stays well below what chance "
            "alone would give and hardly moves with the matching probability.",
            "In the two-clone network, the swing of the antibody concentrations, which keeps "
            "oscillating over a range of the complex-removal rate and stops altogether when "
            "that rate is raised too far.",
        ]
    if isinstance(rule, PlanarPolarityRule):
        return [
            "asymmetry: how far each cell's Dishevelled has gathered on its far face, from -1 "
            "to +1. The wild type settles the same way in every cell.",
            "asymmetry_distal_of_the_clone: a patch missing Frizzled turns the cell on its far "
            "side around, so this goes negative.",
            "asymmetry_proximal_of_the_clone: a patch missing Van Gogh does the same on its "
            "near side.",
            "A patch missing Dishevelled weakens its neighbours without turning them around, "
            "because they can still signal through Frizzled and Van Gogh.",
            "total_dsh, total_fz, total_pk, total_vang: these never move, and a run in which "
            "they do is a run that has gone wrong.",
        ]
    return None
