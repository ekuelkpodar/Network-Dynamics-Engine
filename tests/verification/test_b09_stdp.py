"""Verification of PM-328, competitive Hebbian learning through
spike-timing-dependent plasticity (S. Song, K. D. Miller and
L. F. Abbott, Nature Neuroscience 3 (2000) 919-926)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from unde import simulate
from unde.analytic_stdp import (
    balanced_excitation,
    current_ratio_at_threshold,
    mean_conductance,
    stdp_is_competitive,
    stdp_window,
    stdp_window_integral,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-328")
P: dict[str, Any] = {q.name: q.default for q in M.params}
# the source collects its results only after a thousand seconds; these runs are shorter,
# which is why the comparisons below are of shape rather than of the last digit
SETTLE = 1500


def test_modification_window() -> None:
    """Section 1: the window strengthens before and weakens after, and weakens more overall."""
    a_plus, tau = P["a_plus"], P["tau_stdp"]
    a_minus = a_plus * P["ratio"]
    assert stdp_window(-0.001, a_plus, a_minus, tau, tau) > 0
    assert stdp_window(0.001, a_plus, a_minus, tau, tau) < 0
    # the largest changes are at the shortest spacings, and they die away over tens of ms
    assert stdp_window(-0.001, a_plus, a_minus, tau, tau) > stdp_window(-0.050, a_plus, a_minus,
                                                                        tau, tau)
    assert stdp_window(-tau, a_plus, a_minus, tau, tau) == pytest.approx(a_plus / math.e)
    # A- tau- > A+ tau+, so uncorrelated spikes weaken a synapse (Section 1)
    assert stdp_window_integral(a_plus, a_minus, tau, tau) < 0
    assert stdp_is_competitive(a_plus, a_minus, tau, tau)
    assert not stdp_is_competitive(a_plus, a_plus, tau, tau)


def test_conductances_split_in_two() -> None:
    """Figs. 2a and 2b: the synapses end at the ends of their range, fewer strong when faster.

    Roughly half of them are strong at a 10 Hz input and about a tenth
    at 40 Hz, with the middle of the range nearly empty.
    """
    slow = simulate(M, None, P, seed=1, max_steps=SETTLE).scalars
    fast = simulate(M, None, {**P, "rate_exc": 40.0}, seed=1, max_steps=SETTLE).scalars
    for run in (slow, fast):
        assert run["strong_synapses"] + run["weak_synapses"] > 0.75
        assert run["middling_synapses"] < 0.25
    assert slow["strong_synapses"] == pytest.approx(0.5, abs=0.15)
    assert fast["strong_synapses"] == pytest.approx(0.1, abs=0.08)
    assert slow["strong_synapses"] > 3 * fast["strong_synapses"]
    # and the starting strengths do not decide where they end up
    from_weak = simulate(M, None, {**P, "start_fraction": 0.5}, seed=2,
                         max_steps=SETTLE).scalars
    assert from_weak["strong_synapses"] == pytest.approx(slow["strong_synapses"], abs=0.15)


def test_total_excitation_is_held_steady() -> None:
    """Section 2: the total drive, not the individual synapses, is what is kept.

    The source reads this off the ratio of inhibitory to excitatory
    current with the potential held at threshold (Fig. 2d), which it
    finds slightly above one at every input rate.
    """
    runs = {rate: simulate(M, None, {**P, "rate_exc": rate}, seed=3, max_steps=SETTLE).scalars
            for rate in (10.0, 40.0)}
    drives = [run["excitatory_conductance"] for run in runs.values()]
    assert max(drives) < 1.3 * min(drives)        # four times the input, the same drive
    inhibitory = mean_conductance(int(P["n_inh"]), P["rate_inh"], P["g_inh"])
    assert inhibitory == pytest.approx(0.5)
    # that drive is the one that holds the mean potential at threshold
    assert balanced_excitation(inhibitory) == pytest.approx(0.444, abs=0.01)
    for run in runs.values():
        assert run["excitatory_conductance"] == pytest.approx(balanced_excitation(inhibitory),
                                                              rel=0.2)
        assert run["inhibition_excitation_ratio"] == pytest.approx(
            current_ratio_at_threshold(run["excitatory_conductance"], inhibitory), rel=1e-6)
        assert 0.8 < run["inhibition_excitation_ratio"] < 1.4
        # the cell fires irregularly, as a cell driven by fluctuations does
        assert run["coefficient_of_variation"] > 0.6


def test_firing_rate_is_regulated() -> None:
    """Fig. 2c: the output rate hardly moves with the input rate, unless the synapses are frozen.

    The source quotes about 1 Hz of output for each 5 Hz of input with
    the rule running, against more than 100 Hz with the conductances
    held fixed.
    """
    plastic = {rate: simulate(M, None, {**P, "rate_exc": rate}, seed=4,
                              max_steps=SETTLE).scalars["output_rate"]
               for rate in (10.0, 40.0)}
    settled = simulate(M, None, P, seed=5, max_steps=SETTLE).scalars["mean_conductance"]
    frozen = {rate: simulate(M, None, {**P, "rate_exc": rate, "start_fraction": settled}, seed=6,
                             max_steps=120, variant="frozen-synapses").scalars["output_rate"]
              for rate in (10.0, 40.0)}
    with_rule = (plastic[40.0] - plastic[10.0]) / 30.0
    without = (frozen[40.0] - frozen[10.0]) / 30.0
    assert 0 < with_rule < 1.0                 # at most a few Hz for each 5 Hz of input
    assert without > 10 * with_rule            # against a steep rise with the synapses frozen
    assert frozen[40.0] > 5 * plastic[40.0]


def test_weakening_must_dominate() -> None:
    """Fig. 2e: the output rate falls steeply as the weakening grows.

    With the ratio only just above one the cell fires fast and
    regularly; by 1.1 it is nearly silenced.
    """
    rates, variability = {}, {}
    for ratio in (1.01, 1.10):
        run = simulate(M, None, {**P, "ratio": ratio}, seed=7, max_steps=SETTLE).scalars
        rates[ratio], variability[ratio] = run["output_rate"], run["coefficient_of_variation"]
    assert rates[1.01] > 5 * rates[1.10]
    assert variability[1.10] > variability[1.01]
    # and with no excess weakening at all the rule stops competing (Section 1)
    assert not stdp_is_competitive(P["a_plus"], P["a_plus"], P["tau_stdp"], P["tau_stdp"])


def test_correlated_inputs_are_strengthened() -> None:
    """Figs. 5a and 5b: correlated groups win, but only if the correlations are brief.

    With a correlation time of 20 ms, which is the time scale of the
    window itself, the more correlated synapses end up stronger; at 200
    ms the effect goes away.
    """
    quick = simulate(M, None, {**P, "tau_c": 0.020}, seed=8, max_steps=1200,
                     variant="correlated-input").scalars
    slow = simulate(M, None, {**P, "tau_c": 0.200}, seed=8, max_steps=1200,
                    variant="correlated-input").scalars
    assert quick["input_gradient"] > 0.2
    assert slow["input_gradient"] < 0.5 * quick["input_gradient"]
