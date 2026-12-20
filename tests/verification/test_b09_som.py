"""Verification of PM-346, the self-organizing map (T. Kohonen,
Biological Cybernetics 43 (1982) 59-69)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_som import monotone_runs, order_measure, resonator_response, som_gain, som_update
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-346")
P: dict[str, Any] = {q.name: q.default for q in M.params}
SEEDS = (1, 2, 3, 4, 5)


def test_update_only_turns_the_weights() -> None:
    """Eq. 3: the correction rotates a weight vector without lengthening it."""
    weights = np.array([1.0, 0.0, 0.0])
    signal = np.array([0.0, 1.0, 0.0])
    moved = som_update(weights, signal, 0.5)
    assert np.linalg.norm(moved) == pytest.approx(1.0)
    assert moved @ signal > weights @ signal          # it has turned towards the signal
    assert moved[0] > 0 and moved[1] > 0
    assert som_update(weights, signal, 0.0) == pytest.approx(weights)
    # a larger gain turns it further, and the gain itself falls as 1/t
    assert som_update(weights, signal, 2.0) @ signal > moved @ signal
    assert som_gain(2.0, 0) == 2.0
    assert som_gain(2.0, 9) == pytest.approx(0.2)
    assert monotone_runs([1, 2, 3, 4]) == 0 and monotone_runs([1, 3, 2, 4]) == 2
    assert order_measure([1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert order_measure([5, 4, 3, 2, 1]) == pytest.approx(-1.0)


def test_resonator_bank() -> None:
    """The filters of Simulation 4 answer most strongly at their own frequency."""
    peaks = [1.0, 1.5, 2.0]
    at_one = resonator_response(1.0, peaks, 2.5)
    assert int(np.argmax(at_one)) == 0
    assert int(np.argmax(resonator_response(2.0, peaks, 2.5))) == 2
    # at its own frequency a second-order resonator answers with its quality factor
    assert resonator_response(1.5, [1.5], 2.5)[0] == pytest.approx(2.5)
    # and a sharper filter answers over a narrower range
    sharp = resonator_response(1.2, [1.5], 10.0)[0] / resonator_response(1.5, [1.5], 10.0)[0]
    broad = resonator_response(1.2, [1.5], 2.5)[0] / resonator_response(1.5, [1.5], 2.5)[0]
    assert sharp < broad


def test_frequency_map_comes_out_in_order() -> None:
    """Table 1: ten units sensitised to the training frequencies in order.

    The source's two experiments come out one ascending and one
    descending, each with at most one unit out of place.
    """
    runs = [simulate(M, None, P, seed=seed, max_steps=3000, variant="frequency-map")
            for seed in SEEDS]
    orders = [run.scalars["order_of_the_map"] for run in runs]
    assert sum(order > 0.9 for order in orders) >= 4      # ordered on nearly every seed
    assert float(np.mean(orders)) > 0.85
    directions = set()
    for run in runs:
        prefs = np.asarray(run.node["preference"])
        assert len(prefs) == 10
        assert run.scalars["turns_in_the_map"] <= 2       # Table 1 has one unit out of place
        assert P["train_low"] <= prefs.min() and prefs.max() <= P["train_high"]
        # the units spread over the training range rather than crowding one frequency
        assert prefs.max() - prefs.min() > 0.25
        directions.add(order_measure(prefs) > 0)
    assert directions == {True, False}                    # ascending and descending both appear


def test_neighbours_are_what_order_the_map() -> None:
    """Section 2: the order comes from the neighbours moving with the winner.

    Moving only the winning unit leaves the array as disordered as it
    started.
    """
    with_neighbours = [simulate(M, None, P, seed=seed, max_steps=3000,
                                variant="frequency-map").scalars["order_of_the_map"]
                       for seed in SEEDS]
    alone = [simulate(M, None, P, seed=seed, max_steps=3000,
                      variant="winner-only").scalars["order_of_the_map"]
             for seed in SEEDS]
    assert float(np.mean(with_neighbours)) > 0.85
    assert float(np.mean(alone)) < 0.7
    assert float(np.mean(with_neighbours)) > float(np.mean(alone)) + 0.2


def test_longer_range_orders_faster() -> None:
    """Simulation 3: moving the ring beyond the neighbours speeds the ordering up.

    On the square array the measure of order is how parallel the weight
    vectors of neighbouring units are.
    """
    square = {**P, "rows": 6.0, "cols": 6.0}
    for steps in (300, 1500):
        narrow = [simulate(M, None, square, seed=seed, max_steps=steps
                           ).scalars["neighbour_similarity"] for seed in (1, 2, 3)]
        wide = [simulate(M, None, {**square, "outer_gain": 0.25}, seed=seed, max_steps=steps
                         ).scalars["neighbour_similarity"] for seed in (1, 2, 3)]
        assert float(np.mean(wide)) > float(np.mean(narrow))
    # the map keeps improving with training either way
    early = simulate(M, None, square, seed=1, max_steps=100).scalars["neighbour_similarity"]
    late = simulate(M, None, square, seed=1, max_steps=1500).scalars["neighbour_similarity"]
    assert late > early


def test_gain_must_fall_for_the_map_to_settle() -> None:
    """Simulation 1: a gain that does not fall leaves the map unsettled.

    Comparing two runs of the same seed that differ only in length, the
    map with a falling gain barely moves over the extra steps while the
    one at constant gain is still being thrown about.
    """
    def drift(variant: str, seed: int) -> float:
        short = simulate(M, None, P, seed=seed, max_steps=2000, variant=variant)
        longer = simulate(M, None, P, seed=seed, max_steps=2400, variant=variant)
        moved = np.abs(np.asarray(longer.node["preference"])
                       - np.asarray(short.node["preference"]))
        return float(moved.mean())

    settling = float(np.mean([drift("frequency-map", seed) for seed in (7, 8)]))
    restless = float(np.mean([drift("constant-gain", seed) for seed in (7, 8)]))
    assert settling < 0.1 * (P["train_high"] - P["train_low"])
    assert restless > 3 * settling
    # the gain of the settling run really has fallen away by then
    run = simulate(M, None, P, seed=7, max_steps=2000, variant="frequency-map")
    assert run.scalars["final_gain"] < P["gain"] / 2
    assert run.scalars["final_gain"] == pytest.approx(
        P["gain"] / (1.0 + 1999 / P["gain_decay"]), rel=1e-6)
    assert math.isclose(simulate(M, None, P, seed=7, max_steps=2000,
                                 variant="constant-gain").scalars["final_gain"], P["gain"])
