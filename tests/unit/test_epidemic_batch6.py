"""Unit tests for the engine and spec additions behind PM-012, PM-013 and
PM-122: several seed states and product rates in compartmental rules, and the
one-step contagion rule with its engine.  (Checks against exact results are in
``tests/verification/test_e1_coinfection.py`` and ``test_e1_step.py``.)"""

from __future__ import annotations

import numpy as np
import pytest

import unde
from unde.engines import ENGINES, RULE_ENGINES, engine_for
from unde.engines.e1_step import StepContagionEngine, _drive, _mates
from unde.engines.rng import seed_state
from unde.models import get
from unde.spec import CompartmentalRule, Contact, Spontaneous, StepContagion, StepContagionRule


# ------------------------------------------------- compartmental additions
def test_seed_states_must_start_with_the_seed_state_and_avoid_the_first_state() -> None:
    def rule(seed_states: tuple[str, ...]) -> CompartmentalRule:
        return CompartmentalRule(states=("S", "A", "B"),
                                 transitions=(Contact(src="S", dst="A", by="A", rate="x"),),
                                 seed_state="A", activation_state="A", seed_states=seed_states)

    assert rule(("A", "B")).seed_states == ("A", "B")
    for bad in (("B", "A"), ("A", "C"), ("A", "S")):
        with pytest.raises(ValueError):
            rule(bad)


def test_initial_nodes_take_the_seed_states_in_turn() -> None:
    g = unde.graphs.ring(12)
    run = unde.simulate("PM-013", g, beta=0.0, cooperativity=1.0, gamma=0.0, initial=[3, 7, 9], seed=1,
                        max_time=1.0)
    states = run.scalars["states"]
    start = run.node["initial_state"]
    assert [states[start[v]] for v in (3, 7, 9)] == ["A", "B", "A"]
    assert (start != 0).sum() == 3
    # chosen at random: five nodes, three with A and two with B
    run = unde.simulate("PM-013", g, beta=0.0, cooperativity=1.0, gamma=0.0, initial=5, seed=2, max_time=1.0)
    assert run.scalars["final_A"] == 3 and run.scalars["final_B"] == 2 and run.scalars["final_S"] == 7


def test_single_seed_models_are_unchanged() -> None:
    """Fixed-seed SIR and SEIR ensembles give the numbers the engine gave
    before seed states were generalised (recorded by running the unmodified
    engine on the same inputs)."""
    g = unde.graphs.erdos_renyi(300, 6.0, seed=1)
    ens = unde.ensemble("SIR", g, beta=0.4, gamma=1.0, n=50, initial=3, seed=12)
    assert ens.scalars["cascade_size"].tolist()[:8] == [206, 228, 214, 5, 212, 217, 244, 185]
    ens = unde.ensemble("SEIR", g, beta=0.4, sigma=1.0, gamma=1.0, n=50, initial=[4, 9], seed=12)
    assert ens.scalars["cascade_size"].tolist()[:8] == [214, 3, 200, 209, 199, 233, 7, 220]


def test_a_rate_can_be_a_product_of_parameters() -> None:
    from unde.engines.e1_discrete import _rate_value

    assert _rate_value({"a": 2.0, "b": 0.25}, "a*b") == 0.5
    assert _rate_value({"a": 2.0}, "a") == 2.0
    # cooperativity 0: nobody can catch a second disease
    g = unde.graphs.complete(30)
    ens = unde.ensemble("PM-013", g, beta=0.5, cooperativity=0.0, n=40, initial=6, seed=3)
    for s in ("AB", "aB", "Ab", "ab"):
        assert np.all(ens.scalars[f"final_{s}"] == 0)
    assert np.all(ens.scalars["cascade_size"] == 0)


def test_compartmental_rule_text_lists_grouped_neighbour_states() -> None:
    steps = unde.explain("PM-013").steps
    assert sum("becomes" in s for s in steps) == 12  # six infections, six recoveries
    assert any("β × C" in s for s in steps)
    assert unde.explain("SIR").steps[1].startswith("A susceptible node becomes infected at rate β for each infected")


# ------------------------------------------------------ one-step contagion
def test_rule_validation() -> None:
    one = StepContagion(name="x", after="y", strength="p")
    two = StepContagion(name="u", after="v", strength="q")
    StepContagionRule(susceptible="s", contagions=(one,), cycle="n", drive="r")
    with pytest.raises(ValueError):
        StepContagionRule(susceptible="s", contagions=())
    with pytest.raises(ValueError):
        StepContagionRule(susceptible="x", contagions=(one,))  # state names must differ
    with pytest.raises(ValueError):
        StepContagionRule(susceptible="s", contagions=(one, two))  # no tie rule
    with pytest.raises(ValueError):
        StepContagionRule(susceptible="s", contagions=(one, two), tie="t", cycle="n")


def test_engine_dispatch() -> None:
    for model in ("PM-012", "PM-122"):
        assert isinstance(engine_for("E1", get(model).rule), StepContagionEngine)
    assert engine_for("E1", get("PM-013").rule) is ENGINES["E1"]
    assert ("E1", "step-contagion") in RULE_ENGINES
    assert isinstance(get("PM-013").rule.transitions[-1], Spontaneous)


def test_parameter_checks() -> None:
    g = unde.graphs.ring(20)  # mean degree 2
    with pytest.raises(ValueError, match="link probability"):
        unde.simulate("PM-122", g, sigma=1.5)  # 2 sigma / K = 1.5
    unde.simulate("PM-122", g, sigma=1.5, link_probabilities="equal", max_steps=5)
    with pytest.raises(ValueError, match="link probability"):
        unde.simulate("PM-122", g, sigma=2.5, link_probabilities="equal")
    with pytest.raises(ValueError, match="whole number"):
        unde.simulate("PM-122", g, sigma=0.5, n_states=2.5)
    with pytest.raises(ValueError):
        unde.simulate("PM-122", g, sigma=0.5, n_states=1)
    with pytest.raises(ValueError, match="positive"):
        unde.simulate("PM-012", g, T_red=0.5, T_blue=0.5, alpha=0.0)
    with pytest.raises(ValueError):
        unde.simulate("PM-012", g, T_red=1.5, T_blue=0.5, alpha=0.5)
    with pytest.raises(ValueError):
        unde.simulate("PM-012", g, T_red=0.5, T_blue=0.5, alpha=0.5, tie="green")
    with pytest.raises(ValueError, match="undirected"):
        unde.simulate("PM-012", unde.StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True),
                      T_red=0.5, T_blue=0.5, alpha=0.5)


def test_competing_run_bookkeeping() -> None:
    g = unde.graphs.erdos_renyi(400, 5.0, seed=4)
    run = unde.simulate("PM-012", g, T_red=0.5, T_blue=0.7, alpha=0.5, initial=[0, 1], seed=6)
    sc = run.scalars
    assert run.stop_reason == "absorbed"
    assert sc["states"] == ["susceptible", "red", "recovered from red", "blue", "recovered from blue"]
    assert sc["final_red"] == 0 and sc["final_blue"] == 0
    assert sc["total_red"] == sc["final_recovered_from_red"]
    assert sc["total_blue"] == sc["final_recovered_from_blue"]
    assert sc["fraction_red"] == sc["total_red"] / 400
    counts = np.stack([run.series[s] for s in sc["states"]], axis=1)
    assert np.all(counts.sum(axis=1) == 400)
    # red ticks at multiples of 1/2 and blue at whole numbers: recorded times are multiples of 1/2
    assert np.allclose(run.t * 2, np.round(run.t * 2))
    assert sc["duration"] <= run.t[-1]
    final = run.node["final_state"]
    assert np.array_equal(np.bincount(final, minlength=5), counts[-1])
    # recovered nodes never change again
    assert np.all(np.diff(run.series["recovered from red"]) >= 0)
    # the same seed gives the same run; an ensemble member equals the single run
    again = unde.simulate("PM-012", g, T_red=0.5, T_blue=0.7, alpha=0.5, initial=[0, 1], seed=6)
    assert np.array_equal(again.node["final_state"], final)
    ens = unde.ensemble("PM-012", g, T_red=0.5, T_blue=0.7, alpha=0.5, initial=[0, 1], seed=6, n=3)
    assert ens.scalars["total_red"][0] == sc["total_red"]


def test_nearly_equal_tick_times_are_one_instant() -> None:
    """25 x 0.28 is 7.000000000000001 in floating point, a hair after blue's
    seventh tick; the two ticks must still be one instant, so that the tie
    rule (and not the rounding) decides a node both diseases reach at time 7."""
    assert 25 * 0.28 > 7.0
    # red needs 25 steps along a path of 25 links, blue 7 steps along 7 links; they meet at node 25
    edges = [(i, i + 1) for i in range(32)]
    g = unde.StaticGraph.from_edges(33, *zip(*edges, strict=True))
    # the node infected at time 7 recovers one step of its own disease later, which ends the run
    for tie, red_total, blue_total, end in (("red", 26, 7, 7.28), ("blue", 25, 8, 8.0)):
        run = unde.simulate("PM-012", g, T_red=1.0, T_blue=1.0, alpha=0.28, tie=tie, initial=[0, 32], seed=1)
        assert run.scalars["total_red"] == red_total and run.scalars["total_blue"] == blue_total
        assert run.scalars["duration"] == pytest.approx(7.0) and run.t[-1] == pytest.approx(end)
        assert np.all(np.diff(run.t) > 1e-6)  # one recorded step per instant


def test_excitable_cycle_and_end_state() -> None:
    """One element fires at time 0 with nothing to excite: it is refractory
    for n - 2 steps and resting again after n - 1, and the run then ends."""
    g = unde.StaticGraph.from_edges(2, [0], [1])
    for n_states in (2, 3, 6):
        run = unde.simulate("PM-122", g, sigma=0.0, n_states=n_states, initial=[0], seed=1)
        assert run.stop_reason == "absorbed"
        assert run.series["excited"].tolist() == [1] + [0] * (n_states - 1)
        assert run.series["refractory"].tolist() == [0] + [1] * (n_states - 2) + [0]
        assert run.series["resting"][-1] == 2 and run.t[-1] == n_states - 1
        assert run.scalars["duration"] == 0.0 and run.scalars["total_excited"] == 1


def test_stimulus_draws_have_the_right_rate() -> None:
    code = np.zeros(200_000, np.int8)
    code[::2] = 1  # not resting: cannot be excited
    mark = np.zeros(code.size, np.int8)
    reached = np.empty(code.size, np.int32)
    for lam in (0.003, 0.4):
        mark[:] = 0
        n = _drive(lam, code, mark, 1, reached, 0, seed_state(np.uint64(5)))
        hit = reached[:n]
        assert np.all(hit % 2 == 1) and np.unique(hit).size == n
        expected = 100_000 * lam
        assert abs(n - expected) < 5 * np.sqrt(expected * (1 - lam))
    mark[:] = 0
    assert _drive(1.0, code, mark, 1, reached, 0, seed_state(np.uint64(5))) == 100_000
    assert _drive(0.0, code, mark, 1, reached, 0, seed_state(np.uint64(5))) == 0


def test_link_mates_pair_the_two_directions() -> None:
    g = unde.graphs.erdos_renyi(50, 4.0, seed=3)
    mate = _mates(g)
    rows = np.repeat(np.arange(50), np.diff(g.indptr))
    assert np.array_equal(rows[mate], g.indices) and np.array_equal(g.indices[mate], rows)
    assert np.array_equal(mate[mate], np.arange(mate.size))


def test_explanations_and_hints() -> None:
    g = unde.graphs.erdos_renyi(500, 6.0, seed=1)
    told = unde.explain("PM-012", g, T_red=0.6, T_blue=0.8, alpha=0.5)
    assert told.steps and told.watch and "grows" in told.thresholds[0]
    told = unde.explain("PM-012", g, T_red=0.05, T_blue=0.8, alpha=0.5)
    assert "Red is at or below" in told.thresholds[0]
    told = unde.explain("PM-122", g, sigma=1.3, r=0.01)
    assert "above the critical branching ratio" in told.thresholds[0] and "dB" in told.thresholds[1]
    told = unde.explain("PM-013", g, beta=0.12, cooperativity=4.0)
    assert "between 1/2 and 1" in told.thresholds[0]
