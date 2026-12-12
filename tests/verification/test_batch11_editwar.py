"""Verification of PM-315, the collaborative edit-conflict model (engine E12).

Source: Török, Iñiguez, Yasseri, San Miguel, Kaski, Kertész, "Opinions,
Conflicts and Consensus: Modeling Social Dynamics in a Collaborative
Environment", Phys. Rev. Lett. 110, 088701 (2013), read as arXiv:1207.4914v2
with its Supplementary Material.

The model is checked (a) by hand on single meetings, (b) against a second
implementation and against cases whose outcome can be derived exactly, (c)
against the two closed forms of the source (the limit of oscillation and the
boundary of regime III), and (d) against what the source's Figs. 2 and 4 show.
The start of the runs in (d) is three groups chosen by the implementers (the
source's own start does not give the groups it describes; REGISTRY_ISSUES
13.D.2 and 14.G), so (d) says that the source's picture appears with that
start, not that the source's runs were repeated.  Values "read from a figure"
were read by eye from the rendered figure.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from unde import analytic, models, simulate
from unde.engines import ENGINES
from unde.engines.e12_medium import medium_meeting, outside_tolerance, three_groups, time_step
from unde.engines.rng import randint, uniform
from unde.engines.stepped import SteppedState
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph

E12 = ENGINES["E12"]
Floats = np.ndarray[Any, np.dtype[np.float64]]


def _values(x: Any) -> InitSpec:
    return InitSpec(mode="values", values=[float(v) for v in x])


def _start(params: dict[str, Any], init: InitSpec, seed: int = 0) -> SteppedState:
    """A run at its initial condition, to be advanced step by step."""
    spec = models.get("PM-315")
    state = E12.initialise(E12.compile(spec, NoGraph(), spec.resolve_params(params)), init, seed)
    assert isinstance(state, SteppedState)
    return state


def _advance(state: SteppedState, steps: int = 1) -> str:
    return str(E12.advance(state, StopSpec(max_steps=state.step + steps)))


# ------------------------------------------------------------------ by hand
def test_medium_meeting_by_hand() -> None:
    """The two rules for an agent meeting the medium, with numbers that are
    exact in binary.

    Agent at 0.25, medium at 0.75, eps_A = 0.25, mu_A = 0.5.  The distance 0.5
    is above the tolerance, so the medium moves half of it: A = 0.5, moved
    0.25; the agent stays.  Now the distance is exactly 0.25 = eps_A, and the
    source's condition for the agent to adapt is |x - A| <= eps_A: the agent
    moves half the distance, to 0.375, and the medium stays.
    """
    x, c = np.array([0.25]), np.array([0.75, 0.0, 0.0])
    assert medium_meeting(x, c, 0, 0.25, 0.5) == 0.25
    assert x.tolist() == [0.25] and c[0] == 0.5
    assert medium_meeting(x, c, 0, 0.25, 0.5) == 0.0
    assert x.tolist() == [0.375] and c[0] == 0.5
    # an agent above the medium: the medium moves up, by a quarter of the distance
    x, c = np.array([1.0]), np.array([0.5, 0.0, 0.0])
    assert medium_meeting(x, c, 0, 0.25, 0.25) == 0.125 and c[0] == 0.625 and x[0] == 1.0


def _second_implementation(x: list[float], medium: float, rng: Any, steps: int, eps_t: float,
                           mu_t: float, eps_a: float, mu_a: float, p_new: float) -> tuple[list[float], float, float]:
    """The model written out again in plain Python from the source's text,
    drawing its random numbers from the same stream in the same order."""
    n, total = len(x), 0.0
    for _ in range(steps):
        if p_new > 0:
            for i in range(n):
                if uniform(rng) < p_new:
                    x[i] = uniform(rng)
        for _ in range(n):
            i = randint(rng, n)
            j = randint(rng, n - 1)
            j += j >= i
            if abs(x[i] - x[j]) < eps_t:  # Eq. (1)
                x[i], x[j] = x[i] + mu_t * (x[j] - x[i]), x[j] + mu_t * (x[i] - x[j])
            k = randint(rng, n)
            if abs(x[k] - medium) > eps_a:
                new = medium + mu_a * (x[k] - medium)
                total += abs(new - medium)
                medium = new
            else:
                x[k] = x[k] + mu_a * (medium - x[k])
    return x, medium, total


@pytest.mark.parametrize("params", [
    {"eps_A": 0.075, "mu_A": 0.45}, {"eps_A": 0.15, "mu_A": 0.7, "mu_T": 0.3},
    {"eps_A": 0.3, "mu_A": 0.1, "p_new": 0.05}, {"eps_A": 0.075, "mu_A": 0.2, "eps_T": 0.1, "share_low": 0.3},
])
def test_time_step_matches_independent_implementation(params: dict[str, Any]) -> None:
    """Twenty time steps of 40 agents against a second implementation that
    shares only the stream of random numbers."""
    state = _start(params, InitSpec(mode="random", count=40), seed=11)
    d, p = state.data, state.compiled.params
    x, medium, total = _second_implementation(
        d["x"].tolist(), float(d["c"][0]), d["rng"].copy(), 20, float(p["eps_T"]), float(p["mu_T"]),
        float(p["eps_A"]), float(p["mu_A"]), float(p["p_new"]))
    _advance(state, 20)
    assert state.step == 20  # none of these cases reaches consensus that early
    np.testing.assert_allclose(d["x"], x, rtol=0, atol=1e-12)
    assert d["c"][0] == pytest.approx(medium, abs=1e-12) and d["c"][1] == pytest.approx(total, abs=1e-9)
    assert total > 0


# ------------------------------------------------------------ exact results
@pytest.mark.parametrize(("opinion", "eps_a", "mu_a", "seed"), [
    (0.0, 0.05, 0.3, 1), (1.0, 0.1, 0.5, 2), (0.5, 0.02, 0.2, 3), (0.25, 0.01, 0.9, 4), (0.5, 0.6, 0.3, 5),
])
def test_agents_of_one_opinion_pull_the_medium_geometrically(opinion: float, eps_a: float, mu_a: float,
                                                             seed: int) -> None:
    """All agents hold one opinion x.  Whoever meets the medium, the distance
    |x - A| is multiplied by 1 - mu_A, until it is at most eps_A; the pair
    meetings change nothing while the agents agree.  So the number m of moves
    of the medium, its final opinion x + (A0 - x)(1 - mu_A)^m and the conflict
    S = |A0 - x| (1 - (1 - mu_A)^m) are known exactly from its random start
    A0.  From then on every agent is within the tolerance: consensus, at the
    end of the time step in which the m-th move happens."""
    n = 12
    r = simulate("PM-315", eps_A=eps_a, mu_A=mu_a, initial=_values([opinion] * n), seed=seed, max_steps=50)
    a0 = r.scalars["initial_medium"]
    moves, conflict = analytic.medium_moves_to_tolerance(abs(a0 - opinion), eps_a, mu_a)
    assert r.stop_reason == "absorbed" and r.scalars["consensus"] == 1
    assert r.scalars["cumulative_conflict"] == pytest.approx(conflict, abs=1e-12)
    assert r.scalars["medium"] == pytest.approx(opinion + (a0 - opinion) * (1 - mu_a) ** moves, abs=1e-12)
    # the m moves are the first m meetings with the medium: step ceil(m / n), or none at all
    assert r.scalars["relaxation_time"] == -(-moves // n)
    final = r.node["final_opinion"]
    lo, hi = sorted((opinion, r.scalars["medium"]))
    assert np.all((final >= lo - 1e-15) & (final <= hi + 1e-15))
    if opinion == 0.5 and eps_a == 0.6:
        assert moves == 0 and r.scalars["steps"] == 1  # eps_A covers the whole range: consensus at once


@pytest.mark.parametrize("mu_a", [0.1, 0.2, 0.45, 0.7, 0.9])
def test_oscillation_limit_of_the_source(mu_a: float) -> None:
    """'For a given mu_A the limit of oscillatory behavior is eps_A* = 1/(2 - mu_A)'.

    Agents at 0 and 1; the medium just above eps_A does not tolerate the
    agent at 0 and is moved by it.  At or above the limit it lands where it
    tolerates both agents (they then only move towards it).  Below the limit
    it lands beyond that interval, and the agent at 1 moves it back up: the
    medium is thrown back and forth.
    """
    limit = analytic.medium_oscillation_limit(mu_a)
    assert limit == pytest.approx(1 / (2 - mu_a))
    for eps_a, oscillates in ((limit + 0.01, False), (limit - 0.01, True)):
        x, c = np.array([0.0, 1.0]), np.array([eps_a + 1e-9, 0.0, 0.0])
        assert medium_meeting(x, c, 0, eps_a, mu_a) > 0
        assert (outside_tolerance(x, float(c[0]), eps_a) > 0) == oscillates
        before = float(c[0])
        moved = medium_meeting(x, c, 1, eps_a, mu_a)
        assert (moved > 0 and c[0] > before) == oscillates


@pytest.mark.parametrize(("mu_a", "seed"), [(0.2, 0), (0.2, 1), (0.5, 2), (0.5, 3), (0.8, 4), (0.8, 5), (0.35, 6)])
def test_medium_moves_one_way_above_the_oscillation_limit(mu_a: float, seed: int) -> None:
    """With eps_A above 1/(2 - mu_A) 'consensus may be quickly reached in a
    finite number of unidirectional steps'.

    Ten agents at 0 and ten at 1.  If the medium starts above eps_A, only the
    agents at 0 are dissatisfied; each of their meetings multiplies A by
    1 - mu_A, and (by the limit) A cannot jump below 1 - eps_A, so it stops at
    the first value at or below eps_A, where it tolerates everyone.  The
    agents at 1 only moved towards a medium that tolerated them.  The same
    holds mirrored for a start below 1 - eps_A, and a start in between is
    consensus at once.  So S equals |A_end - A_0| and both are known exactly.
    """
    eps_a = analytic.medium_oscillation_limit(mu_a) + 0.02
    r = simulate("PM-315", eps_A=eps_a, mu_A=mu_a, initial=_values([0.0] * 10 + [1.0] * 10), seed=seed,
                 max_steps=200)
    a0, a1 = r.scalars["initial_medium"], r.scalars["medium"]
    distance = a0 if a0 > eps_a else 1 - a0 if a0 < 1 - eps_a else 0.0
    _, conflict = analytic.medium_moves_to_tolerance(distance, eps_a, mu_a)
    assert r.stop_reason == "absorbed"
    assert r.scalars["cumulative_conflict"] == pytest.approx(abs(a1 - a0), abs=1e-12)
    assert r.scalars["cumulative_conflict"] == pytest.approx(conflict, abs=1e-12)


def test_medium_reverses_below_the_oscillation_limit() -> None:
    """The contrast to the test above: well below the limit the medium is
    moved in both directions, so S exceeds the net distance it travelled."""
    extra = []
    for seed in range(8):
        r = simulate("PM-315", eps_A=0.3, mu_A=0.5, initial=_values([0.0] * 10 + [1.0] * 10), seed=seed,
                     max_steps=300)
        extra.append(r.scalars["cumulative_conflict"] - abs(r.scalars["medium"] - r.scalars["initial_medium"]))
    assert min(extra) > 0.1


def test_regime_three_boundary_of_the_source() -> None:
    """'The boundary mu_A = 1 - eps_A/(1/2 - eps_A) ... separating regime III from the rest'.

    The mainstream is at 1/2 and an extremist at 1; the medium stands at the
    edge of the mainstream's tolerance, 1/2 + eps_A.  The extremist moves it
    by mu_A (1/2 - eps_A).  At or above the boundary the medium then tolerates
    the extremist, whose next meeting moves the extremist inwards; below it
    the next meeting moves the medium again and the extremist stays at 1.
    The three example points of Fig. 2 lie on the sides of this line that
    Fig. 3(b) shows: I and II below it, III above.
    """
    for eps_a in (0.05, 0.075, 0.15, 0.2):
        edge = analytic.medium_regime3_boundary(eps_a)
        assert edge == pytest.approx(1 - eps_a / (0.5 - eps_a))
        for mu_a, inwards in ((edge + 0.01, True), (edge - 0.01, False)):
            x, c = np.array([0.5, 1.0]), np.array([0.5 + eps_a, 0.0, 0.0])
            assert medium_meeting(x, c, 1, eps_a, mu_a) == pytest.approx(mu_a * (0.5 - eps_a))
            moved = medium_meeting(x, c, 1, eps_a, mu_a)
            assert (moved == 0.0 and x[1] < 1.0) == inwards
            assert (moved > 0.0 and x[1] == 1.0) == (not inwards)
    assert 0.2 < analytic.medium_regime3_boundary(0.075) and 0.45 < analytic.medium_regime3_boundary(0.075)
    assert 0.7 > analytic.medium_regime3_boundary(0.15)
    assert analytic.medium_regime3_boundary(0.25) == 0.0


def test_without_the_medium_it_is_bounded_confidence() -> None:
    """Two limits in which the agents feel only each other, so that the sum
    of their opinions is kept (Eq. 1 moves two agents by opposite amounts):

    * mu_A = 0: no meeting with the medium moves anything; the medium keeps
      its start and S stays 0.
    * eps_A = 0: no agent tolerates the medium (none sits exactly on it), so
      agents never move towards it; the medium is moved at every meeting.

    In both the opinions stay within their starting range, and with
    eps_T = 0.5 from 200 uniformly random opinions they gather in one group,
    as bounded confidence alone does for that tolerance.
    """
    x0 = np.random.default_rng(5).random(200)
    for params in ({"eps_A": 0.01, "mu_A": 0.0}, {"eps_A": 0.0, "mu_A": 0.3}):
        r = simulate("PM-315", params={"eps_T": 0.5, **params}, initial=_values(x0), seed=1, max_steps=60)
        final = r.node["final_opinion"]
        assert final.sum() == pytest.approx(x0.sum(), abs=1e-9)
        assert final.min() >= x0.min() and final.max() <= x0.max()
        assert final.max() - final.min() < 1e-3  # one group
        medium = r.series["opinion of the medium"]
        if params["mu_A"] == 0.0:
            assert np.all(medium == medium[0]) and r.scalars["cumulative_conflict"] == 0.0
        else:
            assert np.all(np.diff(r.series["cumulative conflict S"]) > 0)
            assert np.all((medium >= 0) & (medium <= 1))


def test_consensus_is_an_end_state() -> None:
    """'If all agents fall within the tolerance level of the medium the
    dynamics is frozen': after consensus the medium never moves again and no
    agent leaves its tolerance, however long the meetings go on."""
    state = _start({"eps_A": 0.15, "mu_A": 0.7}, InitSpec(mode="random", count=100), seed=4)
    assert _advance(state, 5000) == "absorbed"
    d = state.data
    assert E12.scalars(state)["relaxation_time"] == state.step
    medium, conflict = float(d["c"][0]), float(d["c"][1])
    spread = float(np.ptp(d["x"]))
    for _ in range(300):
        assert time_step(d["x"], d["c"], d["rng"], 0.2, 0.5, 0.15, 0.7, 0.0) == 0.0
        assert outside_tolerance(d["x"], medium, 0.15) == 0
    assert d["c"][0] == medium and d["c"][1] == conflict
    assert float(np.ptp(d["x"])) < spread  # the agents keep closing in on the medium


def test_replacement_rate_and_conflict_measure() -> None:
    """Agent replacement and the bookkeeping of conflict.

    Each of N = 500 agents is replaced with probability p_new = 0.02 in each
    of 400 time steps: the number replaced is binomial with mean 4000 and
    standard deviation sqrt(200000 * 0.02 * 0.98) = 62.6; the test allows
    four standard deviations.  S (Eq. 2) sums the absolute changes of the
    medium over single meetings, so it never falls and its rise over a time
    step is at least the net change of the medium over that step.  The counts
    of conflict steps and conflict periods are recomputed from the series.
    With replacement the run has no end state.
    """
    r = simulate("PM-315", eps_A=0.45, mu_A=0.1, p_new=0.02, initial=500, seed=8, max_steps=400)
    assert r.stop_reason == "step-limit" and r.scalars["steps"] == 400
    assert abs(r.scalars["agents_replaced"] - 4000) < 4 * 62.6
    rise = np.diff(r.series["cumulative conflict S"])
    net = np.abs(np.diff(r.series["opinion of the medium"]))
    assert np.all(rise >= 0) and np.all(rise >= net - 1e-12)
    on = rise > 0
    assert r.scalars["conflict_steps"] == int(on.sum()) and 0 < on.sum() < 400
    assert r.scalars["conflict_periods"] == int(on[0]) + int(np.count_nonzero(on[1:] & ~on[:-1]))
    assert r.scalars["cumulative_conflict"] == r.series["cumulative conflict S"][-1]
    # new opinions are uniform on [0, 1]: with everyone replaced every step the mean is 1/2
    fresh = simulate("PM-315", p_new=1.0, mu_A=0.0, eps_T=1e-9, initial=4000, seed=2, max_steps=1)
    final = fresh.node["final_opinion"]
    assert fresh.scalars["agents_replaced"] == 4000 and final.min() >= 0 and final.max() < 1
    assert abs(final.mean() - 0.5) < 4 * np.sqrt(1 / 12 / 4000)


# ----------------------------------------------- the source's figures
def test_three_regimes_of_fig_2_with_the_chosen_start() -> None:
    """Fig. 2 and the text on regimes I to III, with 300 agents from the
    chosen start (15% at 0, 15% at 1, the rest at 1/2), five runs each.

    * I, (eps_A, mu_A) = (0.075, 0.2): 'the opinion of the mainstream group
      fluctuates for a long time around a stable value ... astronomical
      relaxation time'.  No run reaches consensus in 3000 time steps and the
      median opinion stays within 0.1 of 1/2 throughout.
    * II, (0.075, 0.45): the mainstream 'oscillates between the vicinities of
      the extremists', and after consensus medium and mainstream 'remain in
      the vicinity of one of the extremes' (Fig. 2: near 0.8).  Every run
      reaches consensus and ends with the medium more than 0.2 from 1/2.
    * III, (0.15, 0.7): 'the extremists converge as groups towards the
      mainstream opinion'.  Every run reaches consensus, sooner than in II,
      with the medium between the extremes (within 0.3 of 1/2; Fig. 2: 0.3).

    The start is ours, not the source's (see the module docstring).
    """
    seeds = range(5)
    for seed in seeds:
        one = simulate("PM-315", eps_A=0.075, mu_A=0.2, initial=300, seed=seed, max_steps=3000)
        assert one.stop_reason == "step-limit" and one.scalars["consensus_reached"] == 0
        assert np.all(np.abs(one.series["median opinion of the agents"] - 0.5) < 0.1)
        assert one.scalars["agents_outside_tolerance"] >= 80  # the 90 extremists, nearly all
    two = [simulate("PM-315", eps_A=0.075, mu_A=0.45, initial=300, seed=s, max_steps=3000) for s in seeds]
    three = [simulate("PM-315", eps_A=0.15, mu_A=0.7, initial=300, seed=s, max_steps=3000) for s in seeds]
    assert all(r.stop_reason == "absorbed" for r in two + three)
    assert all(abs(r.scalars["medium"] - 0.5) > 0.2 for r in two)
    assert all(np.ptp(r.series["median opinion of the agents"]) > 0.25 for r in two)
    assert all(abs(r.scalars["medium"] - 0.5) < 0.3 for r in three)
    t2 = np.median([r.scalars["relaxation_time"] for r in two])
    t3 = np.median([r.scalars["relaxation_time"] for r in three])
    assert t3 < t2


def test_conflict_rate_peaks_at_the_tolerance_of_fig_4() -> None:
    """Fig. 4, inset: with replacement (p_new = 0.01, mu_A = 0.1) the rate of
    conflicts r, as a function of eps_A, has a maximum between a regime of
    permanent conflict and one of peace; for N = 360 the maximum is drawn at
    eps_A of about 0.45, with r near 0 at 0.38 and falling to 0 above 0.52
    (read from the figure).  Here r is the number of conflict periods (runs of
    time steps in which the medium moved) per time step, over time steps 500
    to 3000 so that the start does not count, two runs for each tolerance.
    Only the place of the maximum is tested; its height depends on how a
    plateau of S is defined, which the source does not say.
    """
    def rate(eps_a: float) -> float:
        out = []
        for seed in (1, 2):
            r = simulate("PM-315", eps_A=eps_a, mu_A=0.1, p_new=0.01, initial=360, seed=seed, max_steps=3000)
            on = np.diff(r.series["cumulative conflict S"])[500:] > 0
            out.append((int(on[0]) + np.count_nonzero(on[1:] & ~on[:-1])) / on.size)
        return float(np.mean(out))

    low, peak, high, none = rate(0.38), rate(0.45), rate(0.51), rate(0.53)
    assert peak > 4 * low and peak > 4 * high
    assert none == pytest.approx(0.0, abs=2e-3)  # above 1/(2 - mu_A) = 0.526 no agent can be dissatisfied for long
    assert rate(0.42) < peak and rate(0.48) < peak


def test_three_groups_start() -> None:
    """The chosen start: round(share * N) agents at each end, the rest in the middle."""
    x = three_groups(20, 0.15, 0.25, 0.1, 0.5, 0.9)
    assert np.count_nonzero(x == 0.1) == 3 and np.count_nonzero(x == 0.9) == 5
    assert np.count_nonzero(x == 0.5) == 12
    r = simulate("PM-315", initial=300, seed=0, max_steps=1)
    x0 = r.node["initial_opinion"]
    assert [int(np.count_nonzero(x0 == v)) for v in (0.0, 0.5, 1.0)] == [45, 210, 45]
    assert 0.0 <= r.scalars["initial_medium"] < 1.0
