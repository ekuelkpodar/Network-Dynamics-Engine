"""Knowledge barter diffusion (PM-262) against the source's worked example,
exact consequences of its rule, and the shape of its Figs. 3 and 4.

Source: Cowan and Jonard, 'Network Structure and the Diffusion of Knowledge',
MERIT research memorandum of 29 July 1999 (the working-paper version of
J. Econ. Dyn. Control 28, 1557 (2004)).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import unde.analytic as an
from unde import simulate
from unde.engines import e12_barter as eb
from unde.engines.rng import seed_state
from unde.substrates import generators
from unde.substrates.static import StaticGraph


def _meet(v: np.ndarray, seed: int, alpha: float) -> int:
    work = np.empty(v.shape[1], np.int64)
    return int(eb.barter(v, 0, 1, alpha, seed_state(np.uint64(seed)), work, work.copy()))


def test_trade_of_footnote_10() -> None:
    """Footnote 10: V_i = (5, 6, 3, 5, 2) and V_j = (8, 2, 2, 9, 2) with alpha = 0.5
    become (6.5, 6, 3, 7, 2) and (8, 4, 2.5, 9, 2); four types of knowledge are
    exchanged, n(i, j) = n(j, i) = 2."""
    v = np.array([[5.0, 6.0, 3.0, 5.0, 2.0], [8.0, 2.0, 2.0, 9.0, 2.0]])
    assert an.barter_dominance_counts(v[0], v[1]) == (2, 2)
    after_i, after_j = an.barter_equal_trade(v[0], v[1], 0.5)
    assert _meet(v, 3, 0.5) == 2
    assert v.tolist() == [[6.5, 6.0, 3.0, 7.0, 2.0], [8.0, 4.0, 2.5, 9.0, 2.0]]
    assert after_i.tolist() == v[0].tolist() and after_j.tolist() == v[1].tolist()


def test_no_trade_without_a_double_coincidence_and_random_choice_of_categories() -> None:
    """Eq. 3: no trade unless each agent is ahead somewhere.  When the counts
    differ, min{n(i, j), n(j, i)} categories go each way and those of the larger
    side are drawn uniformly (Sec. 3.2)."""
    for pair in ([[5.0, 6.0, 3.0], [4.0, 6.0, 1.0]], [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
                 [[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]]):
        v = np.array(pair)
        assert _meet(v, 1, 0.5) == 0 and v.tolist() == pair
        assert an.barter_equal_trade(pair[0], pair[1], 0.5)[0].tolist() == pair[0]
    # i is ahead in three categories, j in one: one category each way
    start = np.array([[3.0, 3.0, 3.0, 0.0], [1.0, 1.0, 1.0, 5.0]])
    assert an.barter_dominance_counts(start[0], start[1]) == (3, 1)
    with pytest.raises(ValueError, match="random"):
        an.barter_equal_trade(start[0], start[1], 0.5)
    taught = np.zeros(3, np.int64)
    runs = 6000
    for seed in range(runs):
        v = start.copy()
        assert _meet(v, seed, 0.5) == 1
        assert v[0].tolist() == [3.0, 3.0, 3.0, 2.5]  # i learns in the one category j is ahead in
        gained = np.flatnonzero(v[1] != start[1])
        assert gained.size == 1 and gained[0] < 3 and v[1, gained[0]] == 2.0
        taught[gained[0]] += 1
    assert stats.chisquare(taught).pvalue > 1e-3, taught


def test_each_link_is_activated_as_often_as_derived() -> None:
    """A meeting is a random agent and a random one of its links (Sec. 4), so a
    link between agents of degrees k_i and k_j is activated with probability
    (1/N)(1/k_i + 1/k_j).  On the path 0-1-2-3: 3/8, 1/4, 3/8."""
    graph = generators.path(4)
    indptr, indices = graph.indptr.astype(np.int64), graph.indices.astype(np.int64)
    expected = np.array([an.barter_activation_probability(1, 2, 4), an.barter_activation_probability(2, 2, 4),
                         an.barter_activation_probability(2, 1, 4)])
    assert expected.tolist() == [0.375, 0.25, 0.375]
    # every link can trade, and with alpha = 1 a trade makes its two agents equal
    start = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    counts = np.zeros(3, np.int64)
    runs = 20000
    for seed in range(runs):
        v = start.copy()
        assert eb.meetings(v, indptr, indices, 1.0, seed_state(np.uint64(seed)), 1) == 1
        changed = np.flatnonzero(np.any(v != start, axis=1))
        assert changed.size == 2 and changed[1] == changed[0] + 1
        counts[changed[0]] += 1
    assert stats.chisquare(counts, expected * runs).pvalue > 1e-3, counts
    # all links together: the mean number of activations per link is meetings / links
    assert an.barter_activations_per_link(50000, 2500) == 20.0  # the source's '20 activations per link'
    assert expected.sum() == pytest.approx(1.0)


def test_knowledge_only_rises_and_stays_below_the_ceiling() -> None:
    """No level falls and none passes the highest starting level of its category
    (a consequence of V + alpha (V' - V) with V' > V)."""
    graph = generators.watts_strogatz(60, 4, 0.1, seed=2)
    indptr, indices = graph.indptr.astype(np.int64), graph.indices.astype(np.int64)
    rng = np.random.default_rng(5)
    start = rng.random((60, 4)) * 10.0
    start[[3, 17, 40], [0, 1, 2]] = 30.0
    v, state = start.copy(), seed_state(np.uint64(9))
    before = v.copy()
    for _ in range(40):
        eb.meetings(v, indptr, indices, 0.5, state, 60)
        assert np.all(v >= before) and np.array_equal(v.max(axis=0), start.max(axis=0))
        before = v.copy()
    assert v.mean() > start.mean() + 1.0
    assert v.mean() <= an.barter_knowledge_ceiling(start) == pytest.approx((30.0 * 3 + start[:, 3].max()) / 4)
    # the same through a whole run: the mean never falls, and stays below the experts' level
    r = simulate("PM-262", generators.watts_strogatz(100, 6, 0.1, seed=4), seed=4)
    mean = r.series["mean knowledge"]
    assert np.all(np.diff(mean) >= 0.0) and mean[-1] <= 30.0 and r.scalars["experts"] == 5
    assert np.all(r.node["mean_knowledge"] >= r.node["initial_mean_knowledge"])
    assert r.node["best_category_level"].max() == 30.0
    assert r.scalars["mean_knowledge"] == pytest.approx(r.node["mean_knowledge"].mean())
    assert r.scalars["meetings"] == 50000 and r.t[-1] == 50000.0 and r.stop_reason == "absorbed"


def test_run_ends_when_no_linked_pair_can_trade() -> None:
    """With alpha = 1 a trade copies levels exactly, so trading stops for good
    after finitely many meetings; the run then ends before its last meeting."""
    r = simulate("PM-262", generators.complete(5), seed=3, alpha=1.0, expert_share=0.0, meetings=200000)
    assert r.stop_reason == "absorbed" and r.scalars["exhausted"] == 1
    assert r.scalars["links_that_can_trade"] == 0 and r.scalars["meetings"] < 200000
    assert 0 < r.scalars["trades"] < r.scalars["meetings"]
    # the kernel agrees: no pair is left with a double coincidence of wants
    v = np.array([[3.0, 1.0], [3.0, 2.0], [0.0, 0.0]])
    graph = generators.complete(3)
    assert eb.tradable_links(v, graph.indptr.astype(np.int64), graph.indices.astype(np.int64)) == 0
    v[2] = [4.0, 0.0]
    assert eb.tradable_links(v, graph.indptr.astype(np.int64), graph.indices.astype(np.int64)) == 2


def _levels(p: float, runs: int) -> tuple[np.ndarray, np.ndarray]:
    out = [simulate("PM-262", generators.watts_strogatz(500, 10, p, seed=1000 + s), seed=s).scalars
           for s in range(runs)]
    return (np.array([s["mean_knowledge"] for s in out]), np.array([s["knowledge_variance"] for s in out]))


def _z(a: np.ndarray, b: np.ndarray) -> float:
    return float((a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))


def test_small_world_has_the_highest_mean_knowledge_and_variance() -> None:
    """Figs. 3 and 4 (N = 500, n = 10, 50,000 meetings): the mean knowledge and
    the variance of knowledge among agents are both largest at an intermediate
    rewiring probability, inside the small-world region, and lower for the
    nearly regular ring (p = 0.001) and for the random network (p = 1).

    Only the shape is asserted.  The published levels (mean about 19.6, 22.0
    and 20.0 at p = 0.001, 0.06 and 1; variance about 65, 72 and 63.5) are not
    reproduced: this implementation gives about 17.4, 21.6 and 20.5, and 55,
    77 (at p = 0.04) and 72.5.  See REGISTRY_ISSUES 16.B.1.
    """
    runs = 30
    ring_mean, ring_var = _levels(0.001, runs)
    small_mean, _ = _levels(0.07, runs)
    _, small_var = _levels(0.04, runs)
    random_mean, random_var = _levels(1.0, runs)
    assert _z(small_mean, ring_mean) > 4.0 and _z(small_mean, random_mean) > 4.0
    assert _z(small_var, ring_var) > 4.0 and _z(small_var, random_var) > 3.0
    # the differences are of the size the source shows (2 to 2.4 against the ring, 2 against random)
    assert 1.0 < small_mean.mean() - random_mean.mean() < 3.0
    assert small_mean.mean() - ring_mean.mean() > 2.0


def test_engine_refuses_what_the_model_does_not_allow() -> None:
    graph = generators.ring(10)
    for bad in ({"alpha": 0.0}, {"categories": 1}, {"categories": 2.5}, {"meetings": 0.5}, {"initial_max": 0.0}):
        with pytest.raises(ValueError):
            simulate("PM-262", graph, seed=1, **bad)
    empty = StaticGraph.from_edges(3, np.empty(0, np.int64), np.empty(0, np.int64))
    with pytest.raises(ValueError, match="no links"):
        simulate("PM-262", empty, seed=1)
