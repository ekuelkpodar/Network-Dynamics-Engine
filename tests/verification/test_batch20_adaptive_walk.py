"""Verification of adaptive walks on an uncorrelated fitness landscape (PM-207).

Source: Kauffman, Levin, 'Towards a general theory of adaptive walks on
rugged landscapes', J. theor. Biol. 128, 11-45 (1987), section 'Adaptation
on an uncorrelated landscape' (pp. 19 to 23).

Three kinds of check:

* Exact results of the source, statistically: the number of local optima
  (Eqs. 1, 2 and 4) and the chance that the sequence of a given rank is a
  local optimum (Eq. 5b).
* An exact small-case calculation made here: the mean length of a walk on
  the cube of 8 sequences and on the 9 sequences of 2 positions with 3
  letters, by going through every one of the 8! and 9! orderings of the
  fitness values; and, for greedy walks on a cube, the exact chance of
  ending after the first step.
* The walk itself, step by step, and the source's statements about lengths.

Tolerances of statistical comparisons are five standard errors (binomial, or
taken from the spread over independent runs).

Measured, from the least fit sequence (1500 to 4000 runs each; standard
error 0.02 to 0.04):

    N, B     D    mean length    log2(D - 1)    greedy mean    greedy, 1 step
    3, 2     3       2.09           1.00
    4, 2     4       2.44           1.58
    8, 2     8       3.16           2.81
    12, 2   12       3.53           3.46           1.67            0.52
    16, 2   16       3.83           3.91
    6, 4    18       3.95           4.09           1.63            0.53
    4, 8    28       4.39           4.75           1.59            0.58

The source calls log2(D - 1) an upper bound on the average length.  The
measured means are above it for D up to 12 and below it from D = 16 on; they
grow by about 0.7 of a step for every doubling of D, where log2 gives 1.  For
D from 12 to 28 the two differ by less than 0.4 of a step, and for these the
test asserts one step; for D = 3 and 4 they differ by 1.1 and 0.9.  That
walks are short and lengthen only with the logarithm of D reproduces; the
value log2(D - 1) is the source's approximation (it ignores the spread of
the walk's position, and says so) and is not asserted beyond that band.

The source's estimate that a greedy walk ends after its first step with
probability about 1/e (0.38) does not reproduce: the estimate puts the
fittest neighbour at its average rank, and the exact chance on a cube is
D / (2 D - 1), about 1/2, which the runs match (with more than two letters
some of the neighbours of the fittest neighbour are neighbours of the start
as well and already known to be less fit, which raises the chance further).
The 0.38 is not asserted.  The source's statement that greedy walks average
less than 2 steps does reproduce and is asserted.
"""

from __future__ import annotations

import functools
import itertools
import math

import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines import engine_for
from unde.engines.e12_landscape import count_local_optima, neighbours_of
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph

MODEL = "PM-207"

#: (N, B): two letters, four letters, eight letters
SPACES = [(10, 2), (6, 4), (4, 8)]


def _mean_and_error(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


def _neighbour_table(sites: int, letters: int) -> np.ndarray:
    """Neighbours of every sequence, built from the letters themselves (not with the engine's arithmetic)."""
    words = list(itertools.product(range(letters), repeat=sites))
    index = {w: i for i, w in enumerate(words)}
    table = []
    for w in words:
        row = []
        for site in range(sites):
            for letter in range(letters):
                if letter != w[site]:
                    row.append(index[(*w[:site], letter, *w[site + 1:])])
        table.append(row)
    return np.array(table)


@pytest.mark.parametrize(("sites", "letters"), SPACES)
def test_number_of_local_optima_matches_equations_2_and_4(sites: int, letters: int) -> None:
    total, d = letters ** sites, (letters - 1) * sites
    assert an.uncorrelated_local_optima(sites, letters) == pytest.approx(total / (d + 1), rel=1e-14)
    assert an.uncorrelated_optimum_probability(d) == 1 / (d + 1)
    runs = unde.ensemble(MODEL, n=400, seed=1, params={"N": sites, "B": letters, "start": "random"})
    assert np.all(runs.scalars["sequences"] == total) and np.all(runs.scalars["neighbours"] == d)
    measured, error = _mean_and_error(runs.scalars["local_optima"])
    assert measured == pytest.approx(total / (d + 1), abs=5 * error)
    assert error < 0.01 * total / (d + 1)
    # Eq. 1 for the start of the walk: a sequence picked at random is a local optimum (a walk of
    # length 0) with probability 1 / (D + 1)
    share = float(np.mean(runs.scalars["walk_length"] == 0))
    p = 1 / (d + 1)
    assert share == pytest.approx(p, abs=5 * math.sqrt(p * (1 - p) / 400))


def test_counting_and_neighbours_against_plain_enumeration() -> None:
    rng = np.random.default_rng(0)
    for sites, letters in ((4, 2), (3, 3), (2, 5), (1, 4)):
        table = _neighbour_table(sites, letters)
        fitness = rng.random(letters ** sites)
        plain = sum(bool(np.all(fitness[row] < fitness[i])) for i, row in enumerate(table))
        assert count_local_optima(fitness, sites, letters) == plain
        # changing one letter of a sequence changes one digit of its number in base B, whichever
        # end the digits are counted from: the table and the engine's arithmetic give the same sets
        weights = letters ** np.arange(sites, dtype=np.int64)
        for i, row in enumerate(table):
            assert sorted(neighbours_of(i, weights, letters).tolist()) == sorted(row.tolist())
            assert len(set(row.tolist())) == (letters - 1) * sites and i not in row
    # Eq. 3 and the sum below it (two letters): N = 4, sequences within 2 changes: 1 + 4 + 6
    assert an.uncorrelated_local_optima(4, 2, mutations=2) == pytest.approx(2 ** 5 / (2 + 4 * 5), rel=1e-14)
    assert an.uncorrelated_local_optima(4, 2, mutations=2) == pytest.approx(16 / 11, rel=1e-14)
    assert an.uncorrelated_local_optima(5, 2, mutations=5) == 1.0  # only the fittest of all
    # Eq. 4 with the source's numbers: 20 letters, D = 19 N
    assert an.uncorrelated_local_optima(3, 20) == pytest.approx(8000 / 58, rel=1e-14)


def test_local_optimum_probability_by_rank_matches_equation_5b() -> None:
    sites, total, d = 6, 64, 6
    runs = unde.ensemble(MODEL, n=6000, seed=2, params={"N": sites, "start": "random"})
    rank = runs.scalars["start_rank"].astype(int)
    optimum = runs.scalars["walk_length"] == 0
    chance = np.array([an.uncorrelated_optimum_probability_at_rank(int(x), total, d) for x in rank])
    # Eq. 5b written out: (X - 1)! (T - D - 1)! / ((T - 1)! (X - D - 1)!)
    f = math.factorial
    for x in (7, 20, 50, 64):
        assert an.uncorrelated_optimum_probability_at_rank(x, total, d) == pytest.approx(
            f(x - 1) * f(total - d - 1) / (f(total - 1) * f(x - d - 1)), rel=1e-12)
    assert an.uncorrelated_optimum_probability_at_rank(6, total, d) == 0.0
    assert an.uncorrelated_optimum_probability_at_rank(total, total, d) == 1.0
    # no sequence of rank D or below is a local optimum; the fittest always is
    assert not optimum[rank <= d].any() and optimum[rank == total].all()
    # in four bands of rank the number of optima found is the sum of the chances
    for low, high in ((1, 40), (41, 52), (53, 59), (60, 64)):
        band = (rank >= low) & (rank <= high)
        expected = chance[band].sum()
        spread = math.sqrt(float(np.sum(chance[band] * (1 - chance[band]))))
        assert band.sum() > 300 and abs(optimum[band].sum() - expected) < 5 * spread + 1e-9
    # averaged over all ranks Eq. 5b gives Eq. 1
    every = [an.uncorrelated_optimum_probability_at_rank(x, total, d) for x in range(1, total + 1)]
    assert sum(every) / total == pytest.approx(1 / (d + 1), rel=1e-12)


@functools.cache
def _exact_mean_lengths(sites: int, letters: int, greedy: bool) -> tuple[float, float]:
    """Mean walk length from the least fit sequence and from a random one, over every ordering
    of the fitness values of a small space (exact)."""
    table = _neighbour_table(sites, letters)
    total = table.shape[0]
    ranks = np.array(list(itertools.permutations(range(total))))  # ranks[p, v]: rank of sequence v
    rows = np.arange(ranks.shape[0])
    length = np.zeros(ranks.shape)
    for r in range(total - 1, -1, -1):  # fittest first: the lengths from fitter sequences are known
        v = np.argmax(ranks == r, axis=1)
        around = table[v]
        fitter = ranks[rows[:, None], around] > r
        onward = length[rows[:, None], around]
        if greedy:
            best = np.argmax(np.where(fitter, ranks[rows[:, None], around], -1), axis=1)
            step = 1.0 + onward[rows, best]
        else:
            step = 1.0 + (onward * fitter).sum(axis=1) / np.maximum(fitter.sum(axis=1), 1)
        length[rows, v] = np.where(fitter.any(axis=1), step, 0.0)
    lowest = length[rows, np.argmax(ranks == 0, axis=1)]
    return float(lowest.mean()), float(length.mean())


@pytest.mark.parametrize(("sites", "letters"), [(2, 2), (3, 2), (2, 3)])
@pytest.mark.parametrize("move", ["random", "fittest"])
def test_walk_length_matches_exact_enumeration(sites: int, letters: int, move: str) -> None:
    from_lowest, from_random = _exact_mean_lengths(sites, letters, move == "fittest")
    for start, exact in (("lowest", from_lowest), ("random", from_random)):
        runs = unde.ensemble(MODEL, n=6000, seed=7, params={"N": sites, "B": letters, "move": move,
                                                           "start": start})
        measured, error = _mean_and_error(runs.scalars["walk_length"])
        assert measured == pytest.approx(exact, abs=5 * error), (start, exact, measured, error)
        assert error < 0.02
    if (sites, letters) == (2, 2):
        # by hand, the square: the least fit corner v has the neighbours a and b, both fitter, and
        # the opposite corner c.  Over the six orderings of (a, b, c) a walk through a random fitter
        # neighbour has the mean lengths 2, 2, 2, 1, 2, 1 (for instance a < c < b: via a, c, b in 3
        # steps or straight to b in 1), a greedy walk 2, 1, 2, 1, 1, 1
        assert from_lowest == pytest.approx(4 / 3 if move == "fittest" else 5 / 3, rel=1e-12)


def test_walk_is_a_path_through_fitter_neighbours() -> None:
    spec = unde.models.get(MODEL)
    engine = engine_for("E12", spec.rule)
    for letters, sites, move, seed in ((2, 10, "random", 1), (3, 6, "random", 2), (2, 10, "fittest", 3),
                                       (5, 4, "fittest", 4)):
        params = spec.resolve_params({"N": sites, "B": letters, "move": move, "start": "lowest"})
        compiled = engine.compile(spec, NoGraph(), params)
        state = engine.initialise(compiled, InitSpec(), seed)
        fitness = state.data["fitness"].copy()

        def as_word(number: int, letters: int = letters, sites: int = sites) -> list[int]:
            return [(number // letters ** k) % letters for k in range(sites)]

        def one_change(a: int, b: int) -> bool:
            return sum(x != y for x, y in zip(as_word(a), as_word(b), strict=True)) == 1

        everything = range(letters ** sites)
        path = [int(state.data["at"])]
        assert fitness[path[0]] == fitness.min()
        while not engine.finished(state):
            engine.advance(state, StopSpec(max_steps=state.step + 1))
            path.append(int(state.data["at"]))
            assert np.array_equal(state.data["fitness"], fitness)  # the landscape does not change
        assert state.stop_reason == "absorbed" and len(path) == state.step + 1
        for a, b in itertools.pairwise(path):
            around = [i for i in everything if one_change(a, i)]
            assert b in around and fitness[b] > fitness[a]
            if move == "fittest":
                assert fitness[b] == max(fitness[i] for i in around)
        assert all(fitness[i] < fitness[path[-1]] for i in everything if one_change(path[-1], i))
        scalars = engine.observe(state)["scalars"]
        assert scalars["walk_length"] == len(path) - 1 and scalars["fitter_neighbours"] == 0
        assert scalars["start_rank"] == 1
        assert scalars["rank"] == 1 + int(np.sum(fitness < fitness[path[-1]]))
        assert engine.observe(state)["node"]["letter"].tolist() == as_word(path[-1])
    # the same seed gives the same landscape and walk; the series of a run rise step by step
    a = unde.simulate(MODEL, seed=5)
    b = unde.simulate(MODEL, seed=5)
    assert np.array_equal(a.series["fitness"], b.series["fitness"]) and a.scalars == b.scalars
    assert np.all(np.diff(a.series["fitness"]) > 0) and np.all(np.diff(a.series["relative rank"]) > 0)
    assert a.series["fitter neighbours"][0] == 10 and a.series["fitter neighbours"][-1] == 0
    assert a.series["relative rank"][0] == 1 / 1024
    # among random movers, each fitter neighbour of the start is taken equally often
    spec_params = spec.resolve_params({"N": 3})
    compiled = engine.compile(spec, NoGraph(), spec_params)
    first = []
    for seed in range(3000):
        state = engine.initialise(compiled, InitSpec(), seed)
        fitter = np.sort(state.data["fitter"])
        engine.advance(state, StopSpec(max_steps=1))
        first.append(int(np.searchsorted(fitter, state.data["at"])))
    counts = np.bincount(first, minlength=3)
    assert counts.sum() == 3000 and np.all(np.abs(counts - 1000) < 5 * math.sqrt(3000 * (1 / 3) * (2 / 3)))


@pytest.mark.parametrize(("sites", "letters"), [(12, 2), (6, 4), (4, 8)])
def test_walks_from_the_least_fit_sequence_are_short(sites: int, letters: int) -> None:
    d = (letters - 1) * sites
    runs = unde.ensemble(MODEL, n=1500, seed=3, params={"N": sites, "B": letters})
    length = runs.scalars["walk_length"]
    mean, error = _mean_and_error(length)
    bound = an.adaptive_walk_length_bound(d)
    assert bound == pytest.approx(math.log2(d - 1), rel=1e-14)
    # the source: walks from the least fit sequence end 'within one or two steps' of log2(D - 1)
    # steps; for these D the mean is within one step of it (measured: within 0.4, see the module text)
    assert abs(mean - bound) + 5 * error < 1.0
    # far shorter than the D ways upward at the start, and hardly ever at the fittest sequence
    assert length.max() < d
    assert np.all(runs.scalars["start_rank"] == 1)
    assert float(np.mean(runs.scalars["at_global_optimum"])) < 0.05
    # walks end high: the mean relative rank of the end is above (D - 2) / (D - 1), the rank
    # at which the source's estimate lets most walks end
    end, error = _mean_and_error(runs.scalars["relative_rank"])
    assert end - 5 * error > (d - 2) / (d - 1)


def test_walk_length_grows_with_the_logarithm_of_the_neighbours() -> None:
    means = []
    for sites, letters in ((4, 2), (8, 2), (8, 3)):  # 4, 8 and 16 neighbours
        runs = unde.ensemble(MODEL, n=4000, seed=6, params={"N": sites, "B": letters})
        means.append(_mean_and_error(runs.scalars["walk_length"]))
    # every doubling of the number of neighbours lengthens the walk, and by less than one step:
    # the growth is logarithmic.  (The source's log2(D - 1) would add 1.2 and 1.1 steps here; the
    # measured gains are about 0.7, see the module text.)
    for (low, e_low), (high, e_high) in itertools.pairwise(means):
        gain, error = high - low, math.hypot(e_low, e_high)
        assert gain - 5 * error > 0.0 and gain + 5 * error < 1.0
    # the source's formula for the walk going on (Eq. 6) at K = 0: every walk takes a first step
    assert an.adaptive_walk_survival_bound(0, 16) == 1.0
    # ... and its factor at R = log2(D - 1) is 1 - (1 - 1/(D-1))^(D-1), close to 1 - 1/e
    d = 17
    factor = an.adaptive_walk_survival_bound(4, d) / an.adaptive_walk_survival_bound(3, d)
    assert factor == pytest.approx(1 - (1 - 1 / 16) ** 16, rel=1e-12) and abs(factor - (1 - 1 / math.e)) < 0.02
    # Eq. 7 with the source's example (20 letters, 64 positions): 'about 10^15'
    assert 1e14 < an.accessible_optima_bound(19 * 64) < 1e15


def test_greedy_walks_are_shorter() -> None:
    sites, d, total = 12, 12, 4096
    greedy = unde.ensemble(MODEL, n=3000, seed=4, params={"N": sites, "move": "fittest"})
    random = unde.ensemble(MODEL, n=3000, seed=4, params={"N": sites, "move": "random"})
    g_mean, g_error = _mean_and_error(greedy.scalars["walk_length"])
    r_mean, r_error = _mean_and_error(random.scalars["walk_length"])
    # the source: greedy walks are shorter than walks through any fitter neighbour, and their
    # average length is 'less than 2'
    assert r_mean - g_mean > 5 * math.hypot(g_error, r_error)
    assert g_mean + 5 * g_error < 2.0
    # exact chance that a greedy walk from the least fit corner of a cube ends after one step
    # (worked out here): the fittest of the D neighbours has rank m with chance
    # C(m - 2, D - 1) / C(T - 1, D); its D - 1 other neighbours, drawn from the T - D - 1
    # sequences not yet seen, of which m - D - 1 are less fit, must all be less fit
    exact = sum(math.comb(m - 2, d - 1) / math.comb(total - 1, d)
                * math.comb(m - d - 1, d - 1) / math.comb(total - d - 1, d - 1)
                for m in range(d + 1, total + 1))
    assert exact == pytest.approx(an.greedy_walk_first_stop_exact(d), abs=0.002)  # D / (2 D - 1) for large T
    share = float(np.mean(greedy.scalars["walk_length"] == 1))
    assert share == pytest.approx(exact, abs=5 * math.sqrt(exact * (1 - exact) / 3000))
    # the source's own estimate of this chance, ((D - 1) / D)^(D - 1), is evaluated here but not
    # compared with the runs: it does not reproduce (see the module text)
    assert an.greedy_walk_first_stop_probability(d) == pytest.approx((11 / 12) ** 11, rel=1e-14)
