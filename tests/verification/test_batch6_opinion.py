"""Verification of three opinion models that change one random pair at a time.

* PM-048 Deffuant-Weisbuch (engine E12).  Source: Deffuant, Neau, Amblard,
  Weisbuch, "Mixing beliefs among interacting agents", Adv. Complex Syst. 3,
  87 (2000), read as the authors' manuscript at HAL (hal-02580278v1).
* PM-111 Naming game (engine E12).  Source: Baronchelli, Felici, Loreto,
  Caglioti, Steels, "Sharp transition towards shared vocabularies in
  multi-agent systems", J. Stat. Mech. (2006) P06014, read as
  arXiv:physics/0509075v2.
* PM-106 Sznajd (engine E1, pair influence).  Source: Sznajd-Weron, Sznajd,
  "Opinion evolution in closed community", Int. J. Mod. Phys. C 11, 1157
  (2000), read as arXiv:cond-mat/0101130v2.

Each model is checked (a) by hand on a few agents, (b) against a calculation
that does not use the engine (an exact enumeration, a Markov chain, a second
implementation or a derived law), and (c) against numbers printed or drawn in
its source.  Values "read from a figure" were read by eye from the rendered
page; the tolerance stated with each allows for that.
"""

from __future__ import annotations

from fractions import Fraction
from math import sqrt
from typing import Any

import numpy as np
import pytest

from unde import analytic, ensemble, models, simulate
from unde.engines import ENGINES, engine_for
from unde.engines.e1_pair import _pair_updates
from unde.engines.rng import derive_seeds
from unde.engines.stepped import SteppedState, generator
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph, StaticGraph, lattice, path

E12 = ENGINES["E12"]


def _values(x: Any) -> InitSpec:
    return InitSpec(mode="values", values=[float(v) for v in x])


def _start(model: str, params: dict[str, Any], init: InitSpec, graph: Any = None, seed: int = 0) -> SteppedState:
    """A run of engine E12 at its initial condition, to be advanced step by step."""
    spec = models.get(model)
    compiled = E12.compile(spec, NoGraph() if graph is None else graph, spec.resolve_params(params))
    state = E12.initialise(compiled, init, seed)
    assert isinstance(state, SteppedState)
    return state


def _advance(state: SteppedState, steps: int = 1) -> str:
    return str(E12.advance(state, StopSpec(max_steps=state.step + steps)))


def _run_seed(seed: int) -> int:
    """The seed ``simulate(..., seed=seed)`` hands to the engine."""
    return int(derive_seeds(seed, 1)[0])


# ========================================================== Deffuant-Weisbuch
def test_deffuant_two_agents_by_hand() -> None:
    """Sec. 2.1, worked by hand with numbers that are exact in binary.

    Two agents at 0.25 and 0.5, threshold 0.5, mu = 0.25.  They are the only
    pair, so each of the two meetings of one step is theirs: the difference
    0.25 shrinks by the factor 1 - 2 mu = 1/2 per meeting, and the opinions go
    (0.25, 0.5) -> (0.3125, 0.4375) -> (0.34375, 0.40625).  The mean stays 0.375.

    The condition is strict, |x - x'| < d: agents exactly d apart never move
    (the run ends before its first meeting); a slightly larger d lets them.
    With mu = 0.5 both take the midpoint in the first meeting.
    """
    state = _start("PM-048", {"epsilon": 0.5, "mu": 0.25}, _values([0.25, 0.5]))
    _advance(state)
    assert state.data["x"].tolist() == [0.34375, 0.40625] and state.time == 2.0

    r = simulate("PM-048", epsilon=0.5, initial=_values([0.25, 0.75]))
    assert r.stop_reason == "absorbed" and r.scalars["meetings"] == 0
    assert r.node["final_opinion"].tolist() == [0.25, 0.75] and r.scalars["n_groups"] == 2
    r = simulate("PM-048", epsilon=0.5625, initial=_values([0.25, 0.75]))
    assert r.stop_reason == "absorbed" and r.scalars["meetings"] == 2
    assert r.node["final_opinion"].tolist() == [0.5, 0.5] and r.scalars["n_groups"] == 1


def _deffuant_reference(x: list[float], pairs: list[tuple[int, int]], d: float, mu: float) -> list[float]:
    """The two update equations of Sec. 2.1 applied to a list of meetings, in plain Python."""
    x = list(x)
    for i, j in pairs:
        if abs(x[i] - x[j]) < d:
            x[i], x[j] = x[i] + mu * (x[j] - x[i]), x[j] + mu * (x[i] - x[j])
    return x


@pytest.mark.parametrize(("n", "d", "mu", "on_lattice"), [
    (60, 0.2, 0.5, False), (41, 0.35, 0.1, False), (36, 0.3, 0.3, True)])
def test_deffuant_matches_independent_implementation(n: int, d: float, mu: float, on_lattice: bool) -> None:
    """The engine against a second implementation that follows the text of the
    source literally, over 30 steps (30 N meetings).  The second implementation
    draws the same meetings from the run's random stream: without a network any
    two different agents, each ordered pair equally likely; on a network (a
    6 x 6 square lattice) one of its links, each equally likely.  Both compute
    the same expressions on the same numbers, so they agree to rounding.
    """
    graph = lattice([6, 6], periodic=False) if on_lattice else None
    seed = 4
    rng = generator(_run_seed(seed))
    x = rng.random(n).tolist()
    if graph is not None:
        links = [(u, int(v)) for u in range(n) for v in graph.indices[graph.indptr[u]:graph.indptr[u + 1]] if u < v]
        assert len(links) == 60  # 2 * 6 * 5 links of the lattice, each once
    for _ in range(30):
        if graph is None:
            first = rng.integers(0, n, size=n)
            second = rng.integers(0, n - 1, size=n)
            second += second >= first
            pairs = list(zip(first.tolist(), second.tolist(), strict=True))
            assert all(i != j for i, j in pairs)
        else:
            pairs = [links[k] for k in rng.integers(0, len(links), size=n)]
        x = _deffuant_reference(x, pairs, d, mu)
    r = simulate("PM-048", graph, epsilon=d, mu=mu, initial=n, seed=seed, max_steps=30)
    assert r.t[-1] == 30 * n
    assert np.max(np.abs(r.node["final_opinion"] - np.asarray(x))) < 1e-12


def test_deffuant_mean_is_kept_and_variance_decays_as_derived() -> None:
    """Two exact consequences of the update equations (own derivation, see
    ``analytic.deffuant_variance_factor``), with a threshold above every
    difference so that all pairs adjust:

    * a meeting keeps the sum of the two opinions, so the mean opinion never
      changes (checked to rounding in every run);
    * the expected variance after t meetings is the starting variance times
      (1 - 4 mu (1 - mu)/(N - 1))^t.  For N = 50 equally spaced start opinions
      and mu = 0.3, the mean over 600 runs after 1, 2 and 3 steps (50, 100, 150
      meetings) lies within 4 standard errors of that value.
    """
    n, mu, runs = 50, 0.3, 600
    start = np.linspace(0.0, 1.0, n)
    factor = analytic.deffuant_variance_factor(mu, n)
    var = np.empty((runs, 4))
    for k in range(runs):
        state = _start("PM-048", {"epsilon": 2.0, "mu": mu}, _values(start), seed=_run_seed(k))
        _advance(state, 3)
        rows = np.asarray(state.rows)  # columns: opinion groups, opinion variance, mean opinion
        assert np.max(np.abs(rows[:, 2] - 0.5)) < 1e-13
        var[k] = rows[:, 1]
    assert np.all(var[:, 0] == start.var())
    for step in (1, 2, 3):
        expected = start.var() * factor ** (step * n)
        assert abs(var[:, step].mean() - expected) < 4 * var[:, step].std() / sqrt(runs)
    # the law is not vacuous at this sample size: a factor for mu = 0.25 would be rejected
    wrong = start.var() * analytic.deffuant_variance_factor(0.25, n) ** (3 * n)
    assert abs(var[:, 3].mean() - wrong) > 8 * var[:, 3].std() / sqrt(runs)


def _peaks(x: np.ndarray, d: float, share: float = 0.05) -> list[tuple[float, float]]:
    """(mean opinion, share of agents) of every group of opinions that holds
    more than ``share`` of the agents; groups are separated by gaps of at least d/2."""
    xs = np.sort(x)
    cuts = np.flatnonzero(np.diff(xs) >= d / 2) + 1
    groups = np.split(xs, cuts)
    return [(float(g.mean()), g.size / xs.size) for g in groups if g.size > share * xs.size]


def test_deffuant_number_of_peaks_of_fig_4() -> None:
    """Fig. 4 (N = 1000, mu = 0.5, 250 samples per threshold; wings excluded)
    and Figs. 1-2, Sec. 2.2.

    Read from Fig. 4: every sample ends with one peak for d from 0.3 to 0.5 and
    with two peaks for d from 0.2 to 0.25.  Here: 10 samples at each of
    d = 0.5, 0.4, 0.3 (one peak in all) and d = 0.25, 0.22, 0.2 (two in all),
    300 steps (300,000 meetings) each.  The source does not define a peak or a
    wing by formula ('a few percent'); here a peak is a group holding more than
    5 % of the agents.

    Fig. 1 (d = 0.5): opinions converge to a single value, which by the
    conservation of the mean is the starting mean.  Fig. 2 (d = 0.2): two
    peaks, drawn near 0.23 and 0.73 for the sample shown; here every sample has
    its two peaks within 0.1 of 0.25 and 0.75 and more than d apart.

    The 'rough evaluation' of at most 1/(2d) peaks: at d = 0.1 (Fig. 3 shows
    four large groups) every sample has 4 or 5 peaks, never more than 1/(2d) = 5.
    """
    n = 1000
    for d in (0.5, 0.4, 0.3):
        for seed in range(10):
            r = simulate("PM-048", epsilon=d, initial=n, seed=seed, max_steps=300)
            peaks = _peaks(r.node["final_opinion"], d)
            assert len(peaks) == 1
            if d == 0.5:  # Fig. 1: full consensus on the starting mean
                assert r.stop_reason == "absorbed" and r.scalars["n_opinions"] == 1
                assert np.max(np.abs(r.node["final_opinion"] - r.node["initial_opinion"].mean())) < 1e-9
    for d in (0.25, 0.22, 0.2):
        for seed in range(10):
            r = simulate("PM-048", epsilon=d, initial=n, seed=seed, max_steps=300)
            peaks = _peaks(r.node["final_opinion"], d)
            assert len(peaks) == 2
            (low, _), (high, _) = peaks
            assert abs(low - 0.25) < 0.1 and abs(high - 0.75) < 0.1 and high - low > d
    counts = []
    for seed in range(10):
        r = simulate("PM-048", epsilon=0.1, initial=n, seed=seed, max_steps=300)
        counts.append(len(_peaks(r.node["final_opinion"], 0.1)))
    assert set(counts) <= {4, 5} and max(counts) <= analytic.deffuant_peak_estimate(0.1)


def test_deffuant_on_a_network_only_linked_agents_meet() -> None:
    """Sec. 3: 'agents only interact if they are directly connected'.

    A network of two separate pieces, a triangle (0, 1, 2) and a pair (3, 4),
    with a threshold above every difference.  Agents in different pieces never
    meet, so each piece converges to its own starting mean (the mean of a piece
    is kept by every meeting inside it): 0.25 and 0.75, although without a
    network the same five agents converge to their common mean 0.45.
    """
    g = StaticGraph.from_edges(5, [0, 1, 2, 3], [1, 2, 0, 4])
    start = [0.0, 0.25, 0.5, 0.5, 1.0]
    r = simulate("PM-048", g, epsilon=2.0, initial=_values(start), seed=1)
    assert r.stop_reason == "absorbed" and r.scalars["n_opinions"] == 2
    assert np.max(np.abs(r.node["final_opinion"] - np.array([0.25, 0.25, 0.25, 0.75, 0.75]))) < 1e-9
    r = simulate("PM-048", epsilon=2.0, initial=_values(start), seed=1)
    assert r.stop_reason == "absorbed" and np.max(np.abs(r.node["final_opinion"] - 0.45)) < 1e-9
    # a chain 0 - 1 - 2 with the ends 0.5 apart and a threshold of 0.3: whichever linked pair
    # meets first takes its midpoint and is then 0.375 from the third agent, out of reach for good
    for seed in range(10):
        chain = simulate("PM-048", path(3), epsilon=0.3, initial=_values([0.25, 0.5, 0.75]), seed=seed)
        assert chain.stop_reason == "absorbed"
        assert chain.node["final_opinion"].tolist() in ([0.375, 0.375, 0.75], [0.25, 0.625, 0.625])
    with pytest.raises(ValueError, match="one initial opinion per node"):
        simulate("PM-048", path(3), epsilon=0.3, initial=_values([0.1, 0.2]))


def test_deffuant_lattice_of_figs_5_and_6() -> None:
    """Figs. 5-6 (Sec. 3): a 29 x 29 square lattice, mu = 0.3, 100,000
    iterations (here 119 steps of 841 meetings, 100,079 meetings).

    The figures are grey-scale pictures and print no numbers, so only what the
    text states is checked, as an ordering that holds in each of 5 samples:

    * d = 0.3: 'a large majority of agents which have reached consensus around
      x = 0.5 apart from isolated agents which have "extremists" opinions':
      more than half of the agents are within 0.1 of 0.5, and some agents
      (but fewer than a quarter) are still below 0.2 or above 0.8;
    * d = 0.15: no such majority (fewer than a third of the agents within 0.1
      of 0.5): several values of the opinion persist side by side.
    """
    g = lattice([29, 29], periodic=False)
    for seed in range(5):
        wide = simulate("PM-048", g, epsilon=0.3, mu=0.3, seed=seed, max_steps=119).node["final_opinion"]
        narrow = simulate("PM-048", g, epsilon=0.15, mu=0.3, seed=seed, max_steps=119).node["final_opinion"]
        assert np.mean(np.abs(wide - 0.5) < 0.1) > 0.5
        extreme = np.mean((wide < 0.2) | (wide > 0.8))
        assert 0.0 < extreme < 0.25
        assert np.mean(np.abs(narrow - 0.5) < 0.1) < 1 / 3


# ================================================================ naming game
def test_naming_game_two_agents_by_hand() -> None:
    """Sec. 2 with two agents.  Game 1: the speaker has no word and invents one;
    the hearer does not know it (a failure) and adds it.  Both now hold that
    one word, which is the absorbing state: the run ends after exactly one
    game with one word invented and two words in total, whatever the seed."""
    for seed in range(20):
        r = simulate("PM-111", initial=2, seed=seed)
        assert r.stop_reason == "absorbed"
        assert r.scalars["convergence_time"] == 1 and r.scalars["words_invented"] == 1
        assert r.scalars["total_words"] == 2 and r.scalars["different_words"] == 1
        assert r.node["inventory_size"].tolist() == [1, 1] and r.node["only_word"].tolist() == [0, 0]
        assert r.series["success rate"].tolist() == [0.0, 0.0]


def _canonical(inventories: tuple[frozenset[int], ...]) -> tuple[frozenset[int], ...]:
    """Rename the words 0, 1, ... in order of first appearance (names carry no meaning)."""
    names: dict[int, int] = {}
    for inv in inventories:
        for w in sorted(inv):
            names.setdefault(w, len(names))
    return tuple(frozenset(names[w] for w in inv) for inv in inventories)


def _naming_exact(n: int, games: int) -> tuple[list[Fraction], list[dict[int, Fraction]]]:
    """Exact law of the naming game with ``n`` agents, by enumeration of every
    choice (speaker, hearer, word) with rational probabilities.

    Returns the probability that agreement is first reached at game t, for
    t = 0..games, and for each t the distribution of the total number of words
    after t games (runs that have agreed stay at n words).
    """
    def agreed(state: tuple[frozenset[int], ...]) -> bool:
        return all(len(inv) == 1 for inv in state) and len(set(state)) == 1

    pair = Fraction(1, n * (n - 1))
    dist: dict[tuple[frozenset[int], ...], Fraction] = {tuple(frozenset() for _ in range(n)): Fraction(1)}
    done = Fraction(0)
    first = [Fraction(0)]
    totals: list[dict[int, Fraction]] = [{0: Fraction(1)}]
    for _ in range(games):
        new: dict[tuple[frozenset[int], ...], Fraction] = {}
        arrived = Fraction(0)
        for state, prob in dist.items():
            fresh = 1 + max((w for inv in state for w in inv), default=-1)
            for s in range(n):
                said = sorted(state[s]) or [fresh]  # an empty inventory invents a new word
                for h in range(n):
                    if h == s:
                        continue
                    for w in said:
                        nxt = list(state)
                        if w in state[h]:
                            nxt[s] = nxt[h] = frozenset([w])
                        else:
                            nxt[s] = state[s] | {w}
                            nxt[h] = state[h] | {w}
                        key = _canonical(tuple(nxt))
                        p = prob * pair / len(said)
                        if agreed(key):
                            arrived += p
                        else:
                            new[key] = new.get(key, Fraction(0)) + p
        dist = new
        done += arrived
        first.append(arrived)
        total: dict[int, Fraction] = {n: done} if done else {}
        for state, prob in dist.items():
            k = sum(len(inv) for inv in state)
            total[k] = total.get(k, Fraction(0)) + prob
        totals.append(total)
    assert done + sum(dist.values()) == 1
    return first, totals


@pytest.mark.parametrize("n", [3, 4])
def test_naming_game_matches_exact_enumeration(n: int) -> None:
    """The exact law of the game for 3 and 4 agents, worked out without the
    engine by enumerating every choice with rational arithmetic, against
    20,000 simulated runs.

    * By hand (3 agents): agreement at game 2 needs game 2 to be one of the two
      first players speaking to the third agent, 2 of the 6 ordered pairs:
      probability 1/3; it is impossible at game 1.
    * The probability that agreement is first reached at game t, for every t up
      to 14, and the probability that it takes longer: each simulated frequency
      within 4.5 binomial standard errors (15 comparisons), and none where the
      exact value is 0.
    * The distribution of the total number of words after one step of the
      engine (n games, or fewer if agreement came first): each frequency within
      4.5 standard errors.
    """
    horizon, runs = 14, 20_000
    first, totals = _naming_exact(n, horizon)
    if n == 3:
        assert first[1] == 0 and first[2] == Fraction(1, 3)
    e = ensemble("PM-111", initial=n, n=runs, seed=30 + n)
    assert np.all(e.stop_reasons == "absorbed")
    t = e.scalars["convergence_time"].astype(np.int64)
    freq = np.bincount(np.minimum(t, horizon + 1), minlength=horizon + 2) / runs
    exact = np.array([float(p) for p in first] + [1.0 - float(sum(first))])
    assert np.all(freq[exact == 0] == 0)
    se = np.sqrt(exact * (1 - exact) / runs)
    assert np.all(np.abs(freq - exact)[exact > 0] < 4.5 * se[exact > 0])

    one = ensemble("PM-111", initial=n, n=runs, seed=40 + n, max_steps=1)
    words = one.scalars["total_words"].astype(np.int64)
    exact_words = np.zeros(max(int(words.max()), max(totals[n])) + 1)
    for k, p in totals[n].items():
        exact_words[k] = float(p)
    freq_words = np.bincount(words, minlength=exact_words.size) / runs
    assert np.all(freq_words[exact_words == 0] == 0)
    se = np.sqrt(exact_words * (1 - exact_words) / runs)
    assert np.all(np.abs(freq_words - exact_words)[exact_words > 0] < 4.5 * se[exact_words > 0])


def _naming_reference(n: int, run_seed: int, steps: int) -> tuple[list[tuple[int, int]], int | None, int]:
    """A second implementation of the rules of Sec. 2 with Python lists, fed the
    same random choices as the engine.  Returns (total words, different words)
    after each step, the game at which everyone agreed, and the number of words invented."""
    rng = generator(run_seed)
    inv: list[list[int]] = [[] for _ in range(n)]
    invented, game = 0, 0
    rows = []
    for _ in range(steps):
        speaker = rng.integers(0, n, size=n)
        hearer = rng.integers(0, n - 1, size=n)
        hearer += hearer >= speaker
        u = rng.random(n)
        for s, h, x in zip(speaker.tolist(), hearer.tolist(), u.tolist(), strict=True):
            if not inv[s]:
                inv[s].append(invented)
                invented += 1
                w = inv[s][0]
            else:
                w = inv[s][int(x * len(inv[s]))]
            if w in inv[h]:
                inv[s], inv[h] = [w], [w]
            else:
                inv[h].append(w)
            game += 1
            if all(len(a) == 1 for a in inv) and len({a[0] for a in inv}) == 1:
                rows.append((n, 1))
                return rows, game, invented
        rows.append((sum(len(a) for a in inv), len({w for a in inv for w in a})))
    return rows, None, invented


@pytest.mark.parametrize(("n", "seed"), [(30, 1), (30, 2), (200, 3)])
def test_naming_game_matches_independent_implementation(n: int, seed: int) -> None:
    """The engine (flat arrays, running counts of words) against a second
    implementation with one Python list per agent that recounts all words from
    scratch, given the same random choices: the same total and different
    numbers of words after every step, the same game of agreement, the same
    number of invented words.  Whole numbers, so the agreement is exact."""
    rows, agreed_at, invented = _naming_reference(n, _run_seed(seed), 400)
    assert agreed_at is not None
    r = simulate("PM-111", initial=n, seed=seed, max_steps=400)
    assert r.stop_reason == "absorbed" and r.scalars["convergence_time"] == agreed_at
    assert r.scalars["words_invented"] == invented
    assert r.series["total words"][1:].astype(int).tolist() == [a for a, _ in rows]
    assert r.series["different words"][1:].astype(int).tolist() == [b for _, b in rows]
    assert r.t[-1] == agreed_at


def test_naming_game_half_the_agents_invent_a_word() -> None:
    """Caption of Fig. 2: the number of different words has 'average maximum
    N/2'.  Exactly (own derivation, ``analytic.naming_game_words_invented``): a
    word is invented whenever the speaker has never played before, which
    happens in game s + 1 with probability (1 - 2/N)^s, N/2 times in all.

    * Over 300 runs with N = 400 the mean number of invented words is within 4
      standard errors of 200, and the largest number of different words ever
      present cannot exceed the number invented.
    * After the first step (N games) the expected number is (N/2)(1 - (1 - 2/N)^N):
      mean over 2000 runs within 4 standard errors.
    * 'Very early ... N_w(t) = 2t, N_d(t) = t' (Sec. 3): exact for the first
      game, checked in ``test_naming_game_two_agents_by_hand``.
    """
    n = 400
    e = ensemble("PM-111", initial=n, n=300, seed=5)
    assert np.all(e.stop_reasons == "absorbed")
    w = e.scalars["words_invented"]
    assert abs(w.mean() - analytic.naming_game_words_invented(n)) < 4 * w.std() / sqrt(w.size)
    e = ensemble("PM-111", initial=n, n=2000, seed=6, max_steps=1)
    w = e.scalars["words_invented"]
    assert np.all(e.scalars["different_words"] <= w)
    assert abs(w.mean() - analytic.naming_game_words_invented(n, n)) < 4 * w.std() / sqrt(w.size)


def test_naming_game_curves_of_fig_2() -> None:
    """Fig. 2 (N = 1000, curves averaged over 3000 runs), here averaged over
    150 runs recorded every 1000 games.

    Read from Fig. 2a: the averaged total number of words peaks at about
    10,000, at about t = 18,000.  Here: peak height between 9,500 and 11,000 and
    position between 16,000 and 20,000 (the reading is good to about 5 % in
    height and 2,000 games in position; sampling error is smaller than either).

    Fig. 2b: the averaged number of different words stays at its plateau N/2
    until t of about 20,000 and has fallen to 1 by about 60,000.  Here: within
    3 % of 500 at t = 10,000 and 20,000; below 5 at t = 60,000.

    Fig. 2c and Sec. 3: the success rate rises from near 0 to 1, passing 1/2
    near t = 38,000 (read from the figure; here between 34,000 and 42,000),
    and before the transition S(t) = 3t/N^2.  Here the share of successful
    games among games 1 to 10,000, averaged over the runs, is within 10 % of
    the value that law gives for the same games (0.015).  The law is
    reported by the source from its simulations and is not exact: later the
    measured rate falls below it (by 11 to 18 % around t = 15,000 to 20,000),
    which is recorded in the model's notes and not asserted here.
    """
    n, runs, blocks = 1000, 150, 100
    total = np.full((runs, blocks + 1), float(n))
    different = np.ones((runs, blocks + 1))
    success = np.ones((runs, blocks + 1))
    for k in range(runs):
        r = simulate("PM-111", initial=n, seed=1000 + k)
        assert r.stop_reason == "absorbed"
        m = min(blocks + 1, r.t.size)
        if r.t[m - 1] % n:  # the last, shorter step of the run is not a whole block
            m -= 1
        total[k, :m] = r.series["total words"][:m]
        different[k, :m] = r.series["different words"][:m]
        success[k, :m] = r.series["success rate"][:m]
    mean_total = total.mean(axis=0)
    assert 9_500 < mean_total.max() < 11_000
    assert 16_000 <= n * int(mean_total.argmax()) <= 20_000
    mean_different = different.mean(axis=0)
    assert abs(mean_different[10] - 500) < 15 and abs(mean_different[20] - 500) < 15
    assert mean_different[60] < 5
    mean_success = success.mean(axis=0)
    half = n * int(np.argmax(mean_success > 0.5))
    assert 34_000 <= half <= 42_000 and mean_success[90] > 0.99
    early = mean_success[1:11].mean()  # games 1..10,000; the law averaged over them is 3 * 5000.5 / N^2
    law = float(analytic.naming_game_early_success_rate(5000.5, n))
    assert abs(early / law - 1.0) < 0.10


def test_naming_game_scaling_of_fig_3() -> None:
    """Fig. 3a-b: the time at which the total number of words peaks and the
    height of the peak both grow as N^(3/2).

    From 100 runs at N = 250 and 60 at N = 1000 the two exponents, estimated as
    log(ratio of means)/log 4, are within 0.1 of 3/2: 1.50 for the time and
    1.44 for the height (1.50 and 1.46 between N = 500 and 2000 in a separate
    trial).  The height is still approaching its asymptotic growth at these
    sizes, which is the reason for the width of the tolerance; the statistical
    error of each estimate is about 0.01.  The convergence time, for which the
    source itself notes deviations from a pure power law, gives 1.32 here and
    is not asserted (recorded in docs/REGISTRY_ISSUES.md, 9.9).
    """
    small = ensemble("PM-111", initial=250, n=100, seed=7)
    large = ensemble("PM-111", initial=1000, n=60, seed=8)
    for key in ("time_of_max", "max_total_words"):
        exponent = np.log(large.scalars[key].mean() / small.scalars[key].mean()) / np.log(4.0)
        assert abs(exponent - 1.5) < 0.1


# ===================================================================== Sznajd
def _sznajd_engine(variant: str | None, n: int) -> tuple[Any, Any]:
    spec = models.get("PM-106")
    engine = engine_for("E1", spec.rule_for(variant))
    return engine, engine.compile(spec, path(n), {}, variant)


def _apply(codes: list[int], pair: tuple[int, int], variant: str | None = None) -> list[int]:
    """One update of the engine's kernel on the chosen neighbouring pair."""
    _, compiled = _sznajd_engine(variant, len(codes))
    c, g = compiled.data, compiled.graph
    link = np.flatnonzero((c["src"] == pair[0]) & (c["dst"] == pair[1]))
    assert link.size == 1
    arr = np.asarray(codes, np.int8)
    _pair_updates(arr, link.astype(np.int64), c["src"], c["dst"], g.indptr, g.indices, c["oppose"])
    return [int(v) for v in arr]


def test_sznajd_updates_by_hand() -> None:
    """Rules (r1) and (r2) of Sec. 2 on a chain of six, worked by hand
    (0 = A, 1 = B; sites numbered from 0).

    * (r1) Sites 1 and 2 agree (B, B) in A B B A A B: sites 0 and 3 take B,
      giving B B B B A B.
    * (r2) Sites 2 and 3 disagree (B, A) in A B B A A B: site 1 takes the
      opinion of site 3 (A) and site 4 that of site 2 (B), giving A A B A B B.
    * Free ends: for the pair (0, 1) only site 2 exists (it takes the opinion
      of site 0); for the pair (4, 5) only site 3 (it takes that of site 5).
    * The variant that keeps only (r1) leaves everything as it is when the
      pair disagrees, and acts as (r1) when it agrees.
    * The three steady states of Sec. 2 are unchanged by every pair.
    """
    start = [0, 1, 1, 0, 0, 1]
    assert _apply(start, (1, 2)) == [1, 1, 1, 1, 0, 1]
    assert _apply(start, (2, 3)) == [0, 0, 1, 0, 1, 1]
    assert _apply(start, (0, 1)) == [0, 1, 0, 0, 0, 1]
    assert _apply(start, (4, 5)) == [0, 1, 1, 1, 0, 1]
    assert _apply(start, (3, 4)) == [0, 1, 0, 0, 0, 0]
    assert _apply(start, (2, 3), "agreement-only") == start
    assert _apply(start, (1, 2), "agreement-only") == [1, 1, 1, 1, 0, 1]
    for steady in ([0] * 6, [1] * 6, [0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]):
        for i in range(5):
            assert _apply(steady, (i, i + 1)) == steady


def _sznajd_chain(n: int, r2: bool) -> np.ndarray:
    """Transition matrix of one update on all 2^n configurations, written from
    the source's rules with spins +1/-1 and sites 1..n; no use of the engine.
    Bit k of a configuration's number is 1 when site k + 1 holds B (spin -1)."""
    m = 2 ** n
    t = np.zeros((m, m))
    for code in range(m):
        spin = [0] + [-1 if (code >> k) & 1 else 1 for k in range(n)]  # spin[1..n]
        for i in range(1, n):  # the pair (i, i+1)
            new = list(spin)
            if spin[i] * spin[i + 1] == 1:  # (r1)
                if i - 1 >= 1:
                    new[i - 1] = spin[i]
                if i + 2 <= n:
                    new[i + 2] = spin[i]
            elif r2:  # (r2)
                if i - 1 >= 1:
                    new[i - 1] = spin[i + 1]
                if i + 2 <= n:
                    new[i + 2] = spin[i]
            t[code, sum(1 << k for k in range(n) if new[k + 1] == -1)] += 1.0
    return t / (n - 1)


@pytest.mark.parametrize("disagreement", ["oppose", "nothing"])
def test_sznajd_matches_exact_markov_chain(disagreement: str) -> None:
    """A chain of 7 sites against its exact Markov chain on all 128
    configurations, built from the source's rules without the engine.  One
    Monte Carlo step is 7 updates, so the step matrix is the seventh power of
    the update matrix.  By linear algebra: the configurations that never change
    (all A, all B and the two alternating ones), the probability of ending in
    each, and the mean number of steps until the end.  Without rule (r2) the
    alternating configurations are still unchanged by every update (no pair
    agrees) but the chain gives probability 0 of reaching them from anywhere
    else, which is the sense in which Sec. 5 says that 'there are only two
    steady states'.

    Simulated with 6,000 runs from each of two starts (B on sites 0, 1, 4 and
    B on sites 1, 2, 3, 5, 6):
      * the distribution of the number of B after one step: every probability
        within 4.5 binomial standard errors, none where the chain gives 0;
      * the probability of each final state: within 4 standard errors;
      * the mean number of steps to the end: within 4 standard errors.
    """
    n, runs = 7, 6000
    variant = None if disagreement == "oppose" else "agreement-only"
    update = _sznajd_chain(n, r2=disagreement == "oppose")
    step = np.linalg.matrix_power(update, n)
    m = 2 ** n
    alt = [sum(1 << k for k in range(0, n, 2)), sum(1 << k for k in range(1, n, 2))]
    fixed = [c for c in range(m) if update[c, c] > 1 - 1e-12]
    assert fixed == sorted([0, m - 1, *alt])
    moving = [c for c in range(m) if c not in fixed]
    inner = np.eye(len(moving)) - step[np.ix_(moving, moving)]
    ends = np.linalg.solve(inner, step[np.ix_(moving, fixed)])
    steps = np.linalg.solve(inner, np.ones(len(moving)))
    popcount = np.array([bin(c).count("1") for c in range(m)])

    for k, start in enumerate(([0, 1, 4], [1, 2, 3, 5, 6])):
        code = sum(1 << s for s in start)
        row = moving.index(code)
        one = ensemble("PM-106", path(n), initial=start, n=runs, seed=50 + k, max_steps=1, variant=variant)
        exact = np.bincount(popcount, weights=step[code], minlength=n + 1)
        freq = np.bincount(one.scalars["final_B"].astype(np.int64), minlength=n + 1) / runs
        assert np.all(freq[exact < 1e-15] == 0)
        se = np.sqrt(exact * (1 - exact) / runs)
        assert np.all(np.abs(freq - exact)[exact > 1e-15] < 4.5 * se[exact > 1e-15])

        full = ensemble("PM-106", path(n), initial=start, n=runs, seed=60 + k, variant=variant)
        assert np.all(full.stop_reasons == "absorbed")
        p = dict(zip(fixed, ends[row], strict=True))
        p_alt = sum(p[a] for a in alt)
        if disagreement == "nothing":
            assert np.all(ends[:, [fixed.index(a) for a in alt]] == 0) and full.scalars["alternating"].sum() == 0
        for name, exact_prob in (("all_A", p[0]), ("all_B", p[m - 1]), ("alternating", p_alt)):
            prob = min(1.0, max(0.0, float(exact_prob)))  # the linear solve can leave 1e-17 outside [0, 1]
            assert abs(full.scalars[name].mean() - prob) < 4 * sqrt(prob * (1 - prob) / runs) + 1e-12
        assert np.all(full.scalars["all_A"] + full.scalars["all_B"] + full.scalars["alternating"] == 1)
        took = full.scalars["steps_to_end"]
        assert abs(took.mean() - steps[row]) < 4 * took.std() / sqrt(runs)


def test_sznajd_half_chains_are_voter_models() -> None:
    """Rules (r1) and (r2) together make site i-1 copy site i+1 and site i+2
    copy site i whether the pair agrees or not, so the even and the odd sites
    each form a voter model, and a half ends all B with probability equal to
    its starting share of B (``analytic.sznajd_half_chain_consensus``; our
    derivation, the source does not state it).

    * Exactly, on the Markov chain of 6 sites built from the source's rules:
      for every one of the 60 changing configurations, P(even sites end all B)
      and P(odd sites end all B) equal the starting shares to 1e-12.  The two
      halves are not independent: for B on sites 1 and 4 the chain gives
      P(all B) = 4/21, not the product 1/9.
    * Simulated, 60 sites, B on the even sites among the first 40 (two thirds
      of the even half, none of the odd half): no run can end all B; the runs
      end alternating with probability 2/3 exactly and all A otherwise.  4,000
      runs, within 4 binomial standard errors.
    """
    n = 6
    update = _sznajd_chain(n, r2=True)
    m = 2 ** n
    alt_even, alt_odd = sum(1 << k for k in range(0, n, 2)), sum(1 << k for k in range(1, n, 2))
    fixed = [0, m - 1, alt_even, alt_odd]
    moving = [c for c in range(m) if c not in fixed]
    ends = np.linalg.solve(np.eye(len(moving)) - update[np.ix_(moving, moving)], update[np.ix_(moving, fixed)])
    for row, code in zip(ends, moving, strict=True):
        bits = [(code >> k) & 1 for k in range(n)]
        _p_a, p_b, p_even, p_odd = row
        assert abs(p_b + p_even - analytic.sznajd_half_chain_consensus(float(np.mean(bits[0::2])))) < 1e-12
        assert abs(p_b + p_odd - analytic.sznajd_half_chain_consensus(float(np.mean(bits[1::2])))) < 1e-12
    assert ends[moving.index((1 << 1) | (1 << 4)), 1] == pytest.approx(4 / 21, abs=1e-12)

    runs = 4000
    e = ensemble("PM-106", path(60), initial=list(range(0, 40, 2)), n=runs, seed=9)
    assert np.all(e.stop_reasons == "absorbed") and e.scalars["all_B"].sum() == 0
    assert abs(e.scalars["alternating"].mean() - 2 / 3) < 4 * sqrt((2 / 3) * (1 / 3) / runs)
    assert np.all(e.scalars["all_A"] + e.scalars["alternating"] == 1)


def test_sznajd_random_start_ends_as_the_source_reports() -> None:
    """Sec. 3: from 'a totally random initial state' (each site A or B with
    equal probability) the final state is all A, all B or alternating 'with
    probability 0.25, 0.25 and 0.5, respectively'.

    2,000 runs on a chain of 50, each from its own random start drawn here site
    by site: the three frequencies are within 4 binomial standard errors of
    0.25, 0.25 and 0.5 (0.039 and 0.045).  A typical run of the source's size,
    N = 1000, ends after some thousands of Monte Carlo steps ('typical
    relaxation time ... ~ 10^4 MCS'): one run here, between 10^3 and 10^5.
    """
    n, runs = 50, 2000
    rng = np.random.default_rng(11)
    engine, compiled = _sznajd_engine(None, n)
    ends = np.zeros(3)
    for k in range(runs):
        start = np.flatnonzero(rng.random(n) < 0.5)
        if start.size == 0:  # all A from the start: already a final state
            ends[0] += 1
            continue
        state = engine.initialise(compiled, InitSpec(mode="nodes", nodes=start.tolist()), _run_seed(k))
        assert engine.advance(state, StopSpec(max_steps=100_000)) == "absorbed"
        s = engine.scalars(state)
        ends += [s["all_A"], s["all_B"], s["alternating"]]
    assert ends.sum() == runs
    for freq, prob in zip(ends / runs, (0.25, 0.25, 0.5), strict=True):
        assert abs(freq - prob) < 4 * sqrt(prob * (1 - prob) / runs)
    big = simulate("PM-106", path(1000), initial=500, seed=1)
    assert big.stop_reason == "absorbed" and 1e3 < big.scalars["steps_to_end"] < 1e5


def test_sznajd_final_states_of_fig_5() -> None:
    """Fig. 5: probability of each final state against the initial
    concentration c_B of opinion B, 'cluster' start (the first c_B N sites hold
    B) and 'random' start (c_B N sites chosen at random); the source finds no
    significant difference between the two and averages 1000 samples.

    Read from the figure (to about 0.02): at c_B = 0.3 all A 0.50, all B 0.07,
    alternating 0.43; at 0.7 all B 0.50, all A 0.07, alternating 0.43; at 0.9
    all B 0.82, alternating 0.17, all A 0.01.  Here 1,500 runs on a chain of
    60 for each start and concentration; each frequency within 0.02 (reading)
    plus 4 standard errors of the figure's own 1000 samples and ours combined.
    'c_B > 0.7 is needed to obtain final state "all B" with probability greater
    than 0.5': at 0.6 the frequency is below 0.5, at 0.8 above.  The fit
    1.02 c_B^2.12 of the figure is within 0.03 of the frequencies found.
    """
    n, runs = 60, 1500
    figure = {0.3: (0.50, 0.07, 0.43), 0.7: (0.07, 0.50, 0.43), 0.9: (0.01, 0.82, 0.17)}
    for c_b, read in figure.items():
        k = round(c_b * n)
        for start, seed in ((list(range(k)), 20), (k, 21)):
            e = ensemble("PM-106", path(n), initial=start, n=runs, seed=seed + k)
            got = [e.scalars[key].mean() for key in ("all_A", "all_B", "alternating")]
            for g, p in zip(got, read, strict=True):
                se = sqrt(p * (1 - p) * (1 / runs + 1 / 1000))
                assert abs(g - p) < 0.02 + 4 * se
            assert abs(got[1] - 1.02 * c_b ** 2.12) < 0.03 + 4 * sqrt(got[1] * (1 - got[1]) / runs)
    below = ensemble("PM-106", path(n), initial=list(range(36)), n=runs, seed=31).scalars["all_B"].mean()
    above = ensemble("PM-106", path(n), initial=list(range(48)), n=runs, seed=32).scalars["all_B"].mean()
    assert below < 0.5 - 4 * sqrt(0.25 / runs) and above > 0.5 + 4 * sqrt(0.25 / runs)
