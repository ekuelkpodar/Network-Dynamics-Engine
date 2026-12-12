"""Verification of three models:

* PM-250 exploration and preferential return, against Song, Koren, Wang, Barabási (2010);
* PM-255 payment-system gridlock, against Beyeler, Glass, Bech, Soramäki (2007);
* PM-211 the adaptive threshold network, against Bornholdt and Rohlf (2000).
"""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction

import numpy as np
import pytest
from scipy import sparse, stats
from scipy.sparse.linalg import expm_multiply

from unde import analytic, ensemble, simulate
from unde.engines import e1_rewire
from unde.engines.rng import seed_state
from unde.substrates import barabasi_albert, path, star
from unde.substrates.static import StaticGraph


def _chi_square_p(seen: dict[object, int], exact: dict[object, float]) -> float:
    """p-value of a chi-square test of counts against exact probabilities.
    Outcomes expected fewer than 5 times are pooled into one."""
    total = sum(seen.values())
    assert set(seen) <= set(exact), "an outcome occurred that the exact calculation excludes"
    observed, expected, rest_o, rest_e = [], [], 0.0, 0.0
    for outcome, prob in exact.items():
        if prob * total >= 5.0:
            observed.append(float(seen.get(outcome, 0)))
            expected.append(prob * total)
        else:
            rest_o += seen.get(outcome, 0)
            rest_e += prob * total
    if rest_e > 0.0:
        observed.append(rest_o)
        expected.append(rest_e)
    return float(stats.chisquare(observed, expected).pvalue)


# ---------------------------------------------------------------- PM-250
def test_number_of_locations_follows_the_exact_chain() -> None:
    """The number S of distinct locations rises by one with probability ρ S^-γ
    at every move (Eq. 3 of the source), whatever else happens.  Its exact
    distribution after 80 moves (a recursion over that chain) against 6000
    simulated individuals: chi-square test and mean."""
    rho, gamma, moves = 0.6, 0.2, 80
    exact = analytic.exploration_return_locations_distribution(moves, rho, gamma)
    assert exact.sum() == pytest.approx(1.0, abs=1e-12)
    e = ensemble("PM-250", n=6000, seed=11, max_steps=moves, rho=rho, gamma=gamma)
    assert set(e.scalars["moves"]) == {moves}
    s = e.scalars["distinct_locations"]
    assert np.array_equal(s, e.scalars["explorations"] + 1)
    seen = {int(v): int(c) for v, c in zip(*np.unique(s, return_counts=True), strict=True)}
    p = _chi_square_p(seen, {k: float(q) for k, q in enumerate(exact) if q > 0.0})
    assert p > 0.01, p
    mean = analytic.exploration_return_mean_locations(moves, rho, gamma)
    assert abs(s.mean() - mean) < 4.0 * s.std(ddof=1) / math.sqrt(s.size)
    # the continuum solution of dS/dn = ρ S^-γ, which gives the source's S ~ n^(1/(1+γ))
    long = analytic.exploration_return_mean_locations(20_000, rho, gamma)
    assert long == pytest.approx(((1.0 + gamma) * rho * 20_000) ** (1.0 / (1.0 + gamma)), rel=0.01)


def _exact_visits(moves: int, rho: Fraction, gamma: int) -> dict[tuple[int, int], Fraction]:
    """Exact distribution of (number of locations, visits to the most visited
    location) after ``moves`` moves, by following every sequence of moves.  A
    state is the tuple of visit counts in order of discovery."""
    dist: dict[tuple[int, ...], Fraction] = {(1,): Fraction(1)}
    for _ in range(moves):
        new: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
        for visits, prob in dist.items():
            explore = rho / Fraction(len(visits)) ** gamma
            new[(*visits, 1)] += prob * explore
            total = sum(visits)
            for i, v in enumerate(visits):
                back = list(visits)
                back[i] += 1
                new[tuple(back)] += prob * (1 - explore) * Fraction(v, total)
        dist = new
    out: dict[tuple[int, int], Fraction] = defaultdict(Fraction)
    for visits, prob in dist.items():
        out[(len(visits), max(visits))] += prob
    return dict(out)


def test_first_moves_match_exact_enumeration() -> None:
    """Six moves with ρ = 1/2, γ = 1: the exact joint distribution of the number
    of locations and the visits to the most visited one (every sequence of
    explorations and returns, returns chosen in proportion to earlier visits,
    Eq. 4) against 30 000 simulated individuals, by a chi-square test."""
    moves = 6
    exact = _exact_visits(moves, Fraction(1, 2), 1)
    assert sum(exact.values()) == 1
    e = ensemble("PM-250", n=30_000, seed=5, max_steps=moves, rho=0.5, gamma=1.0)
    top = np.rint(e.scalars["share_of_visits_to_most_visited"] * (moves + 1)).astype(int)
    pairs, counts = np.unique(np.stack([e.scalars["distinct_locations"], top]), axis=1, return_counts=True)
    seen: dict[object, int] = {(int(a), int(b)): int(c) for (a, b), c in zip(pairs.T, counts, strict=True)}
    p = _chi_square_p(seen, {k: float(v) for k, v in exact.items()})
    assert p > 0.01, p


def test_waiting_times_and_jump_lengths_are_power_laws() -> None:
    """With ρ = 1, γ = 0 every move explores, so consecutive locations are one
    jump apart and the model is a plain continuous-time random walk.  Waiting
    times, jump lengths and directions of 40 walks of 100 moves against their
    laws (Kolmogorov-Smirnov): P(Δt > x) = x^-β, P(Δr > x) = x^-α, uniform angle."""
    alpha, beta = 0.75, 0.6
    waits, jumps, angles = [], [], []
    for seed in range(40):
        r = simulate("PM-250", seed=seed, max_steps=100, rho=1.0, gamma=0.0, jump_exponent=alpha,
                     wait_exponent=beta)
        assert r.scalars["distinct_locations"] == 101
        assert np.array_equal(r.series["moves made"], np.arange(101))
        waits.append(np.diff(r.t))
        dx, dy = np.diff(r.events["location_x"]), np.diff(r.events["location_y"])
        jumps.append(np.hypot(dx, dy))
        angles.append(np.arctan2(dy, dx))
    for sample, exponent in ((np.concatenate(waits), beta), (np.concatenate(jumps), alpha)):
        assert sample.min() >= 1.0
        assert stats.kstest(sample, lambda x, a=exponent: 1.0 - x ** -a).pvalue > 0.01
    assert stats.kstest(np.concatenate(angles), stats.uniform(-math.pi, 2.0 * math.pi).cdf).pvalue > 0.01


@pytest.mark.parametrize(("rho", "gamma"), [(0.1, 0.2), (0.3, 0.0)], ids=["gamma=0.2", "gamma=0"])
def test_visit_rank_exponent_of_eq_6(rho: float, gamma: float) -> None:
    """Eq. (6) of the source: the k-th most visited location takes a share of
    the visits f_k ~ k^-ζ with ζ = 1 + γ for γ > 0 and ζ = 1 - ρ for γ = 0.
    Slope of log f_k against log k over ranks 30 to 1000, mean over 10
    individuals of 10^6 moves each.

    For γ > 0 the source's argument drops the factor 1 - ρ S^-γ by which
    exploring slows the growth of visit counts.  Keeping it (own remark, same
    argument: d ln m/d ln n = 1 - ρ S^-γ and the k-th location is found when
    S = k) gives the local slope -(1 + γ)(1 - ρ k^-γ), which tends to -ζ for
    large k and is -(1 - ρ) for γ = 0.  The measured slope is compared with the
    fitted slope of that curve over the same ranks within three standard errors,
    and with ζ itself within 5 per cent."""
    zeta = analytic.exploration_return_exponents(rho, gamma, 0.6)["visit_rank"]
    assert zeta == pytest.approx(1.0 + gamma if gamma > 0 else 1.0 - rho)
    ranks = np.arange(30, 1001)
    if gamma > 0:
        curve = -(1.0 + gamma) * (np.log(ranks) + rho * ranks ** -gamma / gamma)
        expected = float(np.polyfit(np.log(ranks), curve, 1)[0])
    else:
        expected = -zeta
    slopes = []
    for seed in range(10):
        r = simulate("PM-250", seed=seed, rho=rho, gamma=gamma)
        assert r.scalars["moves"] >= 1_000_000
        visits = np.sort(r.events["location_visits"])[::-1]
        assert visits.sum() == r.scalars["moves"] + 1
        slopes.append(np.polyfit(np.log(ranks), np.log(visits[ranks - 1]), 1)[0])
    mean = float(np.mean(slopes))
    error = float(np.std(slopes, ddof=1) / math.sqrt(len(slopes)))
    assert abs(mean - expected) < 3.0 * error, (mean, error, expected)
    assert error < 0.02
    assert mean == pytest.approx(-zeta, rel=0.05)


@pytest.mark.parametrize(("beta", "early", "late"), [(0.6, 1e5, 1e9), (0.4, 1e7, 1e13)],
                         ids=["beta=0.6", "beta=0.4"])
def test_locations_grow_in_time_with_the_exponent_of_eq_5(beta: float, early: float, late: float) -> None:
    """Eq. (5) of the source: S(t) ~ t^μ with μ = β/(1+γ).  The same 120
    individuals are stopped at two times four (or six) decades apart; μ is
    measured from the two medians of S, its error by resampling the
    individuals, and compared within three standard errors."""
    gamma = 0.2
    mu = analytic.exploration_return_exponents(0.1, gamma, beta)["locations_in_time"]
    assert mu == pytest.approx(beta / (1.0 + gamma))
    a = ensemble("PM-250", n=120, seed=4, max_time=early, wait_exponent=beta)
    b = ensemble("PM-250", n=120, seed=4, max_time=late, max_steps=330, wait_exponent=beta)
    assert set(a.stop_reasons) == {"time-limit"} and set(b.stop_reasons) == {"time-limit"}
    first, second = a.scalars["distinct_locations"], b.scalars["distinct_locations"]
    assert np.all(second >= first)

    def slope(index: np.ndarray) -> float:
        return float(np.log(np.median(second[index]) / np.median(first[index])) / np.log(late / early))

    measured = slope(np.arange(120))
    rng = np.random.default_rng(0)
    error = float(np.std([slope(rng.integers(0, 120, 120)) for _ in range(500)]))
    assert abs(measured - mu) < 3.0 * error, (measured, error, mu)
    assert error < 0.03


# ---------------------------------------------------------------- PM-255
State = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]  # deposits, balances, queues


def _after_payment(graph: StaticGraph, state: State, payer: int) -> dict[State, Fraction]:
    """All outcomes of bank ``payer`` paying one unit: the receiver is a uniformly
    drawn neighbour, and a receiver with a queue pays one queued instruction on."""
    deposits, balance, queue = state
    neighbours = graph.indices[graph.indptr[payer]:graph.indptr[payer + 1]]
    out: dict[State, Fraction] = defaultdict(Fraction)
    for j in (int(x) for x in neighbours):
        d, b, q = list(deposits), list(balance), list(queue)
        b[payer] -= 1
        b[j] += 1
        d[j] += 1
        if q[j] > 0:
            q[j] -= 1
            for nxt, prob in _after_payment(graph, (tuple(d), tuple(b), tuple(q)), j).items():
                out[nxt] += prob / len(neighbours)
        else:
            out[(tuple(d), tuple(b), tuple(q))] += Fraction(1, len(neighbours))
    return dict(out)


def _payment_chain(graph: StaticGraph, per_link: int, starts: list[State]) -> tuple[list[State], sparse.csr_matrix]:
    """The Markov chain of the payment model on a small network: reachable
    states and the generator matrix Q (rows: from, columns: to)."""
    index: dict[State, int] = {s: i for i, s in enumerate(starts)}
    states = list(starts)
    rows, cols, vals = [], [], []
    k = 0
    while k < len(states):
        deposits, balance, queue = states[k]
        for i, units in enumerate(deposits):
            if units == 0:
                continue
            d = list(deposits)
            d[i] -= 1
            if balance[i] >= 1:
                outcomes = _after_payment(graph, (tuple(d), balance, queue), i)
            else:
                q = list(queue)
                q[i] += 1
                outcomes = {(tuple(d), balance, tuple(q)): Fraction(1)}
            for nxt, prob in outcomes.items():
                if nxt not in index:
                    index[nxt] = len(states)
                    states.append(nxt)
                rate = float(prob) * units / per_link
                rows += [k, k]
                cols += [index[nxt], k]
                vals += [rate, -rate]
        k += 1
    n = len(states)
    return states, sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))


def test_two_banks_match_the_exact_markov_chain() -> None:
    """Three banks in a line, d0 = 3, l = 1 (the two-bank case is the same with
    one link fewer; here the middle bank draws its receiver).  The middle bank
    starts with 1 or 2 units, the second with probability sqrt(2) - 1.  All
    reachable states (deposits, balances, queues of the three banks) are
    enumerated and the master equation is solved exactly.  Checked against
    simulated runs: the queued instructions and the number of banks with funds
    at time 3, and the time average of the queue between times 15 and 30."""
    g = path(3)
    d0 = 3
    extra = math.sqrt(2.0) - 1.0
    starts: list[State] = [((d0, 2 * d0, d0), (1, 1, 1), (0, 0, 0)), ((d0, 2 * d0, d0), (1, 2, 1), (0, 0, 0))]
    states, generator = _payment_chain(g, d0, starts)
    assert 100 < len(states) < 20_000, len(states)
    for deposits, balance, queue in states:
        assert sum(deposits) + sum(queue) == 4 * d0 and min(balance) >= 0
        assert all(b == 0 for b, q in zip(balance, queue, strict=True) if q > 0)
    p0 = np.zeros(len(states))
    p0[0], p0[1] = 1.0 - extra, extra
    waiting = np.array([sum(s[2]) for s in states], float)
    funded = np.array([sum(b >= 1 for b in s[1]) for s in states], float)
    transposed = generator.T.tocsc()

    at3 = expm_multiply(transposed * 3.0, p0)
    assert at3.sum() == pytest.approx(1.0, abs=1e-9)
    e = ensemble("PM-255", g, n=20_000, seed=3, max_time=3, liquidity=1.0, deposits_per_link=d0)
    assert np.all(e.scalars["total_deposits"] == 4 * d0)
    share_four = float(np.mean(e.scalars["total_balance"] == 4))
    assert abs(share_four - extra) < 4.0 * math.sqrt(extra * (1.0 - extra) / e.n)
    for name, values in (("queued_instructions", waiting), ("banks_with_funds", funded)):
        exact = float(at3 @ values)
        variance = float(at3 @ values ** 2) - exact ** 2
        assert abs(e.scalars[name].mean() - exact) < 4.0 * math.sqrt(variance / e.n), name

    grid = expm_multiply(transposed, p0, start=15.0, stop=30.0, num=301, endpoint=True)
    mean_queue = grid @ waiting
    from scipy.integrate import simpson

    exact_average = float(simpson(mean_queue, dx=15.0 / 300) / 15.0)
    long = ensemble("PM-255", g, n=3000, seed=8, max_time=30, liquidity=1.0, deposits_per_link=d0)
    measured = long.scalars["late_mean_queued_instructions"]
    assert abs(measured.mean() - exact_average) < 4.0 * measured.std(ddof=1) / math.sqrt(measured.size)
    assert exact_average > 0.5  # the queue is not negligible in this case


def test_deposits_without_congestion_follow_appendix_a() -> None:
    """With ample liquidity nothing is queued and every unit of deposit moves on
    its own, so deposits are spread multinomially over the banks (exact): mean
    d0 k_i, variance d0 k_i (1 - k_i / 2M).  For a bank with a small share of
    the links this is the Poisson law of the source's Eq. (A.1).

    Star of five leaves, d0 = 60: the hub holds half the links, so its variance
    is half the Poisson value; 500 runs.  Then a network of 200 banks, where
    every bank's share is small: the deposits of all banks, scaled by the
    Poisson deviation sqrt(d0 k_i), have variance 1 within sampling error."""
    g = star(6)
    d0 = 60
    mean, variance = analytic.payment_deposit_moments(g, d0)
    assert mean.tolist() == [300.0] + [60.0] * 5 and variance[0] == 150.0 and variance[1] == 54.0
    runs = 500
    hub, leaves = np.empty(runs), np.empty((runs, 5))
    for seed in range(runs):
        r = simulate("PM-255", g, seed=seed, max_time=8 * d0, liquidity=1000.0, deposits_per_link=d0)
        assert r.scalars["longest_cascade"] == 0 and not r.node["queue"].any()
        hub[seed], leaves[seed] = r.node["deposits"][0], r.node["deposits"][1:]
    spread = math.sqrt(2.0 / (runs - 1))  # relative standard error of a sample variance (normal limit)
    assert abs(hub.mean() - 300.0) < 4.0 * math.sqrt(150.0 / runs)
    assert abs(hub.var(ddof=1) / 150.0 - 1.0) < 4.0 * spread
    assert abs(leaves.var(axis=0, ddof=1).mean() / 54.0 - 1.0) < 4.0 * spread  # leaves are correlated: no gain from five
    assert abs(hub.var(ddof=1) / 300.0 - 1.0) > 4.0 * spread  # not Poisson: the hub is half the system

    big = barabasi_albert(200, 3, seed=1)
    d0 = 50
    mean, variance = analytic.payment_deposit_moments(big, d0)
    assert np.all(variance / mean > 0.9)
    scaled = []
    for seed in range(5):
        r = simulate("PM-255", big, seed=seed, max_time=10 * d0, liquidity=1000.0, deposits_per_link=d0)
        scaled.append((r.node["deposits"] - mean) / np.sqrt(variance))
    z = np.concatenate(scaled)
    assert abs(z.var() - 1.0) < 4.0 * math.sqrt(2.0 / z.size)
    assert abs(z.mean()) < 4.0 / math.sqrt(z.size)


def test_money_is_conserved_and_a_queue_means_no_funds() -> None:
    """Bookkeeping of Eqs. (1)-(3) on a congested run: balances add up to the
    initial liquidity, deposits plus queued instructions to the initial
    deposits, nothing is negative, and a bank with a queue has no funds."""
    g = barabasi_albert(60, 2, seed=4)
    degree = np.diff(g.indptr)
    for seed, liquidity in ((1, 0.5), (2, 1.0), (3, 3.3)):
        r = simulate("PM-255", g, seed=seed, max_time=300, liquidity=liquidity, deposits_per_link=200)
        queue, balance, deposits = r.node["queue"], r.node["balance"], r.node["deposits"]
        wanted = liquidity * np.sqrt(degree)
        assert np.floor(wanted).sum() <= balance.sum() <= np.ceil(wanted).sum()
        assert balance.sum() == r.scalars["total_balance"]
        assert deposits.sum() + queue.sum() == 200 * degree.sum() == r.scalars["total_deposits"]
        assert min(queue.min(), balance.min(), deposits.min()) >= 0
        assert queue.sum() == r.scalars["queued_instructions"] == r.series["queued instructions"][-1] > 0
        assert not balance[queue > 0].any()
        lengths, counts = r.events["cascade_length"], r.events["cascade_count"]
        assert lengths.max() == r.scalars["longest_cascade"]
        # every payment is either made on arrival or released from a queue
        assert r.series["payments in the last time unit"].sum() == counts.sum() + (lengths * counts).sum()
        assert (r.series["instructions in the last time unit"].sum()
                == r.series["payments in the last time unit"].sum() + queue.sum())


@pytest.mark.parametrize("liquidity", [1.0, 10.0])
def test_cascade_length_follows_eq_16(liquidity: float) -> None:
    """Eq. (16) of the source: in the quasi-steady state the mean length of a
    settlement cascade is 1/P(E) - 1, with P(E) the share of link ends at banks
    with funds (Eq. 14).  Scale-free network of 200 banks, d0 = 10 000, second
    half of 6000 time units.  With the share of instructions actually paid on
    arrival the relation is a balance of queued and released instructions and
    holds up to the growth of the queue over the window; with Eq. (14), which
    takes deposits at their initial values (Eq. 13), it is an approximation.
    Allowed: 1 % and 4 %; the measured gaps were at most 0.5 % and 1.8 %."""
    g = barabasi_albert(200, 3, seed=1)
    s = simulate("PM-255", g, seed=2, max_time=6000, liquidity=liquidity).scalars
    measured = s["late_mean_cascade_length"]
    assert measured > 3.0
    balance = analytic.payment_mean_cascade_length(s["late_share_paid_on_arrival"])
    by_links = analytic.payment_mean_cascade_length(s["late_share_of_link_ends_at_banks_with_funds"])
    assert measured == pytest.approx(balance, rel=0.01)
    assert measured == pytest.approx(by_links, rel=0.04)


def test_congestion_appears_as_liquidity_falls() -> None:
    """Sec. 4.1 and 5 of the source, on a scale-free network of 200 banks with
    d0 = 10 000 (return time sqrt(d0) = 100): at l = 250 payments follow
    instructions and almost nothing is queued; for l of 100 and below queues,
    cascades and the loss of correlation between instructions and payments
    appear and grow as l falls; queued deposits slow the instructions down by
    the share of deposits they hold (Eq. 10)."""
    g = barabasi_albert(200, 3, seed=1)
    assert analytic.payment_time_scales(10_000, 250)["return_time"] == 100.0
    runs = {liq: simulate("PM-255", g, seed=2, max_time=6000, liquidity=liq).scalars
            for liq in (250.0, 100.0, 10.0, 1.0)}
    calm = runs[250.0]
    assert calm["late_correlation_instructions_payments"] > 0.99
    assert calm["late_mean_cascade_length"] < 0.01 and calm["late_share_of_deposits_queued"] < 1e-5
    for more, less in ((250.0, 100.0), (100.0, 10.0), (10.0, 1.0)):
        a, b = runs[more], runs[less]
        assert b["late_mean_cascade_length"] > 2.0 * a["late_mean_cascade_length"]
        assert b["late_share_of_deposits_queued"] > 1.5 * a["late_share_of_deposits_queued"]
        assert b["late_correlation_instructions_payments"] < a["late_correlation_instructions_payments"]
        assert b["late_share_paid_on_arrival"] < a["late_share_paid_on_arrival"]
    assert runs[1.0]["late_correlation_instructions_payments"] < 0.3
    for s in runs.values():
        slowed = 1.0 - s["late_instruction_rate_relative"]
        assert slowed == pytest.approx(s["late_share_of_deposits_queued"], abs=0.003)


# ---------------------------------------------------------------- PM-211
def _weights(source: np.ndarray, sign: np.ndarray, degree: np.ndarray) -> np.ndarray:
    """The matrix c_ij of a network held as lists of incoming links."""
    n = degree.size
    matrix = np.zeros((n, n), int)
    for i in range(n):
        for k in range(degree[i]):
            assert source[i, k] != i and matrix[i, source[i, k]] == 0
            matrix[i, source[i, k]] = sign[i, k]
    return matrix


def _random_network(n: int, links: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = seed_state(np.uint64(seed))
    source, sign, degree = e1_rewire.random_network(n, links, rng)
    return source, sign, degree, _weights(source, sign, degree)


def test_update_and_attractor_match_direct_iteration() -> None:
    """Eqs. (1), (2) of the source with h = 0 on random networks of 12 nodes:
    every update equals sgn(C σ) computed with the weight matrix (sgn(0) = +1),
    and the attractor found (first return of a state) is the one found by
    iterating and looking states up in a dictionary; frozen nodes are those
    constant over that cycle.  Also the two readings of a zero sum."""
    n, max_updates = 12, 400
    lengths = set()
    for seed in range(60):
        source, sign, degree, matrix = _random_network(n, 6 + seed % 30, seed)
        assert np.count_nonzero(matrix) == degree.sum() == 6 + seed % 30
        rng = seed_state(np.uint64(1000 + seed))
        history = np.empty((max_updates + 1, n), np.int8)
        slots = np.empty(e1_rewire._table_size(max_updates), np.int64)
        first, last, found = e1_rewire.find_attractor(source, sign, degree, 1, max_updates, history,
                                                      slots, rng)
        assert found == 1 and set(np.unique(history[: last + 1])) <= {-1, 1}
        seen: dict[bytes, int] = {}
        state = history[0].astype(int)
        t = 0
        while state.tobytes() not in seen:
            seen[state.tobytes()] = t
            assert np.array_equal(state, history[t])
            state = np.where(matrix @ state >= 0, 1, -1)
            t += 1
        assert (first, last) == (seen[state.tobytes()], t)
        cycle = history[first:last]
        frozen = int(np.sum(np.all(cycle == cycle[0], axis=0)))
        assert e1_rewire.frozen_nodes(history, first, last, 1) == frozen
        lengths.add(last - first)
        # a zero sum leaves the node unchanged under the other reading
        new = np.empty(n, np.int8)
        e1_rewire.update(source, sign, degree, history[0], new, 0)
        total = matrix @ history[0].astype(int)
        assert np.array_equal(new, np.where(total > 0, 1, np.where(total < 0, -1, history[0])))
    assert len(lengths) > 3  # fixed points and cycles of several lengths occurred
    # no attractor within the limit: activity is judged over the last half of the updates
    history = np.ones((9, 3), np.int8)
    history[5:, 1] = -1
    history[8, 2] = -1
    assert e1_rewire.frozen_nodes(history, 4, 8, 0) == 2  # rows 5..8: nodes 0 and 1 constant there, node 2 not


def test_rewiring_follows_the_rule_of_the_source() -> None:
    """The rule in italics and steps (6), (7): a frozen node receives one link
    from a node it had none from, uniformly among those, with a sign ±1 of equal
    probability; an active node loses one of its links, each equally likely; then
    exactly one link of the network changes sign, each equally likely."""
    n = 6
    gained, lost, flipped, signs = np.zeros(n, int), np.zeros(n, int), np.zeros((n, n), int), 0
    trials = 6000
    rng = seed_state(np.uint64(9))
    for _ in range(trials):
        room, weights, degree, before = _random_network(n, 12, int(e1_rewire.next_u64(rng) >> np.uint64(1)))
        assert room.shape == (n, n - 1)
        # node 0 frozen, no sign change afterwards
        change = e1_rewire.rewire(room, weights, degree, 0, True, False, rng)
        after = _weights(room, weights, degree)
        diff = np.argwhere(after != before)
        if np.count_nonzero(before[0]) == n - 1:
            assert change == 0 and diff.size == 0
        else:
            assert change == 1 and diff.shape == (1, 2) and diff[0, 0] == 0 and diff[0, 1] != 0
            assert before[0, diff[0, 1]] == 0 and abs(after[0, diff[0, 1]]) == 1
            if np.count_nonzero(before[0]) == 2 and not before[0, 1:4].any():
                gained[diff[0, 1]] += 1
                signs += after[0, diff[0, 1]]
        # node 1 active, then one sign changes
        before = after
        change = e1_rewire.rewire(room, weights, degree, 1, False, True, rng)
        after = _weights(room, weights, degree)
        removed = np.argwhere((after == 0) & (before != 0))
        if np.count_nonzero(before[1]) == 0:
            assert change == 0 and removed.size == 0
        else:
            assert change == -1 and removed.shape == (1, 2) and removed[0, 0] == 1
            if np.count_nonzero(before[1]) == 2:
                lost[np.flatnonzero(before[1])[0] == removed[0, 1]] += 1
        changed = np.argwhere(after * before == -1)
        assert changed.shape == (1, 2)
        if np.count_nonzero(after) == 12:
            position = np.flatnonzero(after.ravel() != 0).tolist().index(int(changed[0, 0] * n + changed[0, 1]))
            flipped[0, position % n] += 1
    # the new link of a node whose two links come from nodes 4 and 5: senders 1, 2, 3 equally likely
    assert gained[1:4].sum() > 100 and gained[[0, 4, 5]].sum() == 0
    assert stats.chisquare(gained[1:4]).pvalue > 0.01
    assert abs(signs) < 4.0 * math.sqrt(gained.sum())
    # of two links either is lost with probability 1/2
    assert lost.sum() > 500 and stats.chisquare(lost[:2]).pvalue > 0.01
    # the link whose sign changes is uniform over the links (here by its position among 12, modulo 6)
    assert flipped[0].sum() > 1000 and stats.chisquare(flipped[0]).pvalue > 0.01


@pytest.mark.parametrize("n", [64, 256])
def test_frozen_share_of_fig_3(n: int) -> None:
    """Fig. 3 and Eqs. (5)-(7) of the source: the frozen component of random
    threshold networks, C(K, N) = (1 + tanh(-α (K - K0))) / 2 with
    K0 = 2 + (3.30 ± 0.17) N^-(0.34 ± 0.01) and α = (0.14 ± 0.016) N^(0.41 ± 0.01).
    Mean over 300 random networks per K (the source: 1000, T_max = 10 000),
    against the fit; allowed: the range of the fit when its four constants move
    within their stated errors, plus three standard errors of the mean."""
    for k in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        shares = np.array([e1_rewire.frozen_share(n, k, seed, max_updates=10_000) for seed in range(300)])
        error = float(shares.std(ddof=1) / math.sqrt(shares.size))
        fits = []
        for a in (3.13, 3.47):
            for beta in (0.33, 0.35):
                for b in (0.124, 0.156):
                    for g in (0.40, 0.42):
                        k0, alpha = 2.0 + a * n ** -beta, b * n ** g
                        fits.append(0.5 * (1.0 + math.tanh(-alpha * (k - k0))))
        centre = analytic.threshold_network_frozen_share(k, n)
        assert min(fits) <= centre <= max(fits)
        assert min(fits) - 3.0 * error <= shares.mean() <= max(fits) + 3.0 * error, (k, shares.mean(), centre)


@pytest.mark.parametrize("n", [64, 256])
def test_evolved_connectivity_of_eq_4(n: int) -> None:
    """Fig. 2 and Eq. (4) of the source: the links per node settle at
    K_ev = 2 + c N^-δ with c = 12.4 ± 0.5 and δ = 0.47 ± 0.01.  Independent
    runs started at K_ini = 3 (one of the source's two starts), T_max = 1000;
    K_ev is the mean over the second half of each run.  Allowed: the range of
    the formula when c and δ move within their stated errors, plus three
    standard errors of the mean over the runs."""
    runs, steps = (8, 30_000) if n == 64 else (4, 20_000)
    e = ensemble("PM-211", n=runs, seed=6, max_time=steps, nodes=n, connectivity=3.0)
    assert set(e.scalars["n_steps"]) == {steps}
    late = e.scalars["late_mean_links_per_node"]
    error = float(late.std(ddof=1) / math.sqrt(runs))
    low, high = 2.0 + 11.9 * n ** -0.48, 2.0 + 12.9 * n ** -0.46
    assert low < analytic.threshold_network_evolved_connectivity(n) < high
    assert low - 3.0 * error < late.mean() < high + 3.0 * error, (late.mean(), error, low, high)
    assert error < 0.05
    # most attractors are found within the limit, and the network is neither frozen nor chaotic
    assert np.all(e.scalars["share_of_steps_with_attractor"] > 0.5)
    assert np.all((e.scalars["mean_frozen_share"] > 0.2) & (e.scalars["mean_frozen_share"] < 0.8))


def test_connectivity_does_not_depend_on_the_start() -> None:
    """Fig. 1 of the source: started below and above (K_ini = 1.5 and 3.0), the
    links per node arrive at the same level.  N = 64, eight runs each."""
    low = ensemble("PM-211", n=8, seed=1, max_time=30_000, nodes=64, connectivity=1.5)
    high = ensemble("PM-211", n=8, seed=2, max_time=30_000, nodes=64, connectivity=3.0)
    a, b = low.scalars["late_mean_links_per_node"], high.scalars["late_mean_links_per_node"]
    error = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    assert abs(a.mean() - b.mean()) < 3.0 * error
    assert a.mean() > 3.0  # far from both starts
