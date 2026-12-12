"""Verification of engine E9: the supermarket model and the priority-list model.

Stationary averages are estimated from independent replications (separate
runs with separate random streams), never from one long run: the standard
error of a mean is the standard deviation across replications divided by the
square root of their number, which is valid whatever the correlation inside a
run.  Unless a docstring says otherwise a check passes when the difference is
below four standard errors.
"""

from __future__ import annotations

import itertools
import random

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from unde import analytic, ensemble, simulate
from unde.engines import ENGINES
from unde.models import get
from unde.run.config import InitSpec, StopSpec

Z = 4.0


def _se(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1) / np.sqrt(x.size))


# ------------------------------------------------------------------ supermarket
def test_supermarket_one_choice_is_mm1() -> None:
    """With one choice every server is an M/M/1 queue with arrival rate lambda,
    whatever the number of servers.  Mitzenmacher (2001) states for this case
    the expected time T_1 = 1/(1 - lambda) (Sec. 1 and 2.4) and the tail shares
    s_i = lambda^i (after Lemma 2); the time in an M/M/1 queue is exponential,
    so its variance is 1/(1 - lambda)^2 (standard queueing theory, not printed
    in the paper).  40 replications of 20 servers, lambda = 0.7, 20,000 time
    units after a warm-up of 500.  Customers still present at the end are not
    counted, which lowers the mean by about (time in system)/(run length) =
    2e-4 relative, well below the standard error."""
    lam = 0.7
    e = ensemble("PM-283", params={"servers": 20, "arrival_rate": lam, "choices": 1, "warmup": 500.0},
                 max_time=20_500.0, n=40, seed=101)
    checks = {"mean_time": 1 / (1 - lam), "variance_time": 1 / (1 - lam) ** 2,
              "mean_customers_per_server": lam / (1 - lam)}
    checks.update({f"share_{i}_or_more": lam**i for i in range(1, 6)})
    for name, exact in checks.items():
        x = e.scalars[name]
        assert abs(x.mean() - exact) < Z * _se(x), (name, x.mean(), exact, _se(x))
    assert _se(e.scalars["mean_time"]) < 0.01  # the check is sharp: 0.3 % of the mean


def _markov_chain_reference(n: int, d: int, lam: float, without: bool, cap: int) -> dict[str, float]:
    """Stationary averages of the supermarket model with ``n`` servers from its
    Markov chain on the queue lengths, each capped at ``cap`` (arrivals that
    would exceed the cap are refused; the stationary probability of having any
    queue at the cap is checked to be below 1e-6, so the cap changes the averages
    by far less than the simulation's standard error).  Written from the model definition, independent of the engine."""
    states = list(itertools.product(range(cap + 1), repeat=n))
    index = {s: k for k, s in enumerate(states)}
    samples = [c for c in itertools.product(range(n), repeat=d)
               if not without or len(set(c)) == d]
    rows, cols, vals = [], [], []
    for s in states:
        k = index[s]
        out = 0.0
        join = np.zeros(n)
        for c in samples:  # the first sampled server among the shortest
            best = c[0]
            for srv in c[1:]:
                if s[srv] < s[best]:
                    best = srv
            join[best] += 1.0 / len(samples)
        for srv in range(n):
            if join[srv] > 0 and s[srv] < cap:
                t = list(s)
                t[srv] += 1
                rate = lam * n * join[srv]
                rows.append(index[tuple(t)])
                cols.append(k)
                vals.append(rate)
                out += rate
            if s[srv] > 0:
                t = list(s)
                t[srv] -= 1
                rows.append(index[tuple(t)])
                cols.append(k)
                vals.append(1.0)
                out += 1.0
        rows.append(k)
        cols.append(k)
        vals.append(-out)
    q = sp.csr_matrix((vals, (rows, cols)), shape=(len(states), len(states))).tolil()
    q[0, :] = 1.0  # replace one balance equation by normalisation
    rhs = np.zeros(len(states))
    rhs[0] = 1.0
    pi = spla.spsolve(q.tocsc(), rhs)
    arr = np.asarray(states)
    assert pi.min() > -1e-12 and pi[arr.max(axis=1) == cap].sum() < 1e-6
    per_server = float(pi @ arr.mean(axis=1))
    out_d = {"mean_customers_per_server": per_server,
             "mean_time": per_server / lam}  # Little's law: N = (arrival rate) x T
    for i in range(1, 4):
        out_d[f"share_{i}_or_more"] = float(pi @ (arr >= i).mean(axis=1))
    return out_d


@pytest.mark.parametrize("sampling", ["with-replacement", "without-replacement"])
def test_supermarket_small_system_matches_markov_chain(sampling: str) -> None:
    """Exact small case worked independently: 3 servers, 2 choices, lambda = 0.8.
    The stationary distribution of the Markov chain on the three queue lengths
    is solved with SciPy and compared with 40 replications of 30,000 time units
    (warm-up 300).  The simulation measures every customer's time directly; the
    reference obtains the mean time from the mean number present (Little's law),
    so the two routes are different.  Both ways of sampling are covered: they
    are different chains when there are only 3 servers."""
    lam = 0.8
    ref = _markov_chain_reference(3, 2, lam, sampling == "without-replacement", cap=24)
    e = ensemble("PM-283", params={"servers": 3, "arrival_rate": lam, "choices": 2,
                                   "sampling": sampling, "warmup": 300.0},
                 max_time=30_300.0, n=40, seed=102)
    for name, exact in ref.items():
        x = e.scalars[name]
        assert abs(x.mean() - exact) < Z * _se(x), (name, x.mean(), exact, _se(x))
    assert _se(e.scalars["mean_time"]) < 0.005 * ref["mean_time"]


#: Mitzenmacher (2001), Table 1 (100 servers): (choices, lambda) -> (simulation, prediction)
TABLE_1 = {
    (2, 0.50): (1.2673, 1.2657), (2, 0.70): (1.6202, 1.6145), (2, 0.80): (1.9585, 1.9475),
    (2, 0.90): (2.6454, 2.6141), (2, 0.95): (3.4610, 3.3830), (2, 0.99): (5.9275, 5.4320),
    (3, 0.50): (1.1277, 1.1252), (3, 0.70): (1.3634, 1.3568), (3, 0.80): (1.5940, 1.5809),
    (3, 0.90): (2.0614, 2.0279), (3, 0.95): (2.6137, 2.5351), (3, 0.99): (4.4080, 3.8578),
    (5, 0.50): (1.0340, 1.0312), (5, 0.70): (1.1766, 1.1681), (5, 0.80): (1.3419, 1.3289),
    (5, 0.90): (1.6714, 1.6329), (5, 0.95): (2.0730, 1.9888), (5, 0.99): (3.4728, 2.9017),
}
#: Table 2 (500 servers, lambda = 0.99): choices -> prediction
TABLE_2_PREDICTION = {1: 100.00, 2: 5.4320, 3: 3.8578, 5: 2.9017}
#: Table 3 (100 servers, 2 choices): lambda -> simulated variance of the time in the system
TABLE_3_SIMULATION = {0.50: 1.4966, 0.70: 2.1304, 0.80: 2.7415, 0.90: 3.9689, 0.95: 5.4326,
                      0.99: 10.5856}


def test_supermarket_fixed_point_formulas() -> None:
    """The closed forms in :mod:`unde.analytic` against the paper: the tail
    shares of Lemma 2 make the right-hand side of Eq. (1) vanish, s_1 = lambda,
    and the expected time of Corollary 2 reproduces 17 of the 18 'Prediction'
    entries of Table 1 and the 4 of Table 2 to the four decimals printed.

    The exception is d = 2, lambda = 0.80, printed as 1.9475: Corollary 2 gives
    1 + 0.8^2 + 0.8^6 + 0.8^14 + 0.8^30 + ... = 1.94736.  The paper's own
    'Rel. Error' for that row, 0.5742 %, is what (simulation - prediction) /
    prediction gives for 1.9473, not for 1.9475 (0.5648 %), so the printed
    prediction is a misprint in the last digit; it is not asserted."""
    for d, lam in itertools.product((2, 3, 5), (0.5, 0.9, 0.99)):
        s = analytic.supermarket_tail(lam, d, np.arange(0, 12))
        assert s[0] == 1.0 and s[1] == pytest.approx(lam)
        rhs = lam * (s[:-2] ** d - s[1:-1] ** d) - (s[1:-1] - s[2:])
        assert np.max(np.abs(rhs)) < 1e-14
        # expected time = sum over i >= 0 of s_i^d (proof of Corollary 2)
        many = analytic.supermarket_tail(lam, d, np.arange(0, 40))
        assert analytic.supermarket_expected_time(lam, d) == pytest.approx(float(np.sum(many**d)))
    for (d, lam), (_sim, prediction) in TABLE_1.items():
        if (d, lam) != (2, 0.80):
            assert analytic.supermarket_expected_time(lam, d) == pytest.approx(prediction, abs=5.01e-5)
    t = analytic.supermarket_expected_time(0.80, 2)
    assert t == pytest.approx(1 + 0.8**2 + 0.8**6 + 0.8**14 + 0.8**30 + 0.8**62, abs=1e-6)
    assert t == pytest.approx(1.94736, abs=5e-6) and abs(t - TABLE_1[(2, 0.80)][1]) > 1e-4
    paper_sim = TABLE_1[(2, 0.80)][0]
    assert 100 * (paper_sim - t) / t == pytest.approx(0.5742, abs=0.003)
    assert 100 * (paper_sim - 1.9475) / 1.9475 == pytest.approx(0.5648, abs=0.0005)
    for d, prediction in TABLE_2_PREDICTION.items():
        assert analytic.supermarket_expected_time(0.99, d) == pytest.approx(prediction, abs=5.01e-5)


@pytest.mark.parametrize("d", [2, 3, 5])
def test_supermarket_reproduces_table_1(d: int) -> None:
    """Mitzenmacher (2001), Table 1: average time in a system of 100 servers
    for d = 2, 3, 5 choices and six arrival rates, and Table 3: the variance of
    that time for d = 2.  The settings of Sec. 4 are used: choices without
    replacement, runs of 100,000 time units of which the first 10,000 are
    discarded (the paper says 'time steps'; they are read here as units of
    time, and the agreement supports that reading), and, as in the paper, the
    average over 10 runs.

    The paper's entries are themselves averages of 10 runs and carry sampling
    error it does not report.  Assuming its runs scatter as ours do, the
    difference of two 10-run averages has standard error sd * sqrt(2/10), with
    sd the standard deviation across our runs; each printed value must lie
    within four of those (in a trial with 20 runs all 24 values lay within 2.1).
    The simulated time must also exceed the infinite-server 'Prediction'
    column, as it does in the paper."""
    for lam in (0.50, 0.70, 0.80, 0.90, 0.95, 0.99):
        paper_sim, prediction = TABLE_1[(d, lam)]
        e = ensemble("PM-283", params={"servers": 100, "arrival_rate": lam, "choices": d,
                                       "sampling": "without-replacement", "warmup": 10_000.0},
                     max_time=100_000.0, n=10, seed=103)
        x = e.scalars["mean_time"]
        tol = Z * float(np.std(x, ddof=1)) * np.sqrt(2 / 10)
        assert abs(x.mean() - paper_sim) < tol, (d, lam, x.mean(), paper_sim, tol)
        assert x.mean() - Z * _se(x) > prediction  # a finite system is slower than the limit
        if d == 2:
            v = e.scalars["variance_time"]
            tol_v = Z * float(np.std(v, ddof=1)) * np.sqrt(2 / 10)
            assert abs(v.mean() - TABLE_3_SIMULATION[lam]) < tol_v, (lam, v.mean(), tol_v)


def test_supermarket_approaches_fixed_point_with_more_servers() -> None:
    """Lemma 2 and Corollary 2 hold in the limit of infinitely many servers;
    the paper says the approximation 'does improve if the number of queues is
    increased' (Sec. 4).  For lambda = 0.9, d = 2 (with replacement, as the
    model is defined) the excess of the simulation over the fixed point is
    measured at 100, 400 and 1,600 servers, 10 replications each with the same
    number of customers (about 9 million per run, warm-up one tenth).

    Asserted, each with a margin of four standard errors of the difference:
    the excess at 400 servers is less than half that at 100, and at 1,600 less
    than a quarter, for the mean time and for the shares of servers with at
    least 4 and at least 5 customers (the quantities whose excess is resolved);
    and at 1,600 servers the mean time agrees with Corollary 2 within four
    standard errors.  Measured excess of the mean time: 0.043, 0.009, 0.002
    (standard error 0.0016), i.e. it falls roughly as 1/n.  The fixed point is
    not asserted for a finite system: at 1,600 servers the share with at least
    5 customers is still above Lemma 2 by 4.5 standard errors."""
    lam, d = 0.9, 2
    exact = {"mean_time": analytic.supermarket_expected_time(lam, d),
             "share_4_or_more": float(analytic.supermarket_tail(lam, d, 4)),
             "share_5_or_more": float(analytic.supermarket_tail(lam, d, 5))}
    excess: dict[int, dict[str, tuple[float, float]]] = {}
    for n, span in ((100, 100_000.0), (400, 25_000.0), (1_600, 6_250.0)):
        e = ensemble("PM-283", params={"servers": n, "arrival_rate": lam, "choices": d,
                                       "warmup": span / 10},
                     max_time=1.1 * span, n=10, seed=112)
        excess[n] = {k: (float(e.scalars[k].mean() - v), _se(e.scalars[k])) for k, v in exact.items()}
    for name in exact:
        d100, se100 = excess[100][name]
        for n, factor in ((400, 2.0), (1_600, 4.0)):
            dn, sen = excess[n][name]
            assert dn + Z * np.hypot(sen, se100 / factor) < d100 / factor, (name, n, dn, d100)
    dev, se = excess[1_600]["mean_time"]
    assert abs(dev) < Z * se and se < 0.002 * exact["mean_time"]


# ---------------------------------------------------------------- priority list
def test_priority_list_random_choice_is_geometric() -> None:
    """With p = 0 each of the L tasks is executed with probability 1/L per step,
    so the wait is geometric with mean L (exact; Barabási 2005 says only that
    the distribution is exponential in this limit, case (ii) and Fig. 3b).
    Checked for L = 7 over 30 replications of 200,000 steps, and for the
    setting of the paper's Fig. 3b (L = 100, p = 0.00001, 10^6 steps, 10
    replications), where the departure from p = 0 is of relative order 1e-5.
    Tasks still on the list at the end (L of them, against T executed) are
    not counted.  For the mean this matters: every step each of the L places on
    the list accrues one step of waiting, so (sum of the waits of executed
    tasks) + (sum of the ages of the tasks left) = L T exactly, and the mean
    wait of the executed tasks is L - (ages left)/T with almost no scatter
    (standard error 1e-5).  At p = 0 the age of each task left is geometric
    with mean L - 1, so the expected mean wait in a run of T steps is
    L - L (L - 1)/T = 6.99979, not 7; that exact value is what is asserted (a
    first version of this test compared with 7 and failed by 18 standard
    errors).  The probabilities are shifted by at most L/T (3.5e-5 and 1e-4),
    a fraction of their standard errors."""
    length = 7
    waits = [simulate("PM-214", list_length=length, p=0.0, max_time=200_000, seed=104,
                      realisation=k).events["waiting_time"] for k in range(30)]
    stats = {"mean": (np.array([w.mean() for w in waits]),
                      length - length * (length - 1) / 200_000)}
    for tau in (1, 2, 5):
        stats[f"P(wait = {tau})"] = (np.array([np.mean(w == tau) for w in waits]),
                                    float(analytic.priority_list_random_wait(length, tau)))
    for k in (10, 30):
        stats[f"P(wait > {k})"] = (np.array([np.mean(w > k) for w in waits]),
                                   (1 - 1 / length) ** k)
    for name, (x, exact) in stats.items():
        assert abs(x.mean() - exact) < Z * _se(x), (name, x.mean(), exact, _se(x))

    length = 100
    waits = [simulate("PM-214", list_length=length, p=0.00001, max_time=1_000_000, seed=105,
                      realisation=k).events["waiting_time"] for k in range(10)]
    for k in (100, 300, 600):
        x = np.array([np.mean(w > k) for w in waits])
        exact = (1 - 1 / length) ** k
        assert abs(x.mean() - exact) < Z * _se(x), (k, x.mean(), exact, _se(x))
    # exponential decay: the log of the survival function falls by ln(1 - 1/L) per step
    pooled = np.concatenate(waits)
    ks = np.arange(100, 901, 100)
    log_surv = np.log([np.mean(pooled > k) for k in ks])
    assert np.polyfit(ks, log_surv, 1)[0] == pytest.approx(np.log(1 - 1 / length), rel=0.01)


def test_priority_list_strict_priority_exact_transient() -> None:
    """Exact small case worked independently (not in the paper).  With p = 1 the
    tasks left behind are always the L - 1 lowest priorities drawn so far, so
    the task added at step s is executed at step s + 1 with probability
    (s + 1)/(L + s) (it must not be among the L - 1 lowest of L + s exchangeable
    draws).  30,000 independent runs of 25 steps with L = 4; each of the 24
    probabilities is compared with its binomial standard error.  The run-level
    scalar 'share_done_at_once' is checked against the same formula."""
    length, steps, runs = 4, 25, 30_000
    engine, spec = ENGINES["E9"], get("PM-214")
    from unde.substrates import NoGraph

    compiled = engine.compile(spec, NoGraph(), spec.resolve_params({"list_length": length, "p": 1.0}))
    at_once = np.zeros(steps, np.int64)
    for k in range(runs):
        state = engine.initialise(compiled, InitSpec(), 10_000 + k)
        engine.advance(state, StopSpec(max_time=steps))
        ev = engine.events(state)  # type: ignore[attr-defined]
        assert ev["waiting_time"].size == steps
        np.add.at(at_once, ev["added"][ev["waiting_time"] == 1], 1)
    assert at_once[0] == runs  # step 1 always executes one of the initial tasks
    s = np.arange(1, steps)
    exact = analytic.priority_list_at_once(length, s)
    sigma = np.sqrt(exact * (1 - exact) / runs)
    assert np.all(np.abs(at_once[1:] / runs - exact) < Z * sigma)
    e = ensemble("PM-214", params={"list_length": length, "p": 1.0}, max_time=steps, n=20_000,
                 seed=106)
    x = e.scalars["share_done_at_once"]
    assert abs(x.mean() - (1 + exact.sum()) / steps) < Z * _se(x)


def _reference_priority_list(length: int, p: float, steps: int, rng: random.Random) -> list[int]:
    """The model as the paper states it, in plain Python with its own random
    numbers: a list of (priority, step added) pairs."""
    tasks = [(rng.random(), 0) for _ in range(length)]
    waits = []
    for t in range(1, steps + 1):
        if rng.random() < p:
            idx = max(range(length), key=lambda i: tasks[i][0])
        else:
            idx = rng.randrange(length)
        waits.append(t - tasks[idx][1])
        tasks[idx] = (rng.random(), t)
    return waits


def test_priority_list_matches_reference_implementation() -> None:
    """An intermediate p, where no closed form is used: the engine against an
    independent plain-Python implementation of the paper's rule (L = 4,
    p = 0.7, 3,000 steps, 300 replications each).  Compared: the mean wait and
    the probabilities of a wait of 1, of 2 and of more than 10, each with the
    standard error of the difference of two independent means."""
    length, p, steps, runs = 4, 0.7, 3_000, 300
    rng = random.Random(107)
    ref = [np.asarray(_reference_priority_list(length, p, steps, rng)) for _ in range(runs)]
    got = [simulate("PM-214", list_length=length, p=p, max_time=steps, seed=108,
                    realisation=k).events["waiting_time"] for k in range(runs)]
    measures = {"mean": lambda w: w.mean(), "P(1)": lambda w: np.mean(w == 1),
                "P(2)": lambda w: np.mean(w == 2), "P(>10)": lambda w: np.mean(w > 10)}
    for name, f in measures.items():
        a, b = np.array([f(w) for w in ref]), np.array([f(w) for w in got])
        assert abs(a.mean() - b.mean()) < Z * np.hypot(_se(a), _se(b)), (name, a.mean(), b.mean())


def _tail_exponent(length: int, lo: int, hi: int, seed: int, runs: int = 60) -> tuple[float, float]:
    """Exponent alpha of P(wait) ~ wait^-alpha between 2^lo and 2^hi for
    p = 0.99999 and 10^6 steps: least-squares slope of the log density in
    octave bins (the paper's log-binning), pooled over ``runs`` independent
    runs, with a jackknife standard error over the runs."""
    edges = 2 ** np.arange(lo, hi + 1)
    counts = np.array([
        np.histogram(simulate("PM-214", list_length=length, p=0.99999, max_time=1_000_000, seed=seed,
                              realisation=k).events["waiting_time"], bins=edges)[0]
        for k in range(runs)])
    x = np.log(np.sqrt(edges[:-1] * edges[1:]))

    def slope(c: np.ndarray) -> float:
        return float(np.polyfit(x, np.log(c / np.diff(edges)), 1)[0])

    total = counts.sum(axis=0)
    leave_one_out = np.array([slope(total - c) for c in counts])
    se = np.sqrt((runs - 1) / runs * np.sum((leave_one_out - leave_one_out.mean()) ** 2))
    return -slope(total), float(se)


def test_priority_list_heavy_tail() -> None:
    """Barabási (2005): in the limit p -> 1 the waiting-time distribution has a
    power-law tail with exponent 1 (text before Eq. (1), Eq. (2) and Fig. 3a:
    uniform priorities, L = 100, p = 0.99999, T = 10^6), and the tail does not
    depend on L, 'the scaling holds for L = 2'.

    The paper's settings are used, 60 independent runs each.  The exponent is
    fitted where the tail is a power law in our data: waits of 256 to 16,384
    steps for L = 100 (below a few times L the density is not a power law: the
    counts per octave still rise) and 8 to 8,192 for L = 2.  These windows were
    chosen by looking at the simulated histograms, not taken from the paper,
    which gives no range.  Waits beyond about 2 % of the run are left out
    because tasks not yet executed when the run ends are not counted, which
    thins the far tail.  Measured: 1.013 +- 0.005 (L = 100) and 1.004 +- 0.010
    (L = 2); other seeds give 1.009 to 1.026.  The fit is consistent with 1
    within four standard errors, the tolerance used; the small excess over 1 is
    systematic (it is the same sign for every seed tried) and is not asserted
    away: with many more runs this test would detect it."""
    for length, lo, hi in ((100, 8, 14), (2, 3, 13)):
        alpha, se = _tail_exponent(length, lo, hi, seed=109)
        assert se < 0.02, (length, se)
        assert abs(alpha - 1.0) < Z * se, (length, alpha, se)
    # almost every task is executed one step after it arrives (the peak at 1 in the paper)
    r = simulate("PM-214", list_length=100, p=0.99999, max_time=1_000_000, seed=109)
    assert r.scalars["share_done_at_once"] > 0.99
    assert r.scalars["longest_wait"] > 100_000
