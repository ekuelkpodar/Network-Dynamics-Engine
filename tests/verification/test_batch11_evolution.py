"""Verification of three models:

* PM-286 the Bouchaud trap model, against Bouchaud (1992);
* PM-210 the Jain-Krishna autocatalytic network, against Jain and Krishna (1998);
* PM-209 Tangled Nature, against Christensen, di Collobiano, Hall and Jensen (2002).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import integrate, stats

from unde import analytic, ensemble, simulate
from unde.engines import e12_evolution as evo
from unde.engines.rng import seed_state

Floats = NDArray[np.float64]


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
    scale = sum(observed) / sum(expected)  # the truncated exact distribution may miss a sliver
    assert abs(scale - 1.0) < 1e-6
    return float(stats.chisquare(observed, [e * scale for e in expected]).pvalue)


def _binomial_sigma(p: float, n: int) -> float:
    return math.sqrt(p * (1.0 - p) / n)


# ================================================================= PM-286
def test_trap_lifetimes_follow_eq_2() -> None:
    """The lifetimes of the traps a system visits are draws from the source's
    Eq. (2), ψ(τ) = x τ0^x τ^-(1+x) for τ >= τ0 (with 10^12 traps none is
    visited twice in 20000 hops, so the visited ones are a plain sample):
    Kolmogorov-Smirnov test against the distribution 1 - (τ0/τ)^x."""
    x, tau0 = 1.5, 2.0
    r = simulate("PM-286", params={"states": 1e12, "x": x, "tau0": tau0}, max_time=1e9,
                 max_steps=20_000, seed=3)
    tau = r.events["trap_lifetime"]
    assert tau.size == 20_001 and tau.min() >= tau0
    p = stats.kstest(tau, lambda t: 1.0 - (tau0 / t) ** x).pvalue
    assert p > 0.01, p


def test_trap_first_stay_matches_the_exact_integral() -> None:
    """The chance that the system has not yet left its first trap at time t is
    the average of exp(-t/τ) over Eq. (2); in closed form
    x (τ0/t)^x γ(x, t/τ0).  The closed form is checked against direct numerical
    integration, and 20000 runs against the closed form (4 binomial standard
    errors)."""
    x, t = 0.3, 50.0
    exact = analytic.trap_stay_probability(t, x)
    direct, _ = integrate.quad(lambda u: x * u ** (x - 1.0) * math.exp(-t * u), 0.0, 1.0)  # u = 1/τ
    assert exact == pytest.approx(direct, rel=1e-8)
    n = 20_000
    e = ensemble("PM-286", params={"x": x, "t_w": t}, n=n, seed=5, max_time=t)
    assert np.all(e.scalars["reached_waiting_time"] == 1)
    stayed = float(np.mean(e.scalars["hops_before_waiting_time"] == 0))
    assert abs(stayed - exact) < 4.0 * _binomial_sigma(exact, n), (stayed, exact)


def test_trap_time_shares_are_proportional_to_lifetimes() -> None:
    """With a finite number of traps the system reaches equilibrium, where the
    share of time spent in a trap is proportional to its lifetime (the
    source's 'ergodic result', exact for this process).  Four traps, 200000
    hops: each share against τ_i / Στ within 5 standard errors (the time in
    trap i is a sum of n_i exponential stays, relative error 1/sqrt(n_i), and
    the visit counts differ by at most about that)."""
    r = simulate("PM-286", params={"states": 4, "x": 1.5}, max_time=1e12,
                 max_steps=200_000, seed=7)
    tau, spent, visits = r.events["trap_lifetime"], r.events["trap_time"], r.events["trap_visits"]
    assert tau.size == 4 and spent.sum() == pytest.approx(r.scalars["time"], rel=1e-9)
    assert visits.sum() == r.scalars["hops"] + 1
    exact = analytic.trap_equilibrium_weights(tau)
    share = spent / spent.sum()
    relative_error = np.sqrt(2.0 / visits.min()) * math.sqrt(2.0)
    assert np.all(np.abs(share / exact - 1.0) < 5.0 * relative_error), (share, exact)


@pytest.fixture(scope="module")
def aging_runs() -> dict[float, dict[str, Floats]]:
    """20000 systems for each of two waiting times, x = 0.4, followed for ten
    waiting times after the waiting time."""
    out = {}
    for t_w, seed in ((1e5, 11), (1e6, 12)):
        e = ensemble("PM-286", params={"x": 0.4, "t_w": t_w}, n=20_000, seed=seed,
                     max_time=11.0 * t_w)
        out[t_w] = {k: np.asarray(v, np.float64) for k, v in e.scalars.items()}
    return out


def test_trap_persistence_depends_on_the_ratio_of_times_only(aging_runs: dict[float, dict[str, Floats]]) -> None:
    """Aging: the relaxation after t_w depends on the ratio t/t_w only (what
    the source's remark iii states for its m(t, t_w)).  The share of systems
    still in the trap they occupied at t_w a time t later is the same for
    t_w = 10^5 and 10^6 at equal t/t_w (two-sample z-test, 4 standard
    errors), and equals the limit law
    1 - I_{t/(t+t_w)}(1 - x, x) (4 binomial standard errors).  The longest
    lifetime met by the waiting time is of the order of the waiting time
    (the source's 'key point', τ_max ≈ t_w): its median lies between t_w/10
    and 10 t_w."""
    x, n = 0.4, 20_000
    for ratio in (0.01, 0.1, 1.0, 10.0):
        exact = analytic.trap_persistence(ratio, 1.0, x)
        shares = []
        for t_w, d in aging_runs.items():
            stay = float(np.mean((d["left_trap_after_waiting_time"] == 0) | (d["exit_delay"] > ratio * t_w)))
            assert abs(stay - exact) < 4.0 * _binomial_sigma(exact, n), (t_w, ratio, stay, exact)
            shares.append(stay)
        assert abs(shares[0] - shares[1]) < 4.0 * math.sqrt(2.0) * _binomial_sigma(exact, n)
    for t_w, d in aging_runs.items():
        assert 0.1 * t_w < np.median(d["longest_lifetime_by_waiting_time"]) < 10.0 * t_w
        assert np.all(d["time"] == 11.0 * t_w) and np.all(d["reached_waiting_time"] == 1)


def test_trap_occupied_lifetime_has_the_exponent_of_eq_8(aging_runs: dict[float, dict[str, Floats]]) -> None:
    """The source's Eq. (8): the lifetime τ of the trap occupied at t_w has a
    density that depends on τ/t_w and falls as τ^-x for τ << t_w.  The exact
    limit law for this process (analytic.trap_lifetime_share) has exactly
    that small-ratio form, with the prefactor sin(πx)/(π Γ(x)); the simulated
    ratios τ/t_w follow it at both waiting times (Kolmogorov-Smirnov), and the
    share of ratios below 0.01 and below 0.1 is as the law says (4 binomial
    standard errors), which fixes exponent and prefactor."""
    x, n = 0.4, 20_000
    c = analytic.trap_occupation_prefactor(x)["exact"]
    # the law at small ratios is c u^(1-x) / (1-x): exponent 1 - x as in Eq. (8)
    for u in (1e-6, 1e-5, 1e-4):
        assert analytic.trap_lifetime_share(u, x) == pytest.approx(c * u ** (1.0 - x) / (1.0 - x), rel=2e-3)
    grid = np.logspace(-4, 9, 261)
    law = np.array([analytic.trap_lifetime_share(float(u), x) for u in grid])
    assert np.all(np.diff(law) > 0.0) and law[-1] > 0.999
    for t_w, d in aging_runs.items():
        ratio = d["lifetime_at_waiting_time"] / t_w
        for u in (0.01, 0.1):
            exact = analytic.trap_lifetime_share(u, x)
            assert abs(float(np.mean(ratio <= u)) - exact) < 4.0 * _binomial_sigma(exact, n), (t_w, u)
        p = stats.kstest(ratio, lambda u: np.interp(np.log(u), np.log(grid), law, left=0.0, right=1.0)).pvalue
        assert p > 0.01, (t_w, p)


# ================================================================= PM-210
def _integrate_shares(c: NDArray[np.float64], start: Floats, horizon: float) -> Floats:
    """Relative populations of the source's Eq. (2) at time ``horizon``."""
    def rhs(_t: float, x: Floats) -> Floats:
        growth = c @ x
        return np.asarray(growth - x * growth.sum(), np.float64)

    sol = integrate.solve_ivp(rhs, (0.0, horizon), start / start.sum(), method="LSODA",
                              rtol=1e-11, atol=1e-13)
    assert sol.success
    return np.asarray(sol.y[:, -1], np.float64)


def _limit_shares(c: NDArray[np.float64], start: Floats, horizon: float = 2000.0) -> Floats:
    """The attractor of Eq. (2) by integration.  When growth is a power of t
    times an exponential the shares approach their limit as 1/t; combining the
    values at ``horizon`` and twice ``horizon`` removes that term."""
    return 2.0 * _integrate_shares(c, start, 2.0 * horizon) - _integrate_shares(c, start, horizon)


def _graph(n: int, links: list[tuple[int, int]]) -> NDArray[np.float64]:
    """Adjacency matrix with c[i, j] = 1 for a link from j to i."""
    c = np.zeros((n, n))
    for j, i in links:
        c[i, j] = 1.0
    return c


def test_attractor_matches_integration_of_eq_2() -> None:
    """The exact attractor of the engine against numerical integration of the
    source's Eq. (2), from equal and from unequal starting populations, on
    graphs chosen to cover every branch: no links; a chain; a cycle with a
    tail; two separate cycles (a degenerate eigenvalue, where the limit
    depends on the start); a cycle feeding a cycle (growth t e^t); a slow part
    feeding the fastest cycle; and 40 random graphs of 8 species."""
    named = {
        "empty": _graph(4, []),
        "chain": _graph(5, [(0, 1), (1, 2), (3, 2)]),
        "cycle and tail": _graph(5, [(0, 1), (1, 0), (1, 2), (2, 3)]),
        "two cycles": _graph(6, [(0, 1), (1, 0), (2, 3), (3, 4), (4, 2), (4, 5)]),
        "cycle feeds cycle": _graph(5, [(0, 1), (1, 0), (1, 2), (2, 3), (3, 2), (3, 4)]),
        "chain feeds cycle": _graph(6, [(0, 1), (1, 2), (2, 3), (3, 2), (4, 2), (3, 5)]),
        "small cycle feeds large": _graph(7, [(0, 1), (1, 0), (1, 2), (2, 3), (3, 4), (4, 2), (2, 4),
                                              (4, 5), (6, 0)]),
    }
    rng = np.random.default_rng(31)
    graphs = list(named.items())
    for k in range(40):
        c = (rng.random((8, 8)) < (0.1 if k < 20 else 0.25)).astype(np.float64)
        np.fill_diagonal(c, 0.0)
        graphs.append((f"random {k}", c))
    for name, c in graphs:
        n = c.shape[0]
        for start in (np.ones(n), rng.uniform(0.5, 2.0, n)):
            lam, x, power = evo.attractor(c, start)
            assert lam == pytest.approx(float(np.linalg.eigvals(c).real.max()), abs=1e-9), name
            assert x.sum() == pytest.approx(1.0) and np.all(x >= 0.0)
            assert np.allclose(x, _limit_shares(c, start), atol=2e-4), (name, x)
            assert np.array_equal(x > 0.0, power == power.max())


def test_attractor_examples_stated_in_the_source() -> None:
    """Two statements of the source.  (a) A 2-cycle between two species in an
    otherwise cycle-free graph: 'x = (1/2, 1/2, 0, 0, ..., 0)' and λ1 = 1.
    (b) Without cycles 'y_i ~ t^r, where r is the length of the longest path
    terminating at i', and X_i = 0 'for all i except the nodes at which the
    longest paths in the graph terminate'."""
    c = _graph(6, [(0, 1), (1, 0), (2, 3), (4, 5)])
    lam, x, _ = evo.attractor(c)
    assert lam == pytest.approx(1.0) and np.allclose(x, [0.5, 0.5, 0, 0, 0, 0])
    # a cycle-free graph: paths 0 -> 1 -> 2 -> 3, 4 -> 2, 5 -> 6 -> 7 -> 8, and 9 alone
    links = [(0, 1), (1, 2), (2, 3), (4, 2), (5, 6), (6, 7), (7, 8)]
    lam, x, power = evo.attractor(_graph(10, links))
    longest = [0] * 10
    for _ in range(10):
        for j, i in links:
            longest[i] = max(longest[i], longest[j] + 1)
    assert lam == 0.0 and power.tolist() == longest
    assert np.flatnonzero(x).tolist() == [3, 8]
    # y_3 = t^3/6 and y_8 = t^3/6 from equal starts: equal shares
    assert np.allclose(x[[3, 8]], 0.5)
    assert evo.least_fit(x).tolist() == [0, 1, 2, 4, 5, 6, 7, 9]


def _has_cycle(c: NDArray[np.bool_]) -> bool:
    """Whether the directed graph has a cycle: repeated removal of species without catalysts."""
    alive = np.ones(c.shape[0], bool)
    while True:
        fed = c[:, alive].any(axis=1) & alive
        if fed.sum() == alive.sum():
            return bool(alive.any())
        alive = fed


def test_autocatalytic_set_statements_i_to_iv() -> None:
    """The source's statements on autocatalytic sets, on 400 random graphs of
    12 species: (ii) without an autocatalytic set (equivalently, without a
    cycle) λ1 = 0; (iii) with one, λ1 >= 1; (iv) if λ1 >= 1 the species with
    X_i > 0 form an autocatalytic set: each has a catalyst among them; and
    (i) that set contains a cycle."""
    rng = np.random.default_rng(41)
    with_cycle = 0
    for k in range(400):
        c = rng.random((12, 12)) < (0.03, 0.06, 0.1, 0.2)[k % 4]
        np.fill_diagonal(c, False)
        lam, x, _ = evo.attractor(c)
        if _has_cycle(c):
            with_cycle += 1
            assert lam >= 1.0 - 1e-9
            members = x > 0.0
            inside = c[np.ix_(members, members)]
            assert np.all(inside.any(axis=1)), "a member without a catalyst in the set"
            assert _has_cycle(inside)
        else:
            assert lam == 0.0
    assert 100 < with_cycle < 300  # both cases well covered


def test_three_species_chain_matches_exact_enumeration() -> None:
    """Three species, catalytic probability 0.4: the graph is one of 64, and
    the update rule (replace one of the least fit, drawn uniformly, by a
    species with fresh random links) is a Markov chain on them.  Its exact
    distribution after 4 updates is computed here with the least fit sets
    found independently, by integrating Eq. (2) from equal populations, and
    compared with 6000 runs on the joint outcome (links, largest eigenvalue,
    species with a share): chi-square test."""
    s, m, updates, n = 3, 0.8, 4, 6000
    p = m / (s - 1)
    pairs = [(i, j) for i in range(s) for j in range(s) if i != j]

    def matrix(code: int) -> NDArray[np.float64]:
        c = np.zeros((s, s))
        for bit, (i, j) in enumerate(pairs):
            c[i, j] = (code >> bit) & 1
        return c

    def code_of(c: NDArray[np.float64]) -> int:
        return sum(int(c[i, j]) << bit for bit, (i, j) in enumerate(pairs))

    transition = np.zeros((64, 64))
    outcome = {}
    for code in range(64):
        c = matrix(code)
        # after the extrapolation the shares are within about 1e-6 of their limits;
        # the limits of three species are 0 or at least 0.1
        x = _limit_shares(c, np.ones(s), horizon=5000.0)
        low = np.flatnonzero(x <= x.min() + 1e-4)
        outcome[code] = (int(c.sum()), round(float(np.linalg.eigvals(c).real.max()), 6),
                         int(np.count_nonzero(x > 1e-4)))
        for i in low:
            others = [k for k in range(s) if k != i]
            for bits in itertools.product((0, 1), repeat=2 * len(others)):
                new = c.copy()
                for k, b_in, b_out in zip(others, bits[: len(others)], bits[len(others):], strict=True):
                    new[i, k], new[k, i] = b_in, b_out
                weight = np.prod([p if b else 1.0 - p for b in bits])
                transition[code, code_of(new)] += weight / low.size
    assert np.allclose(transition.sum(axis=1), 1.0)
    start = np.array([p ** bin(code).count("1") * (1.0 - p) ** (6 - bin(code).count("1")) for code in range(64)])
    final = start @ np.linalg.matrix_power(transition, updates)
    exact: dict[object, float] = {}
    for code, prob in enumerate(final):
        exact[outcome[code]] = exact.get(outcome[code], 0.0) + float(prob)
    e = ensemble("PM-210", params={"s": s, "m": m}, n=n, seed=51, max_steps=updates)
    seen: dict[object, int] = {}
    for links, lam, share in zip(e.scalars["links"], e.scalars["largest_eigenvalue"],
                                 e.scalars["species_with_share"], strict=True):
        key = (int(links), round(float(lam), 6), int(share))
        seen[key] = seen.get(key, 0) + 1
    assert _chi_square_p(seen, exact) > 0.01


def test_random_run_keeps_a_random_graph() -> None:
    """The source's 'random run' (any species may be replaced): 'l keeps
    fluctuating about its initial average value ms'.  Exactly, the graph stays
    a random graph with link probability p, so after any number of updates
    the number of links is binomial: mean m s (4 standard errors) and variance
    s (s - 1) p (1 - p) (chi-square interval at 0.1%) over 2000 runs of 40 updates."""
    s, m, n = 20, 1.0, 2000
    e = ensemble("PM-210", params={"s": s, "m": m, "selection": "random"}, n=n, seed=61, max_steps=40)
    links = e.scalars["links"].astype(np.float64)
    exact = analytic.catalytic_random_graph_links(s, m)
    assert exact["mean"] == m * s
    assert abs(links.mean() - exact["mean"]) < 4.0 * math.sqrt(exact["variance"] / n)
    ratio = links.var(ddof=1) / exact["variance"]
    low, high = stats.chi2.ppf([0.0005, 0.9995], n - 1) / (n - 1)
    assert low < ratio < high, ratio


def test_eigenvalue_never_falls_while_the_set_does_not_span() -> None:
    """The source: 'Whenever s1 < s, λ1 is a non-decreasing function of n'
    (the replaced species lies outside the dominant set, so the set's cycles
    survive).  Checked at every update of 8 runs with 30 species; the largest
    eigenvalue is 0 before the first cycle and at least 1 after it, and every
    update changes only links of one species."""
    s = 30
    checked = 0
    for seed in range(8):
        r = simulate("PM-210", params={"s": s, "m": 0.4}, max_steps=1500, seed=70 + seed)
        lam = r.series["largest eigenvalue of the graph"]
        share = r.series["species with a non-zero share"]
        partial = share[:-1] < s
        assert np.all(lam[1:][partial] >= lam[:-1][partial] - 1e-9)
        checked += int(np.count_nonzero(partial & (lam[:-1] >= 1.0)))
        first = r.scalars["update_of_first_cycle"]
        spanned = r.scalars["update_when_all_species_have_share"]
        assert 0 <= first < spanned
        assert np.all(lam[:first] == 0.0) and np.all(lam[first:spanned] >= 1.0 - 1e-9)
        assert np.all(share[first:spanned] < s) and share[spanned] == s
        assert np.all((lam == 0.0) | (lam >= 1.0 - 1e-9))
    assert checked > 1000


def test_set_appears_grows_and_spans_the_graph() -> None:
    """The central result of the source with its own parameters (s = 100,
    m = 0.25, 7000 updates; Figs. 1-3), on three runs: the number of links
    'hovers around the value expected for a random graph, l ~ ms' until an
    autocatalytic set appears; the dominant set then grows until it spans the
    graph (s1 = s), at which point every species has a catalyst, so that the
    links have risen at least fourfold (Fig. 1: from 25 to about 125); and
    afterwards 'the average connectivity is much higher than the initial one'
    (here: more than twice, on average over the three runs).  A run without
    selection shows no rise."""
    s, m = 100, 0.25
    after = []
    for seed in (1, 2, 3):
        r = simulate("PM-210", max_steps=7000, seed=seed)
        links = r.series["links"]
        n1, n2 = r.scalars["update_of_first_cycle"], r.scalars["update_when_all_species_have_share"]
        assert 0 < n1 < n2 < 7000
        before = links[:n1]
        # a random graph has m s = 25 links with standard deviation 5
        assert abs(before.mean() - m * s) < 10.0 and before.max() < 3 * m * s
        assert r.series["species with a non-zero share"][n2] == s
        assert links[n2] >= s
        after.append(float(links[n2:].mean()))
    assert np.mean(after) > 2.0 * m * s, after
    r = simulate("PM-210", params={"selection": "random"}, max_steps=7000, seed=1)
    assert abs(r.scalars["late_mean_links"] - m * s) < 5.0


# ================================================================= PM-209
def test_tangled_couplings_have_the_stated_distribution() -> None:
    """The couplings as the source states them: a pair of positions is coupled
    with probability Θ (4 binomial standard errors); the two directions of a
    coupled pair differ; a position does not act on itself; with one gene the
    strength of a coupled pair is uniform on [-c, c] (Kolmogorov-Smirnov);
    with L genes the summed coupling has mean 0 and variance L c^2 / 3
    (independent uniform components; 4 standard errors each)."""
    rng = np.random.default_rng(81)
    key = np.uint64(123456789)
    genes, c, theta, n = 20, 100.0, 0.25, 40_000
    a = rng.integers(0, 2**genes, n)
    b = rng.integers(0, 2**genes, n)
    keep = a != b
    a, b = a[keep], b[keep]
    there = np.array([evo.coupling(int(i), int(j), genes, c, theta, key) for i, j in zip(a, b, strict=True)])
    back = np.array([evo.coupling(int(j), int(i), genes, c, theta, key) for i, j in zip(a, b, strict=True)])
    coupled = there != 0.0
    assert np.array_equal(coupled, back != 0.0), "a pair is coupled in both directions or in neither"
    assert abs(coupled.mean() - theta) < 4.0 * _binomial_sigma(theta, a.size)
    assert not np.any(there[coupled] == back[coupled])
    assert abs(np.corrcoef(there[coupled], back[coupled])[0, 1]) < 4.0 / math.sqrt(coupled.sum())
    assert evo.coupling(5, 5, genes, c, theta, key) == 0.0
    k = there[coupled]
    variance = genes * c * c / 3.0
    assert abs(k.mean()) < 4.0 * math.sqrt(variance / k.size)
    # variance of the sample variance of a sum of 20 uniforms: (kurtosis - 1) σ^4 / n, kurtosis 3 - 1.2/20
    assert abs(k.var() / variance - 1.0) < 4.0 * math.sqrt((2.0 - 0.06) / k.size)
    # one gene, every pair coupled: ±J with J uniform on [-c, c], for pairs of genomes of a larger space
    one = np.array([evo.coupling(int(i), int(j), 1, c, 1.0, key) for i, j in zip(a[:5000], b[:5000], strict=True)])
    assert stats.kstest(one, stats.uniform(-c, 2 * c).cdf).pvalue > 0.01
    # other keys give other couplings
    assert evo.coupling(3, 9, genes, c, 1.0, key) != evo.coupling(3, 9, genes, c, 1.0, np.uint64(5))


_KEY = np.uint64(99)  # the table of couplings used by the kernel-level tests


def _tangled_run(seed: int, steps: int, genes: int, mu: float, p_kill: float, p_mut: float,
                 c: float, n0: int) -> NDArray[np.int64]:
    """Occupancies of the positions after exactly ``steps`` time steps of the
    kernel, started with ``n0`` individuals at position 0, every pair of
    positions coupled (Θ = 1) with the strengths of ``evo.coupling`` for the
    key ``_KEY`` and the range ``c``."""
    slots = 16
    rng = seed_state(np.uint64(seed))
    genome = np.zeros(slots, np.int64)
    count = np.zeros(slots, np.int64)
    count[0] = n0
    counters = np.zeros(7, np.int64)
    counters[0], counters[1], counters[2] = n0, 1, 1
    full = np.zeros((slots, slots))
    slot_of = np.zeros(4096, np.int64)
    clock = np.zeros(2)
    why = evo.tangled_steps(steps, math.inf, genes, mu, p_kill, p_mut, c, 1.0, _KEY, rng, full, genome,
                            count, slot_of, counters, clock)
    assert why in (evo.DONE, evo.EXTINCT)
    out = np.zeros(2**genes, np.int64)
    for q in range(slots):
        if count[q] > 0:
            out[genome[q]] += count[q]
    assert out.sum() == counters[0]
    return out


def _tangled_chain(genes: int, mu: float, p_kill: float, p_mut: float, table: Floats, n0: int,
                   steps: int, most: int) -> dict[tuple[int, ...], float]:
    """Exact distribution of the occupancies after ``steps`` time steps for one
    gene (two positions) or none that matters (``table`` all zero: one position
    when ``p_mut`` = 0), by iterating the transition probabilities of one time
    step; states with more than ``most`` individuals are cut off."""
    assert genes == 1
    dist: dict[tuple[int, int], float] = {(n0, 0): 1.0}
    flip = p_mut
    for _ in range(steps):
        new: dict[tuple[int, int], float] = {}

        def add(state: tuple[int, int], prob: float, into: dict[tuple[int, int], float] = new) -> None:
            if prob > 0.0 and sum(state) <= most:
                into[state] = into.get(state, 0.0) + prob

        for (n_a, n_b), prob in dist.items():
            total = n_a + n_b
            if total == 0:
                add((0, 0), prob)
                continue
            # (1) removal of a random individual with probability p_kill
            after = [((n_a, n_b), 1.0 - p_kill)]
            if n_a:
                after.append(((n_a - 1, n_b), p_kill * n_a / total))
            if n_b:
                after.append(((n_a, n_b - 1), p_kill * n_b / total))
            for (k_a, k_b), q in after:
                size = k_a + k_b
                if size == 0:
                    add((0, 0), prob * q)
                    continue
                # (2) a random individual reproduces with probability p_off
                for mine, other, here in ((k_a, k_b, 0), (k_b, k_a, 1)):
                    if mine == 0:
                        continue
                    pick = mine / size
                    h = other * table[here, 1 - here] / size - mu * size
                    p_off = 1.0 / (1.0 + math.exp(-h))
                    add((k_a, k_b), prob * q * pick * (1.0 - p_off))
                    for moved, weight in ((0, (1 - flip) ** 2), (1, 2 * flip * (1 - flip)), (2, flip**2)):
                        mine_new, other_new = mine - 1 + (2 - moved), other + moved
                        state = (mine_new, other_new) if here == 0 else (other_new, mine_new)
                        add(state, prob * q * pick * p_off * weight)
        dist = new
    return {k: v for k, v in dist.items()}


def test_tangled_single_position_matches_the_exact_chain() -> None:
    """Without mutations the population stays at one position and
    H = -μN: a birth-death chain.  (a) Its exact distribution after 600 time
    steps against 5000 runs of the kernel (chi-square on N).  (b) The source's
    N* = ln((1 - p_kill)/p_kill)/μ is where births balance removals: the
    exact long-run mean population of the chain is within 1 of it, and a run
    of the engine for 400 generations has a late mean population within 5
    standard errors (from 8 batch means) of the exact long-run mean as sampled
    once per generation."""
    mu, p_kill, n0, steps, n = 0.05, 0.2, 20, 600, 5000
    exact_pairs = _tangled_chain(1, mu, p_kill, 0.0, np.zeros((2, 2)), n0, steps, most=200)
    exact: dict[object, float] = {k[0]: v for k, v in exact_pairs.items()}
    seen: dict[object, int] = {}
    for run in range(n):
        occupancy = _tangled_run(1000 + run, steps, 1, mu, p_kill, 0.0, 1.0, n0)
        assert occupancy[1] == 0
        seen[int(occupancy[0])] = seen.get(int(occupancy[0]), 0) + 1
    assert _chi_square_p(seen, exact) > 0.01
    # (b) μ = 0.01: N* = 138.6
    mu = 0.01
    n_star = analytic.tangled_single_position_population(mu, p_kill)
    assert n_star == pytest.approx(math.log(4.0) / mu)
    sizes = np.arange(0, 400)
    birth = np.zeros(400)
    death = np.zeros(400)
    for k in range(1, 399):  # one time step from population k
        stay_alive = 1.0 / (1.0 + math.exp(mu * k))  # p_off at population k
        after_kill = 1.0 / (1.0 + math.exp(mu * (k - 1)))  # p_off at population k - 1
        birth[k] = (1.0 - p_kill) * stay_alive
        death[k] = p_kill * (1.0 - after_kill)
    weights = np.zeros(400)
    weights[1] = 1.0
    for k in range(1, 398):  # detailed balance of a birth-death chain
        weights[k + 1] = weights[k] * birth[k] / death[k + 1]
    weights /= weights.sum()
    long_run_mean = float(weights @ sizes)
    assert abs(long_run_mean - n_star) < 1.0
    per_generation = weights[1:] / sizes[1:]  # a generation samples a state in proportion to 1/N
    per_generation_mean = float(per_generation @ sizes[1:] / per_generation.sum())
    r = simulate("PM-209", params={"mu": mu, "p_mut": 0.0, "N0": 139}, max_steps=400, seed=3)
    population = r.series["population"][80:]
    assert np.all(r.series["occupied positions in genome space"] == 1)
    batches = population[: 8 * (population.size // 8)].reshape(8, -1).mean(axis=1)
    assert abs(batches.mean() - per_generation_mean) < 5.0 * batches.std(ddof=1) / math.sqrt(8)


def test_tangled_two_positions_match_the_exact_chain() -> None:
    """One gene: two positions that act on each other, with mutations between
    them.  The exact distribution of the two occupancies after 300 time steps
    (all transition probabilities of a time step enumerated here: removal,
    choice of the parent, p_off from H with the population after the removal,
    0, 1 or 2 mutated copies) against 6000 runs of the kernel: chi-square on
    the pair of occupancies in bins of 4, and the two mean occupancies within
    4 standard errors."""
    genes, mu, p_kill, p_mut, c, n0, steps, n = 1, 0.05, 0.2, 0.1, 3.0, 12, 300, 6000
    table = np.array([[0.0, evo.coupling(0, 1, genes, c, 1.0, _KEY)],
                      [evo.coupling(1, 0, genes, c, 1.0, _KEY), 0.0]])
    assert table[0, 1] != 0.0 and table[1, 0] != 0.0 and abs(table).max() <= c
    exact_pairs = _tangled_chain(genes, mu, p_kill, p_mut, table, n0, steps, most=160)
    assert sum(exact_pairs.values()) == pytest.approx(1.0, abs=1e-9)
    runs = np.array([_tangled_run(5000 + k, steps, genes, mu, p_kill, p_mut, c, n0) for k in range(n)])
    exact: dict[object, float] = {}
    for (n_a, n_b), prob in exact_pairs.items():
        exact[(n_a // 4, n_b // 4)] = exact.get((n_a // 4, n_b // 4), 0.0) + prob
    seen: dict[object, int] = {}
    for n_a, n_b in runs:
        seen[(int(n_a) // 4, int(n_b) // 4)] = seen.get((int(n_a) // 4, int(n_b) // 4), 0) + 1
    assert _chi_square_p(seen, exact) > 0.01
    for which in (0, 1):
        mean = sum(prob * state[which] for state, prob in exact_pairs.items())
        second = sum(prob * state[which] ** 2 for state, prob in exact_pairs.items())
        assert abs(runs[:, which].mean() - mean) < 4.0 * math.sqrt((second - mean**2) / n)


def test_tangled_births_balance_deaths() -> None:
    """The source's Eq. (4): in a stationary population reproduction balances
    removal, p_off = p_kill on average.  Over a run with the parameters of
    Fig. 3: births - deaths is exactly the change of the population; the
    removals are a p_kill share of the time steps and the births match the
    summed reproduction probabilities (4 standard errors each); hence the mean
    reproduction probability equals p_kill within those errors plus the
    change of the population per time step."""
    r = simulate("PM-209", max_steps=1500, seed=9)
    d = r.scalars
    steps, births, deaths = d["time_steps"], d["births"], d["deaths"]
    assert births - deaths == d["population"] - 500
    assert abs(deaths / steps - 0.2) < 4.0 * _binomial_sigma(0.2, steps)
    mean_p = d["mean_reproduction_probability"]
    # every time step has one reproduction attempt (the population never died out)
    assert d["extinct"] == 0
    assert abs(births / steps - mean_p) < 4.0 * math.sqrt(0.25 / steps)
    slack = 4.0 * _binomial_sigma(0.2, steps) + 4.0 * math.sqrt(0.25 / steps) + abs(births - deaths) / steps
    assert abs(mean_p - 0.2) < slack
    assert d["generations"] == pytest.approx(1500.0, abs=1e-3)


def test_tangled_population_alternates_between_quiet_and_hectic() -> None:
    """The central result of the source (Fig. 3, same parameters): 'Regions of
    high population and low relative fluctuations (q-ESS) are clearly
    distinct from regions of low population and high relative fluctuations
    (transition periods)'.  Three runs of 6000 generations, cut into windows
    of 100 generations: every run has quiet windows (relative fluctuation
    below 3%) and hectic ones (above 15%); the quiet windows have the larger
    population, by more than 500 individuals on average; and across windows
    the mean population falls with the relative fluctuation (rank correlation
    below -0.6)."""
    for seed in (1, 2, 3):
        r = simulate("PM-209", max_steps=6000, seed=seed)
        population = r.series["population"][1:].reshape(60, 100)
        mean = population.mean(axis=1)
        fluctuation = population.std(axis=1) / mean
        quiet, hectic = fluctuation < 0.03, fluctuation > 0.15
        assert quiet.sum() >= 3 and hectic.sum() >= 3, (seed, quiet.sum(), hectic.sum())
        assert mean[quiet].mean() > mean[hectic].mean() + 500.0
        assert mean[quiet].min() > 1000.0
        assert stats.spearmanr(mean, fluctuation).statistic < -0.6
