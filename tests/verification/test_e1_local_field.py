"""Verification of the local-field rules of engine E1.

PM-181 Random-field Ising avalanches.  Source: Sethna, Dahmen, Kartha,
Krumhansl, Roberts, Shore, Phys. Rev. Lett. 70, 3347 (1993), read as
arXiv:cond-mat/9210018v1.  Local field F_i = sum_j J_ij s_j + f_i + H (Eq. 2);
a spin flips when the sign of F_i changes; the field is changed adiabatically.

PM-120 Hopfield network.  Source: Hopfield, Proc. Natl. Acad. Sci. USA 79, 2554
(1982).  V_i -> 1 if sum_j T_ij V_j > U_i, -> 0 if < U_i (Eq. 1), units examined
one at a time at random; T_ij = sum_s (2 V_i^s - 1)(2 V_j^s - 1), T_ii = 0 (Eq. 2).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import chi2

from unde import analytic, ensemble, models, simulate
from unde.engines import engine_for
from unde.engines.e1_field import stored_states
from unde.engines.rng import derive_seeds
from unde.run.config import InitSpec, StopSpec
from unde.substrates import complete, erdos_renyi, lattice, ring
from unde.substrates.static import StaticGraph

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


# ===================================================================== PM-181
def _dense(g: StaticGraph, coupling: float) -> Floats:
    """The coupling matrix J_ij of a graph, as a dense array."""
    return np.asarray(g.to_scipy().toarray(), np.float64) * coupling


def _reference_sweep(j: Floats, f: Floats, legs: list[tuple[int, float]]
                     ) -> tuple[list[tuple[float, int, int, int]], NDArray[np.int64]]:
    """The sweep done the slow way, with a dense matrix and no bookkeeping: find
    the field at which the next spin flips, move the field there, then flip
    everything that is unstable, all at once, until nothing is.  Returns the
    avalanches as (field, size, rounds, direction) and the final spins.
    Shares no code or data structure with the engine."""
    s = -np.ones(f.size, np.int64)
    h = -math.inf
    out: list[tuple[float, int, int, int]] = []
    for d, target in legs:
        while True:
            local = j @ s + f
            waiting = np.flatnonzero(s == -d)
            if not waiting.size:
                break
            trigger = float(np.max(-local[waiting]) if d < 0 else np.min(-local[waiting]))
            if d * trigger > d * target:
                break
            h = trigger if d * trigger > d * h else h
            first = waiting[np.argmax(d * local[waiting])]
            flip = np.array([first])
            size = rounds = 0
            while flip.size:
                s[flip] = d
                size += flip.size
                rounds += 1
                local = j @ s + f
                flip = np.flatnonzero((s == -d) & (d * (local + h) >= 0))
            out.append((h, size, rounds, d))
        if math.isfinite(target):
            h = target
    return out, s


def _legs(sweep: str, fields: list[float]) -> list[tuple[int, float]]:
    if sweep == "up":
        return [(1, math.inf)]
    if sweep == "loop":
        return [(1, math.inf), (-1, -math.inf)]
    legs, at = [], -math.inf
    for value in fields:
        legs.append((1 if value > at else -1, value))
        at = value
    return legs


def _weighted_random_graph(n: int, seed: int) -> StaticGraph:
    base = erdos_renyi(n, 4.0, seed=seed)
    rng = np.random.default_rng(seed)
    src = np.repeat(np.arange(n), np.diff(base.indptr))
    keep = src < base.indices
    return StaticGraph.from_edges(n, src[keep], base.indices[keep], rng.uniform(0.2, 2.0, int(keep.sum())))


@pytest.mark.parametrize(("sweep", "fields"), [("up", [0.0]), ("loop", [0.0]),
                                               ("path", [0.8, -0.6, 0.3, -0.1, 2.5, -4.0])])
@pytest.mark.parametrize("which", ["lattice", "weighted"])
def test_field_sweep_matches_independent_reference_implementation(sweep: str, fields: list[float],
                                                                  which: str) -> None:
    """Every avalanche (field, size, number of rounds, direction) and the final
    state agree with a dense-matrix implementation that shares nothing with the
    engine, on an 8 x 8 lattice and on a random graph with unequal couplings."""
    g = lattice([8, 8], periodic=True) if which == "lattice" else _weighted_random_graph(60, 4)
    for seed, (disorder, coupling) in enumerate([(2.3, 1.0), (0.7, 1.0), (1.5, 0.4)]):
        r = simulate("PM-181", g, disorder=disorder, coupling=coupling, sweep=sweep,
                     turning_fields=fields, seed=seed)
        assert r.stop_reason == "absorbed"
        expected, spins = _reference_sweep(_dense(g, coupling), r.node["random_field"], _legs(sweep, fields))
        ev = r.events
        assert ev["size"].size == len(expected) > 0
        np.testing.assert_allclose(ev["field"], [e[0] for e in expected], rtol=0, atol=1e-12)
        assert ev["size"].tolist() == [e[1] for e in expected]
        assert ev["duration"].tolist() == [e[2] for e in expected]
        assert ev["direction"].tolist() == [e[3] for e in expected]
        assert np.array_equal(2 * r.node["final_state"].astype(np.int64) - 1, spins)
        assert r.scalars["largest_avalanche"] == max(e[1] for e in expected)
        assert r.scalars["avalanches"] == len(expected)


def test_field_sweep_worked_by_hand() -> None:
    """Two cases that can be done on paper (Eq. 2).

    No disorder, ring of 11 spins, J = 1: every spin has local field -2 + H, so
    nothing moves until H = 2; then one spin flips, its two neighbours feel
    0 + 2 > 0 and flip, and so on round the ring: one avalanche of all 11 spins
    at H = 2, in 1 + 5 rounds (the first spin, then two more per round).

    No coupling, disorder 1: spin i flips alone when H passes -f_i (rising) and
    again when H passes -f_i (falling): avalanches of size 1 at the fields -f_i
    in increasing and then decreasing order.
    """
    r = simulate("PM-181", ring(11), disorder=0.0, coupling=1.0, seed=3)
    assert r.events["size"].tolist() == [11] and r.events["field"].tolist() == [2.0]
    assert r.events["duration"].tolist() == [6]
    assert r.series["magnetization"].tolist() == [-1.0, 1.0] and r.stop_reason == "absorbed"
    assert r.scalars["largest_avalanche_fraction"] == 1.0

    r = simulate("PM-181", ring(40), disorder=1.0, coupling=0.0, sweep="loop", seed=3)
    f = r.node["random_field"]
    rising = np.sort(-f)
    np.testing.assert_allclose(r.events["field"], np.concatenate([rising, rising[::-1]]), atol=1e-15)
    assert set(r.events["size"].tolist()) == {1} and r.scalars["avalanches"] == 80
    assert r.series["magnetization"][40] == 1.0 and r.series["magnetization"][-1] == -1.0


def test_return_point_memory() -> None:
    """The theorem of the source: a system taken from H_B down to H_C and back to
    H_B (H staying between the two) is in exactly the state in which it left
    H_B; the same holds for a subloop inside the loop; and with all fields
    between H(0) and H(T) the final state depends only on H(T)."""
    g = lattice([12, 12, 12], periodic=True)
    for seed in range(3):
        def final(fields: list[float], seed: int = seed) -> NDArray[np.int8]:
            r = simulate("PM-181", g, disorder=3.5, sweep="path", turning_fields=fields, seed=seed)
            return np.asarray(r.node["final_state"], np.int8)

        at_b = final([1.0])
        assert 0.3 < at_b.mean() < 0.7  # the loop is not trivial: B is inside the transition
        at_c = final([1.0, -1.5])
        assert not np.array_equal(at_c, at_b)  # going down to C did change the state
        assert np.array_equal(final([1.0, -1.5, 1.0]), at_b)
        # a subloop D -> E -> D inside the loop B -> C -> B
        at_d = final([1.0, -1.5, 0.4])
        assert not np.array_equal(final([1.0, -1.5, 0.4, -0.6]), at_d)
        assert np.array_equal(final([1.0, -1.5, 0.4, -0.6, 0.4]), at_d)
        assert np.array_equal(final([1.0, -1.5, 0.4, -0.6, 0.4, 1.0]), at_b)
        # any history that stays between the start and the end leads to the same state
        assert np.array_equal(final([0.5, 0.2, 0.8, -0.3, 1.0]), at_b)
        # no passing: a larger field never gives a smaller state
        assert np.all(final([2.0]) >= at_b) and np.all(at_c <= at_b)


def test_mean_field_magnetization_follows_eq_3() -> None:
    """Every spin coupled to every other with J/N (complete network, coupling
    1/N): above the critical disorder (2/pi)^(1/2) J = 0.798 the magnetization at
    field H solves M = erf((J M + H) / (2^(1/2) R)), the paper's Eq. 3 for
    Gaussian random fields.  Checked at three fields for R = 1.6 and one for
    R = 1.0: 40 runs of 1000 spins each; tolerance 4 standard errors of the
    mean plus 2/N for the finite size (a spin does not couple to itself)."""
    n = 1000
    g = complete(n)
    assert analytic.rfim_mean_field_critical_disorder(1.0) == pytest.approx(0.7979, abs=1e-4)
    for disorder, field in [(1.6, -0.5), (1.6, 0.0), (1.6, 0.7), (1.0, 0.25)]:
        e = ensemble("PM-181", g, disorder=disorder, coupling=1.0 / n, sweep="path",
                     turning_fields=[field], n=40, seed=5)
        m = e.scalars["magnetization"]
        expected = analytic.rfim_mean_field_magnetization(field, disorder)
        assert expected == pytest.approx(math.erf((expected + field) / (math.sqrt(2) * disorder)), abs=1e-12)
        assert abs(m.mean() - expected) < 4 * m.std(ddof=1) / math.sqrt(m.size) + 2 / n
    with pytest.raises(ValueError, match="single-valued"):
        analytic.rfim_mean_field_magnetization(0.0, 0.5)


def test_mean_field_avalanche_sizes_follow_eq_4() -> None:
    """Avalanche sizes in the mean-field model follow the paper's Eq. 4,
    D(s, t) = s^(s-2)/(s-1)! (t+1)^(s-1) e^(-s(t+1)), t = 2 J rho(-J M - H) - 1.

    At R = 1.6 and H near 0 (where M = 0) t + 1 = 2 rho(0) = R_c / R = 0.4987.
    The avalanches that start at |H| < 0.1 in 40 runs of 1500 spins (about 3000
    avalanches; t + 1 changes by less than 1% over that window) are compared
    with Eq. 4 by a chi-square test over sizes 1..7 and '8 or more'; the test
    passes if the statistic is below the 99.9% point of chi-square with 7
    degrees of freedom.  The mean size is compared with the mean of Eq. 4,
    1 / (1 - (t+1)) = -1/t, within 4 standard errors."""
    n, disorder = 1500, 1.6
    g = complete(n)
    lam = analytic.rfim_mean_field_critical_disorder(1.0) / disorder
    sizes = []
    for k in range(40):
        r = simulate("PM-181", g, disorder=disorder, coupling=1.0 / n, seed=7, realisation=k)
        sizes.append(r.events["size"][np.abs(r.events["field"]) < 0.1])
    s = np.concatenate(sizes)
    assert s.size > 2500
    small = np.arange(1, 8)
    p = analytic.rfim_mean_field_avalanche_sizes(small, lam - 1.0)
    assert analytic.rfim_mean_field_avalanche_sizes(np.arange(1, 500), lam - 1.0).sum() == pytest.approx(1.0)
    assert p[0] == pytest.approx(math.exp(-lam)) and p[1] == pytest.approx(lam * math.exp(-2 * lam))
    expected = np.append(p, 1.0 - p.sum()) * s.size
    observed = np.append([(s == k).sum() for k in small], (s >= 8).sum())
    statistic = float(((observed - expected) ** 2 / expected).sum())
    assert statistic < chi2.ppf(0.999, df=7)
    assert abs(s.mean() - 1.0 / (1.0 - lam)) < 4 * s.std(ddof=1) / math.sqrt(s.size)


def test_cubic_lattice_has_an_infinite_avalanche_below_the_critical_disorder() -> None:
    """Fig. 2 of the source, 60^3 spins, J = 1: 'At R = 2 < R_c, there is an
    infinite avalanche'; 'For R = 2.6 > R_c the dynamics is macroscopically
    smooth'.  The paper gives no number for either statement, so only the
    contrast is checked: in each of 4 runs the largest avalanche flips more
    than half of the lattice at R = 2 and less than a tenth at R = 2.6."""
    g = lattice([60, 60, 60], periodic=True)
    below = ensemble("PM-181", g, disorder=2.0, n=4, seed=1).scalars["largest_avalanche_fraction"]
    above = ensemble("PM-181", g, disorder=2.6, n=4, seed=1).scalars["largest_avalanche_fraction"]
    assert below.min() > 0.5 and above.max() < 0.1


# ===================================================================== PM-120
def _exact_chain(t: Floats, threshold: float) -> tuple[Floats, Floats, NDArray[np.bool_]]:
    """The examination-by-examination Markov chain of Eq. 1 on all 2^N states,
    by enumeration: (absorption probabilities B[s, a] of ending in state a from
    state s, expected number of examinations from s, which states are stable).
    ``t[i, j]`` is the strength of the connection to i from j.  State number s
    has unit i on when bit i of s is set."""
    n = t.shape[0]
    size = 1 << n
    p = np.zeros((size, size))
    for s in range(size):
        v = np.array([(s >> i) & 1 for i in range(n)])
        for i in range(n):
            x = float(t[i] @ v)
            new = 1 if x > threshold else 0 if x < threshold else v[i]
            p[s, s ^ ((new ^ v[i]) << i)] += 1.0 / n
    stable = np.isclose(np.diag(p), 1.0)
    moving = ~stable
    q = p[np.ix_(moving, moving)]
    fundamental = np.linalg.inv(np.eye(int(moving.sum())) - q)
    b = np.zeros((size, size))
    b[np.ix_(moving, stable)] = fundamental @ p[np.ix_(moving, stable)]
    b[stable, stable] = 1.0
    steps = np.zeros(size)
    steps[moving] = fundamental.sum(axis=1)
    return b, steps, stable


def _strengths(g: StaticGraph) -> Floats:
    """T[i, j] of a weighted graph: a link j -> i of weight w is the strength w to i from j."""
    return np.asarray(g.to_scipy().toarray(), np.float64).T


def _small_network(directed: bool) -> StaticGraph:
    rng = np.random.default_rng(11 if directed else 2)
    n = 6
    if directed:
        src, dst = np.nonzero(~np.eye(n, dtype=bool))
    else:
        src, dst = np.triu_indices(n, 1)
    return StaticGraph.from_edges(n, src, dst, np.round(rng.uniform(-1, 1, src.size), 2), directed=directed)


@pytest.mark.parametrize(("directed", "threshold", "rate"), [(False, 0.0, 1.0), (False, 0.2, 2.5),
                                                              (True, 0.0, 1.0)])
def test_threshold_units_match_exact_markov_chain(directed: bool, threshold: float, rate: float) -> None:
    """Six units with random strengths between -1 and 1 (symmetric, or different
    in the two directions as in the paper's Monte Carlo runs), random start.
    The probabilities of ending in each stable state and the mean number of
    examinations are computed exactly by enumerating all 64 states, and the
    mean time to stability is that number divided by N W (examinations form a
    Poisson stream of rate N W).  3000 runs; each frequency within 4.5 binomial
    standard deviations, each mean within 4.5 standard errors."""
    g = _small_network(directed)
    b, steps, stable = _exact_chain(_strengths(g), threshold)
    start = np.full(64, 1 / 64)
    absorb = start @ b
    assert absorb.sum() == pytest.approx(1.0) and int(stable.sum()) >= 2  # every run ends; several ends
    n_runs = 3000
    ends = np.zeros(64)
    attempts, times = np.empty(n_runs), np.empty(n_runs)
    # the engine is driven directly (as ``simulate`` does, one realisation per derived seed) to keep
    # the final state of every run without the cost of 3000 result objects
    spec = models.get("PM-120")
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, g, spec.resolve_params(
        {"memories": 0, "start": "random", "threshold": threshold, "attempt_rate": rate}))
    for k, seed in enumerate(derive_seeds(21, n_runs)):
        state = engine.initialise(compiled, InitSpec(), int(seed))
        assert engine.advance(state, StopSpec()) == "absorbed"
        out = engine.scalars(state)
        assert out["stable"] == 1
        ends[int(np.dot(state.codes, 1 << np.arange(6)))] += 1
        attempts[k], times[k] = out["attempts"], out["time_to_stable"]
    one = simulate("PM-120", g, memories=0, start="random", threshold=threshold, attempt_rate=rate,
                   seed=21, realisation=n_runs - 1)
    assert np.array_equal(one.node["final_state"], state.codes) and one.scalars["attempts"] == attempts[-1]
    assert ends[~stable].sum() == 0
    sd = np.sqrt(absorb * (1 - absorb) / n_runs)
    assert np.all(np.abs(ends / n_runs - absorb) <= 4.5 * sd + 1e-12)
    mean_steps = float(start @ steps)
    assert abs(attempts.mean() - mean_steps) < 4.5 * attempts.std(ddof=1) / math.sqrt(n_runs)
    assert abs(times.mean() - mean_steps / (6 * rate)) < 4.5 * times.std(ddof=1) / math.sqrt(n_runs)


def _hebb(stored: NDArray[np.int8]) -> Floats:
    """Eq. 2 written out: T_ij = sum_s (2 V_i^s - 1)(2 V_j^s - 1), T_ii = 0."""
    n = stored.shape[1]
    t = np.zeros((n, n))
    for v in stored:
        for i in range(n):
            for j in range(n):
                if i != j:
                    t[i, j] += (2 * int(v[i]) - 1) * (2 * int(v[j]) - 1)
    return t


def test_stored_states_are_stable_exactly_when_eq_1_says_so() -> None:
    """Storage prescription and update rule against a direct evaluation: for 30
    units and 5, 8 or 12 stored states, T is built here from Eq. 2 with plain
    loops, and a stored state is stable if and only if no unit has input above 0
    while off or below 0 while on (Eq. 1).  A run started at that state must
    make no change in exactly those cases, and the reported energy must be
    Eq. 7.  Both outcomes occur in the sample."""
    n = 30
    g = complete(n)
    seen = set()
    for memories in (5, 8, 12):
        for memory_seed in range(4):
            stored = stored_states(n, memories, memory_seed)
            assert stored.shape == (memories, n) and set(np.unique(stored)) <= {0, 1}
            t = _hebb(stored)
            for k in range(12):
                r = simulate("PM-120", g, memories=memories, memory_seed=memory_seed, seed=5, realisation=k)
                v = stored[r.scalars["reference_memory"]].astype(np.float64)
                x = t @ v
                stable = not np.any(((v == 0) & (x > 0)) | ((v == 1) & (x < 0)))
                assert (r.scalars["changes"] == 0) == stable
                assert r.series["energy"][0] == pytest.approx(-0.5 * v @ t @ v)
                if stable:
                    assert r.scalars["errors"] == 0 and r.scalars["recalled"] == 1
                seen.add(stable)
                final = r.node["final_state"].astype(np.float64)
                x = t @ final
                assert not np.any(((final == 0) & (x > 0)) | ((final == 1) & (x < 0)))  # the end is stable
                assert r.scalars["energy"] == pytest.approx(-0.5 * final @ t @ final)
    assert seen == {True, False}


def test_energy_never_rises_with_symmetric_strengths() -> None:
    """Eqs. 7-8 of the source: with T_ij = T_ji and threshold 0 every change
    lowers E = -1/2 sum T_ij V_i V_j or leaves it unchanged, so a run ends in a
    local minimum.  Checked along runs from random starts with stored states
    (complete network of 60 units, 12 stored states) and with random symmetric
    weights."""
    g = complete(60)
    for k in range(20):
        r = simulate("PM-120", g, memories=12, start="random", seed=9, realisation=k)
        assert r.stop_reason == "absorbed" and np.all(np.diff(r.series["energy"]) <= 1e-9)
        assert r.scalars["changes"] > 0 and r.series["energy"][-1] < r.series["energy"][0]
    rng = np.random.default_rng(5)
    src, dst = np.triu_indices(40, 1)
    weighted = StaticGraph.from_edges(40, src, dst, rng.uniform(-1, 1, src.size))
    for k in range(20):
        r = simulate("PM-120", weighted, memories=0, start="random", seed=9, realisation=k)
        assert r.stop_reason == "absorbed" and np.all(np.diff(r.series["energy"]) <= 1e-9)


def test_recall_of_stored_states_as_in_fig_2() -> None:
    """Numbers the source reports for N = 100 (p. 2556 and Fig. 2), runs started
    at a stored state: 'With n = 5, the assigned memory states are almost always
    stable (and exactly recallable)'; for n = 10 'the experimental number' for
    the probability that a state had no errors 'was 0.6'.

    60 random matrices, 25 runs each.  n = 5: more than 95% recalled exactly.
    n = 10: the share with no errors must lie within 0.05 (the rounding of a
    number printed as 0.6) plus 3 standard errors, the standard error being
    taken over the 60 matrices because runs on one matrix are not independent.
    The paper's own estimate from Eq. 10, exp(-0.91) = 0.40, is also checked as
    a formula; it is a rough estimate and the simulation is not expected to
    match it."""
    g = complete(100)
    share = {}
    for memories in (5, 10):
        per_matrix = np.array([
            ensemble("PM-120", g, memories=memories, memory_seed=m, n=25, seed=m).scalars["recalled"].mean()
            for m in range(60)])
        share[memories] = (float(per_matrix.mean()), float(per_matrix.std(ddof=1) / math.sqrt(per_matrix.size)))
    assert share[5][0] > 0.95
    assert abs(share[10][0] - 0.6) < 0.05 + 3 * share[10][1]
    bit = analytic.hopfield_bit_error_probability(100, 10)
    assert bit == pytest.approx(0.0091, abs=1.5e-4) and math.exp(-100 * bit) == pytest.approx(0.40, abs=0.005)
