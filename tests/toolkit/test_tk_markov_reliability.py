"""B1 finite Markov chains and B2 reliability."""

import numpy as np
import pytest

from unde.toolkit import markov
from unde.toolkit import reliability as rel
from unde.toolkit.result import rng


@pytest.mark.parametrize("bad", [
    [[0.5, 0.4], [0.0, 1.0]],        # row sums to 0.9
    [[1.2, -0.2], [0.0, 1.0]],       # negative entry
    [[np.nan, 1.0], [0.0, 1.0]],     # missing
    [[1.0, 0.0]],                    # not square
])
def test_invalid_stochastic_rows_are_rejected(bad):
    with pytest.raises(ValueError):
        markov.MarkovChain.from_matrix(bad)


@pytest.mark.parametrize("N,i", [(10, 4), (7, 1), (20, 13)])
def test_fair_ruin_probability_and_duration(N, i):
    c = markov.gamblers_ruin(N, 0.5)
    h = c.hitting_probability([N], avoid=[0])
    assert h[i] == pytest.approx(i / N, abs=1e-12)
    k = c.expected_hitting_time([0, N])
    assert k[i] == pytest.approx(i * (N - i), abs=1e-9)


def test_biased_ruin_n10_i4_p04():
    c = markov.gamblers_ruin(10, 0.4)
    r = 0.6 / 0.4
    assert c.hitting_probability([10], avoid=[0])[4] == pytest.approx((1 - r ** 4) / (1 - r ** 10), abs=1e-12)
    assert sorted(c.absorbing()) == [0, 10]


def test_unreachable_target_gives_zero_probability_and_infinite_time():
    c = markov.MarkovChain.from_matrix([[1, 0, 0], [0, 0.5, 0.5], [0, 0.5, 0.5]])
    assert c.hitting_probability([0])[1] == 0.0
    assert np.isinf(c.expected_hitting_time([0])[1])
    assert c.closed_classes() == [[0], [1, 2]]


def test_periodic_chain_and_stationary_distribution():
    flip = markov.MarkovChain.from_matrix([[0, 1], [1, 0]])
    assert flip.period(0) == 2
    assert flip.stationary() == pytest.approx([0.5, 0.5])
    rep = markov.machine_repair(3, 0.1, 0.6)
    pi = rep.stationary()
    assert pi.sum() == pytest.approx(1.0) and np.allclose(pi @ rep.P, pi)
    assert rep.period(0) == 1


def test_simulated_taxi_frequencies_match_stationary():
    taxi = markov.taxi_zones([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4]], ["A", "B", "C"])
    path = taxi.simulate(0, 60000, rng(0, 182))
    freq = np.bincount(path[1000:], minlength=3) / len(path[1000:])
    assert freq == pytest.approx(taxi.stationary(), abs=0.015)


def test_series_and_parallel_formulas():
    a, b = rel.component("a"), rel.component("b")
    p = {"a": 0.9, "b": 0.8}
    assert rel.exact_reliability(rel.series(a, b), p) == pytest.approx(0.72)
    assert rel.exact_reliability(rel.parallel(a, b), p) == pytest.approx(0.98)


def test_shared_gate_is_one_variable():
    a, b, g = rel.component("a"), rel.component("b"), rel.component("inverter")
    st = rel.parallel(rel.series(a, g), rel.series(b, g))
    p = {"a": 0.9, "b": 0.8, "inverter": 0.95}
    assert st.components == ("a", "inverter", "b")
    assert rel.exact_reliability(st, p) == pytest.approx(0.931)
    # treating the gate as two independent copies would give a different, wrong number
    naive = 1 - (1 - 0.9 * 0.95) * (1 - 0.8 * 0.95)
    assert abs(naive - 0.931) > 0.02


def test_shared_gate_lifetime_sampled_once_per_run():
    a, b, g = rel.component("a"), rel.component("b"), rel.component("gate")
    st = rel.parallel(rel.series(a, g), rel.series(b, g))
    life = rel.lifetime_mc(st, {"a": rel.exponential(1.0), "b": rel.exponential(1.0), "gate": rel.exponential(0.5)},
                           40000, rng(0, 158))
    t = 0.7
    s = lambda rate: np.exp(-rate * t)  # noqa: E731
    exact = s(0.5) * (1 - (1 - s(1.0)) ** 2)
    assert np.mean(life > t) == pytest.approx(exact, abs=0.01)


def test_circular_system_wrap_around_failure():
    names = [f"v{i}" for i in range(6)]
    ring = rel.consecutive_ring(names, 3)
    up = dict.fromkeys(names, True)
    assert ring(up)
    assert not ring(dict(up, v5=False, v0=False, v1=False))   # wraps around the end
    assert ring(dict(up, v0=False, v2=False, v4=False))       # three failures, none adjacent
    cuts = rel.failure_patterns(ring)
    assert len(cuts) == 6 and all(len(c) == 3 for c in cuts)
    q = 0.2
    p = dict.fromkeys(names, 1 - q)
    # independent check by brute force over all 2^6 states of the ring
    import itertools
    tot = 0.0
    for bits in itertools.product([0, 1], repeat=6):
        down = [1 - x for x in bits]
        fail = any(all(down[(i + j) % 6] for j in range(3)) for i in range(6))
        if not fail:
            tot += np.prod([1 - q if x else q for x in bits])
    assert rel.exact_reliability(ring, p) == pytest.approx(tot)
