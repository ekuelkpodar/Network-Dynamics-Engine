"""Verification of PM-242 Galves–Löcherbach neuron network (spike-chain rule
of engine E5).

Source: Galves, Löcherbach, 'Infinite systems of interacting chains with
memory of variable length - a stochastic model for biological neural nets',
J. Stat. Phys. 151, 896 (2013), read as arXiv:1212.5505v3.  Neuron i spikes at
time t with probability phi(sum_j W_(j->i) sum_(s = L .. t-1) g(t - s) X_s(j)),
L being i's last spike time before t (Eqs. 2.1-2.4), independently of the
others given the past (Eq. 2.3).  Theorem 3 bounds the covariance of successive
inter-spike intervals on a critical directed random graph.
"""

from __future__ import annotations

from math import sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray

from unde import analytic, models, simulate
from unde.engines import engine_for
from unde.engines.e5_activity import SpikeChainEngine
from unde.engines.stepped import SteppedState
from unde.run.config import InitSpec, StopSpec
from unde.substrates import directed_random
from unde.substrates.static import StaticGraph

Floats = NDArray[np.float64]

MODEL = "PM-242"


def _start(graph: StaticGraph, params: dict[str, Any], seed: int) -> tuple[SpikeChainEngine, SteppedState]:
    spec = models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    assert isinstance(engine, SpikeChainEngine)
    return engine, engine.initialise(engine.compile(spec, graph, spec.resolve_params(params)), InitSpec(), seed)


def _pairs(n_pairs: int, weight: float | None = None) -> StaticGraph:
    """Neuron 2k drives neuron 2k + 1, for k = 0 .. n_pairs - 1; nothing else is linked."""
    src = 2 * np.arange(n_pairs)
    w = None if weight is None else np.full(n_pairs, weight)
    return StaticGraph.from_edges(2 * n_pairs, src, src + 1, w, directed=True)


def test_spike_probabilities_match_the_definition_evaluated_from_the_history() -> None:
    """At every step the chance of a spike of every neuron equals Eq. (2.4)
    evaluated from scratch on the recorded spike trains: the double sum over
    presynaptic neurons and over the times since the neuron's own last spike,
    with g(s) = leak^(s-1) and phi(u) = min(1, max(delta, delta + gamma u)).
    Weights of both signs, a directed graph with a loop of two neurons."""
    src = [0, 1, 1, 2, 3, 4, 5, 5, 2]
    dst = [1, 0, 2, 3, 4, 5, 0, 3, 5]
    weights = [1.0, 0.5, -2.0, 1.5, 1.0, -0.7, 2.0, 0.3, 1.0]
    g = StaticGraph.from_edges(6, src, dst, weights, directed=True)
    w = g.to_scipy().toarray()  # w[j, i]: weight of the link from j to i
    assert w[1, 2] == -2.0 and w[2, 1] == 0.0
    steps = 80
    for leak, delta, gamma in ((1.0, 0.15, 0.2), (0.6, 0.3, 0.25), (0.0, 0.2, 0.5)):
        engine, state = _start(g, {"spontaneous": delta, "gain": gamma, "leak": leak}, seed=41)
        x = np.zeros((steps + 1, 6))  # x[s, j] = 1 if j spiked at step s; nobody spikes at step 0
        last = np.zeros(6, np.int64)  # the run starts as if every neuron had just spiked, at step 0
        seen_floor = seen_between = False
        for t in range(1, steps + 1):
            chance = engine.node(state)["chance_of_spike"]
            for i in range(6):
                u = sum(w[j, i] * leak ** (t - s - 1) * x[s, j] for j in range(6) for s in range(last[i], t))
                expected = min(1.0, max(delta, delta + gamma * u))
                assert abs(chance[i] - expected) < 1e-12, (leak, t, i)
                seen_floor |= expected == delta and u < 0
                seen_between |= delta < expected < 1.0
            assert engine.advance(state, StopSpec(max_steps=t)) == "step-limit"
            assert state.codes is not None
            x[t] = state.codes
            last = np.where(state.codes == 1, t, last)
        assert seen_between and (seen_floor or leak == 0.0)
        assert 0 < x.sum() < 6 * steps


def test_isolated_neuron_spikes_independently_at_the_floor_rate() -> None:
    """Without synapses phi is the constant delta: every neuron spikes
    independently at each step with probability delta, so its inter-spike
    intervals are independent and geometric with mean 1 / delta."""
    n, steps, delta = 300, 4_000, 0.25
    g = StaticGraph.from_edges(n, [], [], directed=True)
    r = simulate(MODEL, g, {"spontaneous": delta}, seed=43, max_steps=steps)
    total = n * steps
    assert abs(r.scalars["n_spikes"] / total - delta) < 4 * sqrt(delta * (1 - delta) / total)
    # every step's count of spiking neurons is binomial(n, delta)
    per_step = r.series["spike"][1:]
    assert abs(per_step.var(ddof=1) / (n * delta * (1 - delta)) - 1.0) < 4 * sqrt(2.0 / steps)
    # geometric intervals: mean 1 / delta, variance (1 - delta) / delta^2
    n_intervals = r.scalars["n_spikes"] - n
    var = (1 - delta) / delta**2
    assert abs(r.scalars["mean_interval"] - 1 / delta) < 4 * sqrt(var / n_intervals)
    # successive intervals are independent: the mean over neurons of their covariances is 0
    # within its standard error var / sqrt(number of pairs)
    assert abs(r.scalars["mean_interval_covariance"]) < 4 * var / sqrt(n_intervals - n)


def test_driven_neuron_rate_matches_exact_markov_chain() -> None:
    """A neuron with one presynaptic neuron that has no input of its own: its
    accumulated input is a finite Markov chain, whose stationary distribution
    gives the spiking rate exactly.  The chain is rebuilt here by iterating the
    distribution of (input count) step by step."""
    n_pairs, burn, steps = 600, 300, 2_300
    for delta, gamma, weight in ((0.2, 0.3, None), (0.1, 0.07, None), (0.3, 0.4, 0.5)):
        wt = 1.0 if weight is None else weight
        # distribution over u = number of driver spikes since the neuron's last spike (that step included)
        top = 200
        phi = np.minimum(1.0, delta + gamma * wt * np.arange(top + 1))
        pi = np.zeros(top + 1)
        pi[0] = 1.0
        for _ in range(3_000):
            stay = pi * (1 - phi)  # no spike: u is kept
            new = np.zeros(top + 1)
            new[0] = (pi @ phi) * (1 - delta)  # spike, driver silent
            new[1] = (pi @ phi) * delta  # spike, driver spikes at the same step
            new += stay * (1 - delta)
            new[1:] += stay[:-1] * delta
            pi = new
        exact = float(pi @ phi)
        assert abs(analytic.spike_chain_driven_rate(delta, gamma, wt) - exact) < 1e-10

        engine, state = _start(_pairs(n_pairs, weight), {"spontaneous": delta, "gain": gamma}, seed=47)
        engine.advance(state, StopSpec(max_steps=burn))
        before = engine.node(state)["spikes"].copy()
        engine.advance(state, StopSpec(max_steps=steps))
        spikes = engine.node(state)["spikes"] - before
        drivers, driven = spikes[0::2], spikes[1::2]
        total = n_pairs * (steps - burn)
        assert abs(drivers.sum() / total - delta) < 4 * sqrt(delta * (1 - delta) / total)
        # the driven neuron's spikes are not independent in time: take the error from the spread over pairs
        rates = driven / (steps - burn)
        assert abs(rates.mean() - exact) < 4 * rates.std(ddof=1) / sqrt(n_pairs), (delta, gamma, weight)
        assert exact > delta + 20 * rates.std(ddof=1) / sqrt(n_pairs)  # the drive is clearly visible


def test_inhibition_never_pushes_the_chance_below_the_floor() -> None:
    """Condition (2.6): the spiking probability is at least delta whatever the
    input.  A neuron with only an inhibitory synapse spikes exactly at rate delta."""
    n_pairs, steps, delta = 400, 3_000, 0.2
    engine, state = _start(_pairs(n_pairs, -3.0), {"spontaneous": delta, "gain": 0.5}, seed=53)
    lowest = 1.0
    for t in range(1, 60):
        lowest = min(lowest, float(engine.node(state)["chance_of_spike"].min()))
        engine.advance(state, StopSpec(max_steps=t))
    assert lowest == delta
    assert float(engine.node(state)["potential"].min()) < 0.0
    engine.advance(state, StopSpec(max_steps=steps))
    total = n_pairs * steps
    driven = engine.node(state)["spikes"][1::2]
    assert abs(driven.sum() / total - delta) < 4 * sqrt(delta * (1 - delta) / total)


def test_interval_covariance_within_bound_of_theorem_3() -> None:
    """Theorem 3: with 0/1 weights on a directed random graph of link
    probability (1 + theta / N) / N and a spiking function bounded below by
    delta, |Cov(S3 - S2, S2 - S1)| <= (3 / delta^2) N (1 - delta)^sqrt(N) for
    graphs in a 'good' set.  Here N = 100, theta = 1, delta = 0.6 (bound 0.087)
    and the kernel g = 1; every neuron's measured covariance is within the bound."""
    n, theta, delta, steps = 100, 1.0, 0.6, 60_000
    bound = analytic.spike_interval_covariance_bound(n, delta)
    assert abs(bound - 3 / 0.36 * 100 * 0.4**10) < 1e-12 and 0.08 < bound < 0.09
    p_link = (1 + theta / n) / n
    g = directed_random(n, p_link * (n - 1), seed=59)
    assert g.directed and g.weights is None
    assert abs(g.n_edges - n * (n - 1) * p_link) < 4 * sqrt(n * (n - 1) * p_link)
    r = simulate(MODEL, g, {"spontaneous": delta, "gain": 0.4}, seed=61, max_steps=steps)
    cov = r.node["interval_covariance"]
    assert np.all(np.isfinite(cov))
    # the measurement error of one neuron's covariance is about Var(interval) / sqrt(pairs),
    # here below (0.4 / 0.36) / sqrt(0.6 * 60000) = 0.006, far inside the bound
    assert float(np.abs(cov).max()) < bound
    # neurons with input spike more often than delta, so the bound is tested on interacting neurons
    rate = r.node["rate"]
    has_input = g.in_degree > 0
    assert has_input.sum() > 40 and rate[has_input].mean() > delta + 0.05
