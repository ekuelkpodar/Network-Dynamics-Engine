"""Verification of greedy navigation in a small world (PM-158).

Source: Kleinberg, 'Navigation in a small world', Nature 406, 845 (2000).

Independent checks: the rule worked out exactly on small lattices (going
through every possible long-range contact of every node, in
``unde.analytic.greedy_delivery_time_exact``, which shares no code with the
engine), the distribution of the contacts against r^-alpha computed by hand,
and the source's own results: the simulation of its Fig. 1c and the lower
bound exponents of its Fig. 1b.

Fig. 1c (20,000 x 20,000 toroidal lattice, 1,000 runs per point, ln T against
alpha) was read off the page image; the reading is good to about 0.03.  It is
reproduced in shape and at its minimum, not point by point.  Read from the
figure / measured here (ln of the mean of 4,000 runs, standard error 0.006):

    alpha    0     0.5   1.0   1.5   1.8   2.0   2.1   2.2   2.3   2.4   2.5
    figure   6.44  6.06  5.61  5.06  4.93  5.08  5.33  5.58  5.97  6.42  6.85
    here     6.63  6.23  5.75  5.17  4.97  5.07  5.25  5.50  5.83  6.22  6.63

The points at alpha <= 1.5 are 0.11 to 0.19 higher here and those at
alpha >= 2.1 are 0.08 to 0.22 lower.  The source gives no detail of its
simulation beyond the caption.  The test asserts what is reproduced (where
the minimum is, and the values at 1.8 and 2.0) and does not assert the other
points; see docs/REGISTRY_ISSUES.md 19.F.1.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines.e10_navigation import (
    axis_counts,
    delivery_times,
    draw_contact,
    lattice_distance,
    radial_cdf,
)
from unde.engines.rng import derive_seeds, seed_state

MODEL = "PM-158"


def _distances(shape: tuple[int, int], periodic: bool) -> np.ndarray:
    """All lattice distances, written out with loops."""
    s0, s1 = shape
    n = s0 * s1
    out = np.zeros((n, n), np.int64)
    for u in range(n):
        for v in range(n):
            dx, dy = abs(u % s0 - v % s0), abs(u // s0 - v // s0)
            if periodic:
                dx, dy = min(dx, s0 - dx), min(dy, s1 - dy)
            out[u, v] = dx + dy
    return out


@pytest.mark.parametrize("periodic", [True, False])
def test_without_contacts_the_message_takes_the_lattice_distance(periodic: bool) -> None:
    shape = (9, 6)
    g = unde.graphs.lattice(list(shape), periodic=periodic)
    dist = _distances(shape, periodic)
    out = unde.ensemble(MODEL, g, params={"q": 0}, n=300, seed=2)
    source, target = out.scalars["source"].astype(int), out.scalars["target"].astype(int)
    assert np.all(source != target)
    assert np.array_equal(out.scalars["steps"], dist[source, target])
    assert np.array_equal(out.scalars["start_distance"], dist[source, target])
    assert np.all(out.scalars["long_range_steps"] == 0) and np.all(out.scalars["delivered"] == 1)
    # sources and targets are uniform: every node is drawn about equally often
    assert len(set(source)) > 45 and len(set(target)) > 45


@pytest.mark.parametrize(("shape", "periodic", "alpha"), [
    ((6, 4), True, 0.0), ((5, 7), True, 2.0), ((6, 5), False, 1.0), ((4, 4), False, 3.5)])
def test_contacts_follow_the_inverse_power_of_distance(shape: tuple[int, int], periodic: bool,
                                                       alpha: float) -> None:
    """Node v is the contact of u with probability r^-alpha / (sum over all v' != u)."""
    dist = _distances(shape, periodic)
    n = dist.shape[0]
    cdf = radial_cdf(shape, periodic, alpha)
    m0, m1 = axis_counts(shape[0], periodic), axis_counts(shape[1], periodic)
    rng = seed_state(np.uint64(11))
    draws = 60_000
    for u in (0, n // 2 + 1, n - 1):  # a corner, an inner node, the opposite corner
        weight = np.array([float(dist[u, v]) ** -alpha if v != u else 0.0 for v in range(n)])
        expected = weight / weight.sum()
        seen = np.zeros(n)
        for _ in range(draws):
            v = int(draw_contact(u, shape[0], shape[1], periodic, cdf, m0, m1, rng))
            assert int(lattice_distance(u, v, shape[0], shape[1], periodic)) == dist[u, v] > 0
            seen[v] += 1
        # chi-square over the n - 1 possible contacts: mean n - 2, standard deviation sqrt(2 (n - 2))
        keep = expected > 0
        chi2 = float((((seen - draws * expected) ** 2)[keep] / (draws * expected[keep])).sum())
        dof = int(keep.sum()) - 1
        assert chi2 < dof + 5.0 * np.sqrt(2.0 * dof), (u, chi2, dof)


@pytest.mark.parametrize(("shape", "periodic", "alpha", "q"), [
    ((5, 4), True, 1.0, 1), ((4, 4), False, 0.0, 1), ((4, 3), True, 2.0, 2), ((6, 3), False, 2.0, 1)])
def test_expected_delivery_time_matches_the_exact_value(shape: tuple[int, int], periodic: bool,
                                                        alpha: float, q: int) -> None:
    """The mean number of steps between two given nodes against the exact
    expectation, for the two pairs that are furthest apart."""
    exact = an.greedy_delivery_time_exact(shape, periodic, alpha, q)
    dist = _distances(shape, periodic)
    assert np.all(exact <= dist + 1e-12) and np.all(exact[dist > 0] >= 1.0)
    g = unde.graphs.lattice(list(shape), periodic=periodic)
    far = np.argwhere(dist == dist.max())
    runs = 20_000
    for source, target in (far[0], far[-1]):
        out = unde.ensemble(MODEL, g, params={"alpha": alpha, "q": q}, n=runs, seed=5,
                            initial={"mode": "nodes", "nodes": [int(source), int(target)]})
        steps = out.scalars["steps"].astype(float)
        assert exact[source, target] < dist.max() - 0.2  # the contacts matter in this case
        assert abs(steps.mean() - exact[source, target]) < 4.0 * steps.std() / np.sqrt(runs)


def test_random_pairs_match_the_exact_mean_delivery_time() -> None:
    """The function used for the large lattices of the source, on a lattice
    small enough for the exact answer: mean over all ordered pairs."""
    for shape, periodic, alpha in (((6, 5), True, 1.5), ((5, 5), False, 0.5)):
        exact = an.greedy_delivery_time_exact(shape, periodic, alpha, 1)
        n = exact.shape[0]
        mean = float(exact.sum() / (n * (n - 1)))
        times = delivery_times(shape, periodic, alpha, 1, derive_seeds(3, 200_000)).astype(float)
        assert abs(times.mean() - mean) < 4.0 * times.std() / np.sqrt(times.size)


def test_one_run_is_a_greedy_path() -> None:
    shape = (40, 30)
    g = unde.graphs.lattice(list(shape), periodic=True)
    dist = _distances(shape, True)
    for seed in range(5):
        run = unde.simulate(MODEL, g, params={"alpha": 1.0}, seed=seed)
        s = run.scalars
        assert run.stop_reason == "absorbed" and s["delivered"] == 1 and s["distance_left"] == 0
        visit = run.node["visit_step"]
        path = np.argsort(np.where(visit >= 0, visit, 10**9))[: s["steps"] + 1]
        assert path[0] == s["source"] and path[-1] == s["target"]
        assert np.array_equal(visit[path], np.arange(s["steps"] + 1))
        d = dist[path, s["target"]]
        assert np.array_equal(d, run.series["lattice distance to the target"])
        assert np.all(np.diff(d) <= -1)  # every step leads closer
        long_steps = 0
        for a, b in pairwise(path):
            contact = run.node["first_contact"][a]
            assert contact >= 0 and contact != a
            # the holder took the best of its four lattice neighbours and its contact
            options = [v for v in range(dist.shape[0]) if dist[a, v] == 1] + [int(contact)]
            assert dist[b, s["target"]] == min(dist[v, s["target"]] for v in options)
            long_steps += int(dist[a, b] > 1)
        assert long_steps <= s["long_range_steps"] <= s["steps"]
        assert s["steps"] <= s["start_distance"] == dist[s["source"], s["target"]]


def test_delivery_is_fastest_near_exponent_two_as_in_figure_1c() -> None:
    """The source's simulation: 20,000 x 20,000 toroidal lattice, one
    long-range contact per node (see the module docstring for the values that
    are and are not reproduced)."""
    figure = {1.5: 5.06, 1.8: 4.93, 2.0: 5.08, 2.3: 5.97}
    log_mean, error = {}, {}
    for alpha in (0.0, 1.0, 1.5, 1.8, 2.0, 2.3, 2.5):
        times = delivery_times((20_000, 20_000), True, alpha, 1,
                               derive_seeds(int(10 * alpha) + 1, 4000)).astype(float)
        log_mean[alpha] = float(np.log(times.mean()))
        error[alpha] = float(times.std() / np.sqrt(times.size) / times.mean())
    assert max(error.values()) < 0.01
    # the delivery time falls up to alpha = 1.8, is lowest there or at 2, and rises steeply beyond
    assert log_mean[0.0] > log_mean[1.0] > log_mean[1.5] > log_mean[1.8]
    assert log_mean[1.8] < log_mean[2.0] < log_mean[2.3] < log_mean[2.5]
    # at the minimum and at alpha = 2 the values are those of the figure, within the reading error
    # (0.03), the error of the source's 1,000 runs (0.02) and ours (0.006)
    assert abs(log_mean[1.8] - figure[1.8]) < 0.06
    assert abs(log_mean[2.0] - figure[2.0]) < 0.06
    # delivery at alpha = 2 takes about 160 steps where the lattice alone would need 10,000
    assert 140 < np.exp(log_mean[2.0]) < 180


def test_growth_with_lattice_size_respects_the_bounds_of_figure_1b() -> None:
    """T >= c n^b with b = (2 - alpha)/3 below 2 and (alpha - 2)/(alpha - 1)
    above; at alpha = 2 the greedy rule needs a time proportional to
    (log n)^2."""
    assert an.greedy_lower_bound_exponent(0.0) == pytest.approx(2 / 3)
    assert an.greedy_lower_bound_exponent(2.0) == 0.0
    assert an.greedy_lower_bound_exponent(3.0) == pytest.approx(0.5)
    sizes = (4000, 16_000, 64_000)

    def mean_times(alpha: float) -> list[tuple[float, float]]:
        out = []
        for n in sizes:
            t = delivery_times((n, n), True, alpha, 1, derive_seeds(7, 2000)).astype(float)
            out.append((float(t.mean()), float(t.std() / np.sqrt(t.size))))
        return out

    for alpha in (0.0, 1.0, 3.0):
        (t1, e1), _, (t3, e3) = mean_times(alpha)
        growth = np.log(t3 / t1) / np.log(sizes[2] / sizes[0])
        spread = 4.0 * np.hypot(e1 / t1, e3 / t3) / np.log(sizes[2] / sizes[0])
        assert growth > an.greedy_lower_bound_exponent(alpha) - spread, (alpha, growth)
        if alpha == 0.0:
            # with uniformly random contacts the greedy rule attains the bound's exponent 2/3
            assert abs(growth - 2 / 3) < 0.02 + spread
    # alpha = 2: the time grows more slowly than any power seen above, in step with (log n)^2
    times = [t for t, _ in mean_times(2.0)]
    ratio = [t / np.log(n) ** 2 for t, n in zip(times, sizes, strict=True)]
    assert max(ratio) / min(ratio) < 1.15
    assert np.log(times[2] / times[0]) / np.log(16) < 0.3
