"""Verification of PM-528, Chang and Roberts' election of the highest
process on a ring (CACM 22(5), 281-283, 1979)."""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_election import (
    cr_best_passes,
    cr_expected_passes,
    cr_pass_probability,
    cr_worst_passes,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-528")


def _run(n: int, m: int | None = None, seed: int = 0, variant: str | None = None):  # type: ignore[no-untyped-def]
    r = simulate(M, None, {"n": n, "m": n if m is None else m}, seed=seed, variant=variant)
    assert r.stop_reason == "absorbed"
    return r


def test_exactly_the_highest_is_elected() -> None:
    """Proposition: one and only one process, the highest, is elected,
    whoever starts the election (start-up rule: a reached process joins)."""
    for seed in range(30):
        n = 5 + seed
        r = _run(n, m=1 + seed % n, seed=seed)
        assert r.scalars["elected_count"] == 1 and r.scalars["leader_number"] == n
        assert r.node["elected"][r.node["number"].argmax()] == 1
        assert r.scalars["participants"] == n  # the start-up rule involves everyone


def test_best_and_worst_orders() -> None:
    """Increasing clockwise: 2n - 1 passes; decreasing: n (n + 1) / 2, as
    message i is passed i times."""
    for n in (5, 17, 64):
        assert _run(n, variant="increasing").scalars["passes"] == cr_best_passes(n)
        worst = _run(n, variant="decreasing")
        assert worst.scalars["passes"] == cr_worst_passes(n)
        assert np.array_equal(worst.events["message_passes"], worst.events["message_number"])


def test_average_passes_are_n_log_n() -> None:
    """Average case: E(k) = n (1 + 1/2 + ... + 1/n) when all start, so
    O(n log n) rather than LeLann's n^2."""
    for n, reps in ((20, 400), (100, 150)):
        mean = np.mean([_run(n, seed=s).scalars["passes"] for s in range(reps)])
        expected = cr_expected_passes(n)
        assert abs(expected - n * sum(1 / k for k in range(1, n + 1))) < 1e-9
        assert abs(mean - expected) < 0.03 * expected
    assert _run(50, variant="lelann").scalars["passes"] == 50 * 50


def test_message_pass_distribution() -> None:
    """P(i, k): message i is passed exactly k times when its k - 1
    clockwise neighbours are below i and the k-th above it."""
    n, i, reps = 12, 8, 3000
    counts = np.zeros(n)
    for s in range(reps):
        ev = _run(n, seed=1000 + s).events
        counts[int(ev["message_passes"][list(ev["message_number"]).index(i)])] += 1
    for k in range(1, n):
        p = cr_pass_probability(i, k, n)
        assert abs(counts[k] / reps - p) < 4 * np.sqrt(p * (1 - p) / reps) + 1e-3
    assert abs(sum(cr_pass_probability(i, k, n) for k in range(1, n)) - 1) < 1e-12


def test_time_is_linear_in_n() -> None:
    """All starting together: elected after n steps.  A single initiator
    just past the highest: n - 1 steps to reach it, n more to win, 2n - 1."""
    for n in (8, 30, 101):
        assert _run(n, seed=n).scalars["elected_step"] == n
        far = _run(n, m=1, seed=n, variant="single-far-initiator")
        assert far.scalars["elected_step"] == 2 * n - 1 and far.scalars["leader_number"] == n


def test_variants_of_the_concluding_comments() -> None:
    """A process that meets a higher number before sending need not send:
    with only the highest starting, increasing order needs n passes, not
    2n - 1.  Voluntary start-up leaves late processes out and still elects
    the highest participant."""
    from unde.spec import ChangRobertsRule

    n = 40
    spec = M.model_copy(update={"rule": ChangRobertsRule(processes_param="n", initiators_param="m",
                                                          order="increasing", variant="suppress",
                                                          starters="highest")})
    plain = M.model_copy(update={"rule": ChangRobertsRule(processes_param="n", initiators_param="m",
                                                           order="increasing", starters="highest")})
    assert simulate(spec, None, {"n": n, "m": 1}, seed=0).scalars["passes"] == n
    assert simulate(plain, None, {"n": n, "m": 1}, seed=0).scalars["passes"] == 2 * n - 1
    for seed in range(20):
        sup = _run(n, seed=seed, variant="suppress")
        std = _run(n, seed=seed)
        assert sup.scalars["leader_number"] == n and sup.scalars["passes"] <= std.scalars["passes"]
        vol = _run(n, m=3, seed=seed, variant="voluntary")
        assert vol.scalars["participants"] == 3 and vol.scalars["elected_count"] == 1
        starters = vol.events["initiators"]
        assert vol.scalars["leader_number"] == int(vol.node["number"][starters].max())
