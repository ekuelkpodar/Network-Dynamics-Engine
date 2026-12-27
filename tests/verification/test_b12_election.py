"""PM-447, word-of-mouth spreading in proportional elections.

Checked against S. Fortunato and C. Castellano, 'Scaling and universality in
proportional elections', Phys. Rev. Lett. 99 (2007) 138701: the scaling of
Eq. 1 (the distribution of votes depends on vQ/N alone), the mean of vQ/N
equal to 1, and the decreasing part of the lognormal of Eq. 2 at the
source's fitted parameters alpha = 2.45, k_min = 10, r = 0.25.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_wom_election import ELECTION_MU, ELECTION_SIGMA2, election_lognormal_sf
from unde.engines.e6_election import one_list
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-447")


def test_votes_add_up_and_average_one() -> None:
    """Every list stops at exactly N convinced voters, so vQ/N averages 1 per list."""
    rng = np.random.default_rng(0)
    for q, n in ((10, 1000), (25, 40_000), (3, 50)):
        votes, it = one_list(rng, q, n, 2.45, 10, 0.25)
        assert votes.sum() == n and votes.min() >= 1 and it >= 1
    run = simulate(MODEL, None, {"lists": 50}, seed=1)
    assert abs(run.scalars["mean_score"] - 1.0) < 1e-12
    assert abs(ELECTION_SIGMA2 + 2 * ELECTION_MU) < 1e-12
    assert abs(election_lognormal_sf(np.exp(ELECTION_MU)) - 0.5) < 1e-12


def _sf(run: object, xs: tuple[float, ...]) -> np.ndarray:
    x = run.events["rescaled_votes"]  # type: ignore[attr-defined]
    return np.array([np.mean(x > v) for v in xs])


def test_distribution_depends_on_vq_over_n_only() -> None:
    """Fig. 1A: lists with the same v0 = N/Q but different N agree; Fig. 1B: so do lists
    with v0 ten times apart once votes are divided by v0."""
    xs = (0.3, 1.0, 2.0, 4.0)
    a = simulate(MODEL, None, {"candidates": 10, "electorate": 10_000, "lists": 600}, seed=2)
    b = simulate(MODEL, None, {"candidates": 20, "electorate": 20_000, "lists": 300}, seed=3)
    c = simulate(MODEL, None, {"candidates": 15, "electorate": 150_000, "lists": 200}, seed=4)
    sa, sb, sc = _sf(a, xs), _sf(b, xs), _sf(c, xs)
    assert np.max(np.abs(sa - sb)) < 0.04
    assert np.max(np.abs(sa - sc)) < 0.05


def test_decreasing_part_follows_the_lognormal() -> None:
    """Fig. 2: above the list average the model's share of candidates matches the lognormal
    with mu = -0.54, sigma^2 = 1.08; the source calls this part robust."""
    run = simulate(MODEL, None, {"lists": 600}, seed=5)
    xs = (1.0, 2.0, 4.0)
    got = _sf(run, xs)
    want = np.array([election_lognormal_sf(v) for v in xs])
    assert np.max(np.abs(got - want)) < 0.04
    assert 0.25 < run.scalars["share_above_1"] < 0.34
    alt = simulate(MODEL, None, {"lists": 400}, seed=6, variant="all_contacts_new")
    assert np.max(np.abs(_sf(alt, xs) - want)) < 0.04
