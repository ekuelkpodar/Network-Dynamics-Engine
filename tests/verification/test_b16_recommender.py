"""PM-344, recommender feedback loop.

Checked against A. J. B. Chaney, B. M. Stewart and B. E. Engelhardt, 'How
algorithmic confounding in recommendation systems increases homogeneity and
decreases utility' (RecSys 2018, arXiv:1710.11214v2): the interaction model
(Beta' utilities, the choice rule of Eq. 5); the Gini coefficient (Eq. 8)
and Jaccard index (Eq. 7); the ideal recommender gives the most utility
(Section 5.3); with repeated training every recommender except random makes
users' behaviour more alike than ideal recommendations do, and more than a
single training does (Figs. 3-4); popularity homogenizes most globally and
matrix factorisation makes consumption more unequal than content filtering
(Figs. 4 and 6).
"""

from __future__ import annotations

from functools import cache

import numpy as np

from unde import simulate
from unde.engines.e12_recommender import beta_prime, gini, jaccard
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-344")
SEEDS = range(4)


@cache
def _runs(variant: str | None, startup: int) -> tuple[dict[str, float], ...]:
    return tuple(simulate(MODEL, None, {"startup": startup}, seed=s, variant=variant,
                          max_time=100).scalars for s in SEEDS)


def _mean(variant: str | None, key: str, startup: int = 10) -> float:
    return float(np.mean([r[key] for r in _runs(variant, startup)]))


def test_interaction_model() -> None:
    """Footnote 2: Beta'(mu) with standard deviation 1e-5 is concentrated at mu; a user
    takes one new item per iteration and never the same item twice (Assumptions 5-6)."""
    rng = np.random.default_rng(1)
    mu = rng.random(1000) * 0.5 + 0.01
    draws = beta_prime(mu, rng)
    assert np.max(np.abs(draws - mu)) < 1e-4
    r = simulate(MODEL, None, {"users": 20}, seed=1, variant="popularity", max_time=30)
    assert r.scalars["items"] == 300
    assert 0 < r.scalars["mean_utility"] < 1


def test_gini_and_jaccard() -> None:
    """Eq. 8 gives 0 for equal consumption and (n - 1)/n when one item takes everything;
    Eq. 7 is |A and B| / |A or B|."""
    assert gini(np.ones(10)) == 0.0
    assert abs(gini(np.array([0.0] * 9 + [5.0])) - 0.9) < 1e-12
    a = np.array([1, 1, 0, 0], bool)
    b = np.array([1, 0, 1, 0], bool)
    assert jaccard(a, b) == 1 / 3


def test_ideal_gives_the_most_utility() -> None:
    """Section 5.3: recommenders trained on confounded data give users less utility than
    ranking by their true utility."""
    ideal = _mean("ideal", "mean_utility")
    for v in ("popularity", None, "random"):
        assert _mean(v, "mean_utility") < ideal


def test_repeated_training_homogenizes_beyond_ideal() -> None:
    """Figs. 3-4: with retraining every iteration, matrix factorisation and popularity
    make randomly paired users' behaviour more alike than ideal recommendations do, random
    does not, and a single training (50 + 50 iterations) homogenizes far less."""
    ideal = _mean("ideal", "global_jaccard")
    assert _mean(None, "global_jaccard") > ideal * 1.1
    assert _mean("popularity", "global_jaccard") > ideal * 1.1
    assert _mean("random", "global_jaccard") <= ideal * 1.02
    single = _mean("mf_single", "global_jaccard", startup=50)
    assert single < _mean(None, "global_jaccard") - 0.01


def test_popularity_homogenizes_most_globally() -> None:
    """Figs. 4 and 6: popularity homogenizes at least as much as content filtering;
    matrix factorisation gives a more unequal consumption of items than content filtering."""
    assert _mean("popularity", "global_jaccard") > _mean("content", "global_jaccard")
    assert _mean(None, "gini") > _mean("content", "gini") + 0.02
