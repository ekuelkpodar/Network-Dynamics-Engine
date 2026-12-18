"""Verification of PM-405 Deferred acceptance (deferred-acceptance rule of
engine E1).

Source: D. Gale, L. S. Shapley, 'College admissions and the stability of
marriage', Amer. Math. Monthly 69, 9-15 (1962).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_matching import (
    GS_EXAMPLE_1,
    gs_blocking_pairs,
    gs_example,
    gs_stable_marriages,
    gs_stage_bound,
)


def test_example_1_men_and_women_optimal_marriages() -> None:
    """Example 1: three stable marriages exist; with the men proposing each
    man gets his first choice (a-A, b-B, g-C), with the women proposing each
    woman gets hers (a-C, b-A, g-B)."""
    men = simulate("PM-405", None, variant="example-1")
    assert men.stop_reason == "absorbed"
    assert men.node["college"].tolist() == [0, 1, 2] and men.node["rank"].tolist() == [1, 1, 1]
    women = simulate("PM-405", None, variant="example-1-women-propose")
    assert women.node["college"].tolist() == [2, 0, 1]
    assert women.scalars["mean_college_rank"] == 1.0
    assert len(gs_stable_marriages(*gs_example(GS_EXAMPLE_1))) == 3


def test_the_ten_iteration_example_takes_ten_stages() -> None:
    """Section 3: the four-couple example 'requires ten iterations', which is
    the bound n^2 - 2n + 2 for n = 4; random problems stay within it."""
    r = simulate("PM-405", None, variant="ten-stage-example")
    assert r.scalars["stages"] == 10 == gs_stage_bound(4)
    assert r.scalars["blocking_pairs"] == 0
    for n in (3, 5, 8):
        for s in range(30):
            sc = simulate("PM-405", None, seed=s, n=n, m=n).scalars
            assert sc["stages"] <= gs_stage_bound(n) and sc["assigned"] == n


def test_assignments_are_stable_with_quotas_and_unequal_numbers() -> None:
    """Theorem 1 and Section 4: the procedure ends with a stable assignment,
    with quotas, with more applicants than places (some are rejected by
    every college) and with fewer (some places stay empty), from either
    side."""
    for n, m, q in ((50, 50, 1), (40, 60, 1), (60, 40, 1), (100, 10, 7), (50, 10, 6)):
        for variant in (None, "colleges-propose"):
            for s in range(3):
                sc = simulate("PM-405", None, seed=s, variant=variant, n=n, m=m, q=q).scalars
                assert sc["blocking_pairs"] == 0
                assert sc["assigned"] == min(n, m * q)


def test_proposers_get_their_best_stable_partner() -> None:
    """Theorem 2 (and its inverted form): checked against every stable
    marriage found by enumeration, the proposing side gets its best stable
    partner and the other side its worst."""
    for s in range(40):
        men = simulate("PM-405", None, seed=s, n=6, m=6)
        women = simulate("PM-405", None, seed=s, n=6, m=6, variant="colleges-propose")
        a_rank, c_rank = men.events["applicant_rank"], men.events["college_rank"]
        assert np.array_equal(a_rank, women.events["applicant_rank"])
        stable = gs_stable_marriages(a_rank, c_rank)
        assert tuple(men.node["college"]) in stable and tuple(women.node["college"]) in stable
        for i in range(6):
            best = min(a_rank[i, p[i]] for p in stable)
            worst = max(a_rank[i, p[i]] for p in stable)
            assert a_rank[i, men.node["college"][i]] == best
            assert a_rank[i, women.node["college"][i]] == worst
        assert gs_blocking_pairs(a_rank, c_rank, men.node["college"], 1) == 0
