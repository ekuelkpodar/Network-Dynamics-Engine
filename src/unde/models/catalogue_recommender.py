"""Specification of the recommendation feedback loop (PM-344, engine E12; registry
batch B16).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, RecommenderLoopRule, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b16_recommender.py::"
_R = wiring("users", "new", "dimensions", "startup", "known", "exponent")

RECOMMENDER = ModelSpec(
    id="PM-344", name="Recommender feedback loop", engine="E12",
    summary="A platform recommends items, people mostly pick from near the top of the list, "
            "and the platform then learns from those picks as if they showed pure taste. "
            "Retrained this way again and again, recommenders steer people towards the same "
            "items: behaviour grows more alike than their real tastes would make it, "
            "without making anyone better off.",
    rule=RecommenderLoopRule(**_R),
    variants={
        **{name: RecommenderLoopRule(**_R, recommender=name)
           for name in ("popularity", "content", "social", "random", "ideal")},
        "mf_single": RecommenderLoopRule(**_R, schedule="single"),
    },
    substrates=("none",),
    params=(
        p("users", "|U|", "number of users", 100.0, "100, the source's Section 5.1",
          origin="source", lower=2.0, upper=10000.0),
        p("new", "m", "items arriving each iteration", 10.0,
          "ten, the source's Section 5.1", origin="source", lower=2.0, upper=10000.0),
        p("dimensions", "K", "dimensions of preferences and attributes", 20.0,
          "20, the source's Section 5.1", origin="source", lower=2.0, upper=1000.0),
        p("startup", "T0", "iterations of newest-first lists before training", 10.0,
          "ten, the source's repeated-training paradigm (50 for single training)",
          origin="source", lower=0.0, upper=1e6),
        p("known", "mu_eta", "mean share of the utility known to the user", 0.98,
          "0.98, the source's footnote 3", origin="source", lower=1e-6, upper=1.0),
        p("exponent", "f", "exponent of the rank effect f(n) = n^-exponent", 0.8,
          "0.8, the source's footnote 4", origin="source", lower=0.0, upper=10.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/3240323.3240370",
        implemented_from="A. J. B. Chaney, B. M. Stewart and B. E. Engelhardt, 'How "
                         "algorithmic confounding in recommendation systems increases "
                         "homogeneity and decreases utility', RecSys 2018 "
                         "(arXiv:1710.11214v2)",
        url="https://arxiv.org/abs/1710.11214",
        read="full",
        locations="Section 4 (Definitions 1-2, Assumptions 1-7), Section 5 (5.1-5.4, "
                  "Eqs. 7-8, Figs. 3-6), Appendix A",
        substitute=False,
        notes="Built from the arXiv v2 text (posted after the conference, carrying the "
              "RecSys notice), with the owner's approval (2026-12-29); the ACM PDF answers "
              "403. Several details are not stated and are chosen here: the content "
              "threshold, the matrix factorisation's regularisation and sweeps, binary "
              "social weights, the interleaving, and pairing users by true preferences. "
              "Runs are 100 iterations by default (the text also mentions 1,000 intervals). "
              "See REGISTRY_ISSUES 41.B.5.",
    ),
    verification=(
        _T + "test_interaction_model",
        _T + "test_gini_and_jaccard",
        _T + "test_ideal_gives_the_most_utility",
        _T + "test_repeated_training_homogenizes_beyond_ideal",
        _T + "test_popularity_homogenizes_most_globally",
    ),
)

RECOMMENDER_SPECS = (RECOMMENDER,)
