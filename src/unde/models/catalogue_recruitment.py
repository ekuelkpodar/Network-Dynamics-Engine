"""Specification of the recursive-incentive recruitment model of batch B12 (PM-416,
engine E6). Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, RecursiveIncentiveRule, SourceRef
from ._b12 import p, wiring

_T = "tests/verification/test_b12_recruitment.py::"
_R = wiring("roots", "branching", "exponent", "max_recruits", "tasks", "reward")

RECRUITMENT = ModelSpec(
    id="PM-416", name="Recursive-incentive recruitment", engine="E6",
    summary="The strategy that won DARPA's 2009 red-balloon challenge: whoever finds a "
            "balloon gets half its prize, the person who recruited them a quarter, their "
            "recruiter an eighth, and so on up the chain. Everyone gains from recruiting "
            "friends, so the search spreads down referral trees, and the payout can never "
            "exceed the prize. Recruitment with the branching seen in the challenge grows "
            "a forest of a few thousand people in mostly small trees and a few large ones.",
    rule=RecursiveIncentiveRule(**_R),
    substrates=("none",),
    params=(
        p("roots", "|I|", "people who hear of the task directly", 845.0,
          "845, the number of trees the source counts apart from the team's own root",
          origin="source", lower=1.0, upper=1e7),
        p("branching", "m", "mean number of people each recruit brings in", 0.8,
          "0.80, the source's average branching factor with single-node trees included",
          origin="source", upper=100.0),
        p("exponent", "a", "tail exponent of the recruiters' law, P(K >= k) ~ k^-a", 1.69,
          "1.69, the source's fit to the branching factor (Fig. 3c)", origin="source",
          lower=1.0 + 1e-9, upper=10.0),
        p("max_recruits", "n_max", "most people recruited before the forest stops", 1e6,
          "a million, far above what a subcritical forest reaches", lower=1.0, upper=1e8),
        p("tasks", "|Psi|", "balloons to find", 10.0, "ten, as in the challenge",
          origin="source", lower=1.0, upper=1e5),
        p("reward", "v", "prize per balloon", 4000.0, "$4,000, as in the challenge",
          origin="source", lower=0.0, upper=1e12),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1126/science.1205869",
        implemented_from="G. Pickard, W. Pan, I. Rahwan, M. Cebrian, R. Crane, A. Madan and "
                         "A. Pentland, 'Time-critical social mobilization', Science 334 "
                         "(2011) 509-512",
        url="https://arxiv.org/abs/1008.3172v1",
        read="full",
        locations="Section 2 (Eqs. 1-2, Fig. 1) for the mechanism, Section 3 for "
                  "false-name attacks and incentives, Section 4 (Fig. 3) for the "
                  "recruitment data, Appendix A for Proposition 1, the recruitment game, "
                  "Theorem 1 and Corollary 1",
        substitute=False,
        notes="Built from arXiv 1008.3172v1 ('Time critical social mobilization: the DARPA "
              "Network Challenge winning strategy', August 2010), an earlier preprint of the "
              "Science paper; Ekue approved this source on 2026-12-26. The source has no "
              "growth model for the recruitment trees; here recruitment is a branching "
              "process whose offspring law is the source's power-law fit to the branching "
              "factor, scaled to its mean of 0.80, and balloons are found by a random "
              "recruit (the source's second assumption). With that, the data's other "
              "figures come out: about 3,800-4,400 recruits against almost 4,400, branching "
              "0.91 against 0.93 without single-node trees, attrition 55% against 56%, "
              "largest tree ~650 against 602, deepest ~17 against 14. The tree-size "
              "exponent (-1.96) and timing data (Fig. 4) are not reproduced or checked.",
    ),
    analytic=("chain_payout", "false_name_reward", "recruit_payoff", "prefers_recruiting"),
    verification=(
        _T + "test_figure_1_payments",
        _T + "test_never_in_deficit",
        _T + "test_false_names_and_the_recruitment_game",
        _T + "test_branching_at_the_data_reproduces_the_forest",
    ),
)

RECRUITMENT_SPECS = (RECRUITMENT,)
