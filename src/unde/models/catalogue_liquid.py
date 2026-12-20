"""Specification of liquid democracy of batch B11 (PM-540, engine E10).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import LiquidDemocracyRule, ModelSpec, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_liquid.py::"
_R = wiring("low", "high", "degree", "alpha", "cap", "min_voters", "max_voters", "steps",
            "trials")

LIQUID = ModelSpec(
    id="PM-540", name="Liquid democracy", engine="E10",
    summary="Voters decide a yes-or-no question that has a right answer. Each voter can vote "
            "or hand the vote to an acquaintance she knows to be better informed, who may "
            "pass it on again. Handing votes up should help, yet if everyone does so on their "
            "own the votes can pile up on a few people, and the crowd's independent errors no "
            "longer cancel out. A central rule that caps how many votes anyone can collect "
            "keeps the benefit without the risk.",
    rule=LiquidDemocracyRule(**_R),
    variants={"star": LiquidDemocracyRule(**_R, network="star")},
    substrates=("none",),
    params=(
        p("low", "beta", "lowest competence (chance of voting correctly)", 0.3,
          "0.3, competences bounded away from 0 and 1 as Theorem 2 assumes, centred on a "
          "coin flip so that direct voting is no better than chance", upper=1.0),
        p("high", "1 - beta", "highest competence", 0.7,
          "0.7, symmetric with the lowest", upper=1.0),
        p("degree", "d", "number of other voters each voter knows (random network)", 4.0,
          "four, a sparse acquaintance network; the source fixes none", lower=1.0,
          upper=1e5),
        p("alpha", "alpha", "competence margin needed to approve someone", 0.1,
          "0.1, the value of the source's Example 1", origin="source", lower=1e-9,
          upper=1.0),
        p("cap", "C", "most votes GreedyCap lets one voter carry, her own included", 3.0,
          "three; Theorem 2 lets the cap grow slower than sqrt(log n), which is below three "
          "for any electorate simulated here", lower=1.0, upper=1e6),
        p("min_voters", "n_min", "smallest electorate", 11.0, "eleven", lower=2.0,
          upper=1e6),
        p("max_voters", "n_max", "largest electorate", 2001.0,
          "about two thousand, where every mechanism has settled", lower=2.0, upper=1e6),
        p("steps", "steps", "number of electorate sizes, spaced on a log scale", 9.0, "nine",
          lower=1.0, upper=1000.0),
        p("trials", "trials", "random networks at each size", 20.0, "twenty", lower=1.0,
          upper=1e5),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1613/jair.1.12261",
        implemented_from="A. Kahng, S. Mackenzie and A. D. Procaccia, 'Liquid democracy: an "
                         "algorithmic perspective', J. Artif. Intell. Res. 70 (2021) "
                         "1223-1252",
        url="https://doi.org/10.1613/jair.1.12261",
        read="full",
        locations="Section 3 for the model (approval with margin alpha, delegation "
                  "mechanisms, local mechanisms, the PG and DNH axioms), Section 4 for "
                  "Example 1 and Theorem 1, Section 5 for GreedyCap (Algorithm 1), Example "
                  "2 and Theorem 2",
        substitute=False,
        notes="The source proves theorems and has no simulations; its random network, "
              "competence range and cap are chosen here. Reproduced: Example 1 (a star "
              "where delegating to the centre caps the chance of a correct decision at 4/5 "
              "while direct voting tends to 1), Example 2 (GreedyCap loses 1/9 when some "
              "competences are 0 or 1), GreedyCap never carrying more than C votes and doing "
              "no harm on the star, and positive gain for both mechanisms on random "
              "networks where direct voting is a coin flip. Not built: the k-center "
              "m-uniform star of the proof of Theorem 1 (its parameters grow without bound "
              "as delta goes to 0); its loss bound (1 - p_c)^k is given as a function.",
    ),
    analytic=("weighted_majority_probability", "star_direct_probability",
              "greedy_cap_counterexample", "local_loss_bound"),
    verification=(
        _T + "test_local_delegation_harms_on_the_star",
        _T + "test_greedy_cap_loses_without_bounded_competences",
        _T + "test_delegation_gains_on_random_networks",
        _T + "test_greedy_cap_bounds_every_weight",
    ),
)

LIQUID_SPECS = (LIQUID,)
