"""Specification of the escape (chase-escape) model of batch B01 (PM-534,
engine E1, compartmental rule).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import CompartmentalRule, Contact, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b01_chase.py::"

CHASE_ESCAPE = ModelSpec(
    id="PM-534", name="Chase-escape", engine="E1",
    summary="Two kinds of particle grow on a network. Type 1 settles on empty nodes next to it. "
            "Type 2 grows faster and takes over empty nodes and type-1 nodes alike, and never "
            "leaves. Type 1 survives only if it keeps running ahead of type 2: on a tree it can, "
            "as long as type 2 is not too fast.",
    rule=CompartmentalRule(
        states=("vacant", "type 1", "type 2"),
        transitions=(
            Contact(src="vacant", dst="type 1", by="type 1", rate="rate1"),
            Contact(src="vacant", dst="type 2", by="type 2", rate="lambda"),
            Contact(src="type 1", dst="type 2", by="type 2", rate="lambda"),
        ),
        seed_state="type 1", seed_states=("type 1", "type 2"), activation_state="type 1",
    ),
    params=(
        ParamSpec(name="rate1", symbol="1", unit="1/time", lower=0.0, source_symbol="1",
                  meaning="rate at which a vacant node is settled by type 1, per type-1 neighbour "
                          "(the unit of time)",
                  default=1.0, default_origin="source",
                  default_reason="Kordzakhia 2005, Sec. 1: 'A vacant site gets colonized by a particle "
                                 "of type 1 with exponential rate equal to the number of nearest "
                                 "neighbors of type 1'"),
        ParamSpec(name="lambda", symbol="λ", unit="1/time", lower=0.0, source_symbol="λ",
                  meaning="rate at which a vacant or type-1 node is taken by type 2, per type-2 "
                          "neighbour",
                  default=2.0, default_origin="chosen",
                  default_reason="the source gives no value; it takes λ > 1, and λ = 2 lies below its "
                                 "critical value on every tree (λc = 5.83 for d = 2), where type 1 can "
                                 "survive"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1214/ecp.v10-1140",
        implemented_from="G. Kordzakhia, 'The Escape Model on a Homogeneous Tree', Electron. Commun. "
                         "Probab. 10 (2005): the author's version arXiv:math/0412392v1 (all "
                         "pages read)",
        url="https://arxiv.org/pdf/math/0412392",
        read="full",
        locations="Sec. 1 (the rates of the two types, Theorem 1 with lambda_c = (2d - 1) + sqrt((2d - "
                  "1)^2 - 1), the growth profile g(c), Theorem 2); Sec. 2.2 (construction with Poisson "
                  "arrows of rates 1 and lambda - 1); Sec. 3 (Richardson model, Proposition 1 with f(c) "
                  "and the speeds a, b; the passage time to a vertex at distance n is a sum of n "
                  "exponentials of rate 1; Eq. 7); Sec. 4 (two independent Richardson models, g1, g2, "
                  "g3, minimum of g at (lambda + 1)/2); Sec. 5 (proof of Theorem 2)",
        notes="The source studies the infinite homogeneous tree of degree d + 1; here any undirected "
              "network can be given, and a finite tree is the source's tree cut at a depth. The "
              "first initial node holds type 1 and the second type 2 (more nodes alternate); with one "
              "initial node only type 1 grows, which is the source's Richardson model of Sec. 3. The "
              "source assumes lambda > 1; smaller values run but lie outside its results. Its "
              "theorems are limits on the infinite tree; the tests check the rules exactly on a small "
              "network, the Richardson passage-time result of Sec. 3 exactly on a finite tree, and "
              "the survival transition of Theorem 1 on deep finite trees. The registry also lists a "
              "temporal substrate; the source has a fixed tree only.",
    ),
    analytic=("escape_lambda_c", "escape_growth_profile", "richardson_speeds",
              "richardson_level_mean"),
    verification=(
        _T + "test_escape_matches_the_exact_chain_on_a_small_tree",
        _T + "test_richardson_level_counts_match_the_gamma_law_of_section_3",
        _T + "test_escape_survival_changes_at_lambda_c",
        _T + "test_escape_growth_profile_and_speeds_of_sections_3_and_4",
    ),
)

CHASE_SPECS = (CHASE_ESCAPE,)
