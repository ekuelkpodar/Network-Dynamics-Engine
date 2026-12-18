"""Specification of Lipton and Snyder's take-grant protection system of
batch B04 (PM-562, engine E2).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, TakeGrantRule

_T = "tests/verification/test_b04_take_grant.py::"

TAKE_GRANT = ModelSpec(
    id="PM-562", name="Take-grant rights propagation", engine="E2",
    summary="Each node is a user or a file, and each arrow says what one may do to another: read, write "
            "or call. A user who can read another can take that one's rights; a user who can write to "
            "another can grant it any of its own rights. Users may also create new objects and call "
            "programs. Rights spread round by round until nothing changes, and the question is who ends "
            "up able to read, write or call whom.",
    rule=TakeGrantRule(rights_param="rho"),
    variants={"take-grant": TakeGrantRule(rights_param="rho", rules="take-grant")},
    params=(
        ParamSpec(name="rho", symbol="rho", meaning="probability that each right (r, w, c) is on a link's label",
                  lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason="the source studies given graphs, not random ones; one half gives every "
                                 "non-empty label a fair chance"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/322017.322025",
        implemented_from="R. J. Lipton and L. Snyder, 'A linear time algorithm for deciding subject "
                         "security', Yale University Department of Computer Science Research Report #72 "
                         "(June 1976), the authors' report of the J. ACM 24, 455-464 (1977) article, a "
                         "scan from Yale's report archive (all 19 pages read; pages 8-19 from page images)",
        url="https://doi.org/10.1145/322017.322025",
        read="full",
        locations="Protection graphs and the rules take, grant, create, call and remove (Sec. I, pp. 3-5); "
                  "the example of p. 6-7; conditions 1 and 2, Lemmas 1-6, the theorem and Corollaries 1-2 "
                  "(Sec. II, pp. 9-19)",
        notes="Read from the authors' research report; the registry cites the J. ACM article. The source "
              "decides 'p can a q' for a given graph; the engine runs the rules themselves on a random "
              "labelling of the network, one round of all takes and grants at a time, with one created "
              "vertex per given vertex and one call per held c right (the moves the lemmas use). Its end "
              "state among the given vertices is checked against the theorem. The remove rule is in the "
              "analytic functions only, as the source sets it aside.",
    ),
    analytic=("tg_take", "tg_grant", "tg_create", "tg_call", "tg_remove", "tg_connected", "tg_can",
              "tg_closure", "tg_can_by_rules"),
    verification=(
        _T + "test_rules_of_section_one",
        _T + "test_example_needs_create",
        _T + "test_lemma_two_call_gives_read",
        _T + "test_closure_agrees_with_the_theorem",
        _T + "test_engine_ends_where_the_theorem_says",
        _T + "test_take_and_grant_alone_fall_short",
    ),
)

TAKE_GRANT_SPECS = (TAKE_GRANT,)
