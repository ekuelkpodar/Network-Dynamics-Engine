"""Specification of Dijkstra's self-stabilizing token ring of batch B03
(PM-371, engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, TokenRingRule

_T = "tests/verification/test_b03_tokenring.py::"

TOKEN_RING = ModelSpec(
    id="PM-371", name="Self-stabilizing token ring", engine="E1",
    summary="Machines on a ring pass a privilege (a token) using only their own state and their "
            "neighbours'. Started in any state, with any number of tokens, the ring ends up with "
            "exactly one token that circulates forever: it stabilizes by itself.",
    rule=TokenRingRule(machines_param="N", states_param="K"),
    variants={"three-state": TokenRingRule(machines_param="N", states_param="K", machine="three-state"),
              "four-state": TokenRingRule(machines_param="N", states_param="K", machine="four-state")},
    substrates=("none",),
    params=(
        ParamSpec(name="N", symbol="N", meaning="number of the top machine (machines 0 to N, so N + 1 "
                  "machines)", lower=2.0, default=9.0, default_origin="chosen",
                  default_reason="the source gives no numbers; a ring of 10 machines"),
        ParamSpec(name="K", symbol="K", meaning="number of states of a K-state machine (unused by the "
                  "three- and four-state variants)", lower=2.0, default=10.0, default_origin="chosen",
                  default_reason="the source requires K > N (K >= N suffices, Note 1); K = N + 1"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/361179.361202",
        implemented_from="E. W. Dijkstra, 'Self-stabilizing systems in spite of distributed control', "
                         "Comm. ACM 17(11), 643-644 (1974): a scan of the published pages kept for an "
                         "MIT course (all pages read; the rules were checked on the page image)",
        url="https://courses.csail.mit.edu/6.895/fall02/papers/Dijkstra/p643-Dijkstra.pdf",
        read="full",
        locations="p. 643 (definitions: privileges, central daemon, legitimate states, requirements "
                  "1 to 4); p. 644 (solutions with K-state, four-state and three-state machines; "
                  "Note 1)",
        notes="The source leaves the daemon's choice open ('regardless of the privilege selected'); "
              "the engine's daemon picks one present privilege uniformly at random, and "
              "token_ring_worst_case checks every choice exhaustively for small rings. The starting "
              "states are drawn at random. Legitimate states are those with exactly one privilege, "
              "as the source chooses. The source's distributed-daemon extension and Scholten's "
              "generalisation (Note 2) are not built.",
    ),
    analytic=("token_ring_moves", "token_ring_worst_case"),
    verification=(
        _T + "test_every_solution_stabilizes_for_every_daemon_choice",
        _T + "test_random_daemon_reaches_one_token_and_keeps_it",
        _T + "test_the_token_visits_every_machine",
        _T + "test_engine_moves_match_the_rules",
    ),
)

TOKEN_RING_SPECS = (TOKEN_RING,)
