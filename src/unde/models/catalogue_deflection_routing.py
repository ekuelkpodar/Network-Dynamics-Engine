"""Specification of hot-potato (deflection) routing of batch B15 (PM-520,
engine E9).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import DeflectionRoutingRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_deflection_routing.py::"
_R = wiring("size", "redundancy", "load", "k_up", "k_down", "cut", "cut_at", "move_at",
            "max_hops", "slots", "warmup", "report")

DEFLECTION_ROUTING = ModelSpec(
    id="PM-520", name="Deflection routing", engine="E9",
    summary="Baran's hot-potato routing: stations of a distributed network keep no transit "
            "storage, so a message block whose preferred link is busy is tossed out at once on "
            "the next best free link. Each station learns the best link to every other station "
            "from the handover numbers (hop counts) of the blocks passing through, starting "
            "from blank tables. Load turns into longer paths, and busy spots hold back local "
            "input instead of losing traffic.",
    rule=DeflectionRoutingRule(**_R),
    variants={
        "fixed_ties": DeflectionRoutingRule(**_R, tie_break="fixed"),
        "forgetting": DeflectionRoutingRule(**_R, learning="forgetting"),
    },
    substrates=("none",),
    params=(
        p("size", "n", "stations along each side of the square array", 7.0,
          "7 x 7 array of the simulation, p. 34", origin="source", lower=2.0, upper=30.0),
        p("redundancy", "R", "redundancy level: 2 = grid, 3 = grid plus one diagonal (Fig. 12), "
          "4 = both diagonals (eight links, Fig. 11)", 4.0,
          "pp. 10-11 and 31: levels of about four make very tough networks, so eight columns "
          "are needed", origin="source", lower=2.0, upper=4.0),
        p("load", "rho", "offered load as a share of link capacity under shortest paths", 0.5,
          "loadings of about 50 per cent of link capacity, p. 34", origin="source",
          lower=0.0, upper=3.0),
        p("k_up", "k_+", "learning constant when the new handover number is larger", 0.5,
          "p. 36 names two learning constants but gives no values", lower=1e-6, upper=1.0),
        p("k_down", "k_-", "learning constant when the new handover number is smaller", 0.5,
          "p. 36, no value given", lower=1e-6, upper=1.0),
        p("cut", "f", "share of links destroyed during the run", 0.0,
          "damage of pp. 35-36 (none by default)", lower=0.0, upper=0.99),
        p("cut_at", "t_c", "slot at which the links are destroyed", 0.0,
          "used only when links are cut", lower=0.0, upper=1e6),
        p("move_at", "t_m", "slot at which the stations in two opposite corners trade places "
          "(0 = never)", 0.0, "a user moving to a new location, p. 37 and Fig. 12",
          origin="source", lower=0.0, upper=1e6),
        p("max_hops", "h_max", "handover number at which a block is discarded (0 = never)",
          0.0, "not in the source; a guard for cut networks", lower=0.0, upper=1e6),
        p("slots", "T", "length of the run in time slots (one block per link)", 4000.0,
          "long enough for the tables to settle", lower=1.0, upper=1e6),
        p("warmup", "T_0", "slots left out of the averages", 1000.0,
          "the learning phase from blank tables", lower=0.0, upper=1e6),
        p("report", "dt", "slots between recorded points", 50.0, "fifty slots", lower=1.0,
          upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tcom.1964.1088883",
        implemented_from="P. Baran, 'On distributed communications networks', The RAND "
                         "Corporation, P-2626, September 1962 (the paper published as IEEE "
                         "Trans. Commun. Syst. 12 (1964) 1-9)",
        url="https://www.rand.org/pubs/papers/P2626.html",
        read="full",
        locations="pp. 27-37: switching, the hot potato, the handover number and handover "
                  "table (Fig. 11), perfect learning, the digital simulation of a 7 x 7 "
                  "array, forgetting and imperfect learning, adaptation (Fig. 12); pp. 8-11 "
                  "redundancy levels",
        substitute=False,
        notes="Built from the RAND paper of 1962, which Ekue approved as an earlier version of "
              "the 1964 journal article. The source describes the routing doctrine in words "
              "and reports the simulation only qualitatively (the details were to appear in "
              "RM-3103); slot timing, Poisson input, random service order at a station, the "
              "fixed tie order and the learning constants are this implementation's choices "
              "(REGISTRY_ISSUES 42).",
    ),
    verification=(
        _T + "test_perfect_learning_fills_tables_with_path_lengths",
        _T + "test_blank_tables_learn_quickly_and_route_near_shortest",
        _T + "test_half_load_without_undue_path_growth",
        _T + "test_load_turns_into_longer_paths",
        _T + "test_overload_chokes_input_without_instability_or_loss",
        _T + "test_forgetting_relearns_after_damage",
        _T + "test_tie_breaking_rule_matters_for_blank_tables",
        _T + "test_more_redundancy_shortens_paths_under_load",
    ),
)

DEFLECTION_ROUTING_SPECS = (DEFLECTION_ROUTING,)
