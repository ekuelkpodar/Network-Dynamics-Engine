"""Specification of the garbage can model (PM-524, engine E12; registry batch B16).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import GarbageCanRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b16_garbage_can.py::"
_R = wiring("load", "access", "decision", "energy", "choice_order", "problem_order",
            "coefficient")

GARBAGE_CAN = ModelSpec(
    id="PM-524", name="Garbage can model", engine="E12",
    summary="An organization as a garbage can: choices to be made, problems looking for a "
            "home and decision makers with limited time drift in and out independently. "
            "Problems and people attach to whichever open choice looks closest to being "
            "made. Choices get made, but mostly not by solving problems: either before any "
            "problem arrives (oversight) or after the problems have wandered off to another "
            "choice (flight). Heavier loads make this worse.",
    rule=GarbageCanRule(**_R),
    substrates=("none",),
    params=(
        p("load", "load", "net energy load: 0 light, 1 moderate, 2 heavy (each problem "
          "needs 1.1, 2.2 or 3.3 units of energy)", 0.0, "the source's light load (0)",
          origin="source", lower=0.0, upper=2.0),
        p("access", "A", "access structure: 0 unsegmented, 1 hierarchical, 2 specialized",
          0.0, "the source's unsegmented access (0)", origin="source", lower=0.0, upper=2.0),
        p("decision", "D", "decision structure: 0 unsegmented, 1 hierarchical, "
          "2 specialized", 0.0, "the source's unsegmented decisions (0)", origin="source",
          lower=0.0, upper=2.0),
        p("energy", "E", "energy distribution: 0 important people less, 1 equal (0.55 "
          "each), 2 important people more", 1.0, "the source's equal energy (1)",
          origin="source", lower=0.0, upper=2.0),
        p("choice_order", "choice order", "entry sequence of choices: 0 sequence (a), "
          "1 sequence (b)", 0.0, "the source's sequence (a)", origin="source", lower=0.0,
          upper=1.0),
        p("problem_order", "problem order", "entry sequence of problems: 0 sequence (a), "
          "1 sequence (b)", 0.0, "the source's sequence (a)", origin="source", lower=0.0,
          upper=1.0),
        p("coefficient", "solution coefficient", "share of decision makers' energy that "
          "becomes effective energy", 0.6, "0.6 in every period, the source's Fixed "
          "Parameters", origin="source", lower=0.0, upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.2307/2392088",
        implemented_from="M. D. Cohen, J. G. March and J. P. Olsen, 'A garbage can model "
                         "of organizational choice', Administrative Science Quarterly 17 "
                         "(1972) 1-25",
        url="https://doi.org/10.2307/2392088",
        read="full",
        locations="The Garbage Can, Organizational Structure, Summary Statistics, "
                  "Implications of the Model (Tables 1-2), Appendix (Fortran version five)",
        substitute=False,
        notes="Read from a scan of the published JSTOR article (a university course copy). "
              "The update follows the appendix's Fortran program, with problems and "
              "decision makers both moving (NA = 1). The entry sequences are read as orders "
              "of entry, and energies are compared exactly; the program's own floating "
              "point is not reproduced, so the light and moderate loads differ slightly "
              "from Tables 1 and 2 (REGISTRY_ISSUES 41.B.3). The university application is "
              "not built.",
    ),
    verification=(
        _T + "test_structures_and_energy",
        _T + "test_summary_counts",
        _T + "test_table_2_heavy_load",
        _T + "test_table_2_light_and_moderate_load",
        _T + "test_table_1_resolution",
        _T + "test_flight_and_oversight_dominate",
    ),
)

GARBAGE_CAN_SPECS = (GARBAGE_CAN,)
