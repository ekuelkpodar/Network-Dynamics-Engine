"""Specification of the issue-interest polarization model (PM-475, engine E12;
registry batch B16).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import IssuePolarizationRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b16_polarization.py::"
_R = wiring("actors", "issues", "spread", "rate", "scale")

POLARIZATION = ModelSpec(
    id="PM-475", name="Issue-interest polarization model", engine="E12",
    summary="People care about several political issues, some for and some against, and "
            "the more they care the more they talk. They pick partners who seem like-minded, "
            "talk about whatever they both care about most, and come away firmer when they "
            "agree, or pulled apart or together when they do not. Usually attention stays "
            "spread over all issues; now and then one issue takes off, grabs the "
            "conversation and splits everyone into two camps, while the other issues stay "
            "moderate.",
    rule=IssuePolarizationRule(**_R),
    substrates=("none",),
    params=(
        p("actors", "N", "number of actors", 100.0, "100, the source's Table 1",
          origin="source", lower=2.0, upper=5000.0),
        p("issues", "issues", "number of independent issues", 4.0,
          "four, the source's Table 1", origin="source", lower=2.0, upper=50.0),
        p("spread", "sigma", "standard deviation of the initial interest (mean 0, cut to "
          "[-100, 100])", 33.3, "33.3, the source's Table 1", origin="source", lower=1e-6,
          upper=1000.0),
        p("rate", "eta", "scaling factor of the probability of a discussion (Eq. 3)", 0.005,
          "0.005, the source's footnote 7", origin="source", lower=0.0, upper=1.0),
        p("scale", "mu", "scaling factor of the opinion change (Eq. 5)", 0.1,
          "0.1, as printed below the source's Eq. 5 (its worked scenarios need 1)",
          origin="source", lower=0.0, upper=100.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1177/000312240707200507",
        implemented_from="D. Baldassarri and P. Bearman, 'Dynamics of political "
                         "polarization', American Sociological Review 72 (2007) 784-811",
        url="https://doi.org/10.1177/000312240707200507",
        read="sections",
        locations="Model Framework (Table 1, Eqs. 1-5, Table 2, footnote 7), Results "
                  "(Eq. 6, Figs. 1, 2 and 5, footnote 9)",
        substitute=False,
        notes="Read from a copy of the published article (the journal's pages 784-811). "
              "Built: Eqs. 1-5 and Table 2, with partners drawn per pair by Eq. 3 instead of "
              "footnote 7's sample-then-accept, and 'agree on the remaining issues' read as "
              "agreeing in sign on most of them. mu = 0.1 as printed; the worked scenarios "
              "need mu = 1. The discussion networks (Eqs. 7-10), CONCOR partitions and "
              "modularity are not built. See REGISTRY_ISSUES 41.B.2.",
    ),
    verification=(
        _T + "test_worked_scenarios_of_eq_5_and_table_2",
        _T + "test_selection_follows_eq_3",
        _T + "test_attitudes_spread_and_flatten",
        _T + "test_takeoff_is_the_exception",
        _T + "test_takeoff_issue_polarizes_most",
    ),
)

POLARIZATION_SPECS = (POLARIZATION,)
