"""Specification of consumption risk-sharing in social networks of batch B14 (PM-425, engine
E8). Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, RiskSharingRule, SourceRef
from ._b14 import p, wiring

_T = "tests/verification/test_b14_risk_sharing.py::"
_R = wiring("capacity", "periods")

RISK_SHARING = ModelSpec(
    id="PM-425", name="Risk-sharing network", engine="E8",
    summary="Villagers insure each other against bad harvests, but only through friends: a "
            "friend helps only as long as the help is worth less than the friendship. Each "
            "season everyone's harvest is drawn by chance, and money flows along friendships, "
            "no more over any one than it is worth, to make what people eat as equal as "
            "possible. Where friendships are strong, whole groups end up eating the same; "
            "where they are weak, the village splits into islands that share inside but not "
            "between.",
    rule=RiskSharingRule(**_R),
    variants={"binary_shocks": RiskSharingRule(**_R, shocks="binary")},
    substrates=("static",),
    params=(
        p("capacity", "c", "total value of an agent's friendships when every agent has the same "
          "number (each link worth c over the mean degree); weights, when present, are the link "
          "values", 1.0, "the first case of Figure 5", origin="source", upper=1e6),
        p("periods", "T", "number of seasons, each with fresh harvests", 20.0,
          "enough for a stable average dispersion", lower=1.0, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1257/aer.104.1.149",
        implemented_from="A. Ambrus, M. Mobius and A. Szeidl, 'Consumption risk-sharing in "
                         "social networks', Amer. Econ. Rev. 104 (2014) 149-182",
        url="https://public.econ.duke.edu/~aa231/limits_to_risksharing_V8.pdf",
        read="full",
        locations="Section 1 (network, capacities, transfers, enforcement |t_ij| <= c(i, j)), "
                  "Section 2 (Eq. 1 perimeter, Proposition 1, Eq. 2 SDISP, Proposition 2, "
                  "Figure 5 line and plane simulations, footnotes 18 and 23), Section 3 "
                  "(Propositions 3-5: constrained efficiency, first-order conditions, "
                  "risk-sharing islands)",
        substitute=False,
        notes="Read from the authors' working paper of November 2012 (Duke copy), not the "
              "published article; Ekue approved building from it. Only equal weights and "
              "quadratic utility (the paper's simulations) are implemented; the Section 4 "
              "network-formation model and the Peru data are not. The working paper gives no "
              "per-link values for capacities 1.4 and 2 in Figure 5; c over the degree is "
              "assumed, as for capacity 1.",
    ),
    analytic=("perimeter", "perimeter_area_ratio", "equal_sharing_supported",
              "equal_sharing_feasible", "two_island_threshold"),
    verification=(
        _T + "test_transfers_respect_capacities_and_are_optimal",
        _T + "test_islands_share_equally_and_links_between_are_full",
        _T + "test_equal_sharing_matches_proposition_1",
        _T + "test_figure_5_line_and_plane",
        _T + "test_plane_beats_line_as_capacity_grows",
    ),
)

RISK_SHARING_SPECS = (RISK_SHARING,)
