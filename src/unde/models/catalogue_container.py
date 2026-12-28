"""Specification of the container model of mobility of batch B15 (PM-398,
engine E9).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ContainerMobilityRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_container.py::"
_R = wiring("levels", "branching", "exponent", "displacements")

CONTAINER = ModelSpec(
    id="PM-398", name="Container mobility model", engine="E9",
    summary="People move within nested containers: rooms inside buildings, buildings inside "
            "neighbourhoods, neighbourhoods inside cities, and so on. Each trip first picks "
            "how many levels up it goes (staying in the neighbourhood, changing city), with "
            "odds that depend on how far from home the person already is, then picks a "
            "destination container at that level and works down to a place by how "
            "attractive each container is. Each level has its own typical trip length, and "
            "mixing them gives the broad, scale-free-looking trip lengths seen in data.",
    rule=ContainerMobilityRule(**_R),
    substrates=("none",),
    params=(
        p("levels", "L", "levels of the hierarchy, counting locations (level 1) and the whole "
          "grid (level L)", 5.0, "five: locations and four levels of containers, as many as the "
          "source finds on average in real traces", lower=2.0, upper=12.0),
        p("branching", "b", "each container splits into b x b children (a nested grid)", 3.0,
          "three, so trip lengths at successive levels differ by about a factor of three",
          lower=2.0, upper=64.0),
        p("exponent", "gamma", "power-law exponent of attractiveness against rank among "
          "siblings", 1.0, "one (the source draws it at random for its synthetic traces)",
          lower=0.0, upper=10.0),
        p("displacements", "n_T", "number of moves in the trace", 2000.0,
          "2,000, the length of the source's synthetic traces (Supplementary Note 3)",
          origin="source", lower=1.0, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/s41586-020-2909-1",
        implemented_from="L. Alessandretti, U. Aslak and S. Lehmann, 'The scales of human "
                         "mobility', Nature 587 (2020) 402-407 (arXiv:2109.07381v1)",
        url="https://arxiv.org/abs/2109.07381",
        read="sections",
        locations="Main text (Eq. 1, Fig. 1), Methods (Model description, Generating traces, "
                  "Likelihood optimization), Supplementary Note 3 (synthetic traces on a nested "
                  "grid)",
        substitute=False,
        notes="Built from the arXiv text (Ekue approved preprint builds for batch B15). The "
              "fits to GPS datasets D1 and D2 (container sizes, Figs. 1b, 2-4) need data that "
              "is not available and are not reproduced. The search over hierarchies by "
              "complete-linkage clustering is not implemented; estimates assume the true H. "
              "The source calls p an L x L matrix; here rows are d_h = 0..L-1 and columns "
              "d = 1..L-1 (REGISTRY_ISSUES 40.B).",
    ),
    verification=(
        _T + "test_transition_probabilities_sum_to_one",
        _T + "test_moves_follow_the_two_stage_choice",
        _T + "test_counting_estimates_recover_p_and_a",
        _T + "test_estimated_p_maximises_the_likelihood",
        _T + "test_each_level_has_its_own_trip_length",
    ),
)

CONTAINER_SPECS = (CONTAINER,)
