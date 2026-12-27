"""Specification of network observability transitions of batch B11
(PM-549, engine E10).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ObservabilityRule, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_observability.py::"
_R = wiring("nodes", "mean_degree", "variance", "max_fraction", "steps")

OBSERVABILITY = ModelSpec(
    id="PM-549", name="Observability percolation", engine="E10",
    summary="How many sensors a power grid needs before most of it can be watched. A sensor on "
            "a node reveals the state of that node and of all its neighbours, and a stretch of "
            "the network is observable as a whole when its observable nodes are connected. "
            "Sensors placed at random do almost nothing until, at a surprisingly small "
            "fraction of nodes, a large observable island appears suddenly: a percolation "
            "transition of its own kind, with a threshold that falls as the network gets "
            "denser or more uneven.",
    rule=ObservabilityRule(**_R),
    variants={"poisson_degrees": ObservabilityRule(**_R, poisson_degrees=True)},
    substrates=("none",),
    params=(
        p("nodes", "N", "number of nodes in the random network", 100000.0,
          "a hundred thousand; the source's Fig. 2a averages networks of a million nodes, "
          "which is ten times slower for the same picture", lower=10.0, upper=1e7),
        p("mean_degree", "<k>", "mean degree", 2.6,
          "2.6, the average degree of the PJM grid in the source's Table I and in the middle "
          "of the power grids of Fig. 2", origin="source", lower=0.1, upper=100.0),
        p("variance", "sigma^2", "variance of the degree distribution", 2.0,
          "two, in the middle of the range of Fig. 2b and of the power grids marked there",
          lower=0.01, upper=1000.0),
        p("max_fraction", "phi_max", "largest fraction of nodes given a PMU", 0.3,
          "0.3, well past the transition, which lies under 0.14 for every network of Fig. 2a, "
          "and close to the 30 percent the source finds is needed for complete observability",
          lower=0.0, upper=1.0),
        p("steps", "steps", "number of values of phi, evenly spaced from phi_max / steps to "
          "phi_max", 150.0, "150, a step of 0.002 in phi, fine enough to resolve a threshold "
          "of a few hundredths", lower=1.0, upper=100000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.109.258701",
        implemented_from="Y. Yang, J. Wang and A. E. Motter, 'Network observability "
                         "transitions', arXiv:1301.5916, the authors' version of the Phys. Rev. "
                         "Lett. 109 (2012) 258701 paper, with its Supplemental Material",
        url="https://arxiv.org/abs/1301.5916",
        read="full",
        locations="Main text: depth-1 observability by PMUs, random placement with "
                  "probability phi on configuration-model networks, the self-consistent Eqs. "
                  "1-2 for s and u (Fig. 1), the LOC size of Eq. 3, the threshold of Eq. 4, "
                  "Fig. 2 (S against phi; phi_c against <k> and sigma^2 for Gamma degree "
                  "distributions), Table I and Fig. 3 (optimal placement, network evolution "
                  "and observability attacks on real grids). Supplement: the upper bound phi_B "
                  "depending only on c = G1'(1), its |1 - phi_B| ~ |1 - c|^(1/3) scaling, the "
                  "lower bound phi_b from <k^3>/<k>, and power-law networks",
        notes="Reproduced: the LOC size of Eq. 3 against simulation over the whole range of "
              "phi on configuration-model networks; the threshold of Eq. 4 against the peak of "
              "the second-largest observable component; phi_c well below one and falling with "
              "both the mean and the variance of the degree distribution (the shape of Fig. "
              "2b); phi_c lying between the supplement's bounds phi_b and phi_B, phi_B "
              "depending on c alone, vanishing as c grows and scaling as |1 - c|^(1/3) near "
              "c = 1; and phi_c tending to zero for power-law degrees with alpha <= 3 as the "
              "cut-off grows. Gaps: the degree distributions of the four real grids of Fig. "
              "2a are not given, and the Gamma distribution of Fig. 2b is not said to be "
              "discretised in any particular way; here it is the Gamma density at k = 1, 2, "
              "..., so the isoline values of Fig. 2b are not matched number for number. Not "
              "built: the optimal placement by community splitting and integer programming "
              "(Table I), network evolution and observability attacks (Fig. 3), which need "
              "the IEEE, PJM and Eastern Interconnection grids, and the depth-2 and metabolic "
              "extensions of the supplement. Zero-injection nodes are ignored, as in the "
              "source (its ref. 13).",
    ),
    analytic=("observability_loc", "observability_threshold", "observability_bounds",
              "observability_moments", "gamma_degrees", "poisson_degrees", "power_law_degrees"),
    verification=(
        _T + "test_the_loc_size_follows_eq_3",
        _T + "test_the_threshold_of_eq_4_matches_the_simulated_transition",
        _T + "test_the_threshold_falls_with_mean_degree_and_variance",
        _T + "test_the_supplement_bounds_hold_and_scale",
    ),
)

OBSERVABILITY_SPECS = (OBSERVABILITY,)
