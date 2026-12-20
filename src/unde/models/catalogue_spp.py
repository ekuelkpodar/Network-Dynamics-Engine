"""Specification of shortest-path percolation of batch B11 (PM-393,
engine E10).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ShortestPathPercolationRule, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_spp.py::"
_R = wiring("nodes", "mean_degree", "budget", "max_removed", "patience")

SPP = ModelSpec(
    id="PM-393", name="Shortest-path percolation", engine="E10",
    summary="A transport network used up by its own traffic. Travellers arrive one at a time "
            "wanting to go from one random place to another; if a shortest route exists and is "
            "short enough, they take it and every link on it is used up. As demand piles up "
            "the network falls apart. With a limit on how long a route may be, it falls apart "
            "like a network losing links at random; without one, routes run through the core "
            "until it suddenly shatters into many similar pieces.",
    rule=ShortestPathPercolationRule(**_R),
    variants={},
    substrates=("none",),
    params=(
        p("nodes", "N", "number of nodes of the Erdos-Renyi graph", 4096.0,
          "4096 = 2^12; the source goes to 2^20 and beyond, but with a finite budget the "
          "number of demands grows as N^2, which makes much larger graphs slow here",
          lower=2.0, upper=1e7),
        p("mean_degree", "k", "mean degree; the graph has exactly k N / 2 edges", 4.0,
          "four, the value of all the source's simulations", origin="source", lower=0.0,
          upper=1e4),
        p("budget", "C", "longest route that can be supplied, in links (N or more: no limit)",
          1e9, "no limit, the infinite-C case that makes the model differ from ordinary "
          "percolation; the source also runs C = 1, 2 and 3", lower=1.0, upper=1e12),
        p("max_removed", "p_max", "fraction of removed edges at which the run stops", 0.9,
          "0.9, past every critical point of Table I (0.646 to 0.750)", lower=0.0, upper=1.0),
        p("patience", "patience", "demands in a row without one supplied, in units of N^2, "
          "after which the run stops", 1.0, "N^2 demands in a row, the scale on which the "
          "source finds the network is fully dismantled (Fig. 4f)", lower=0.0, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.133.047402",
        implemented_from="M. Kim and F. Radicchi, 'Shortest-path percolation on random "
                         "networks', arXiv:2402.06753v2, the authors' version of the Phys. Rev. "
                         "Lett. 133 (2024) 047402 paper",
        url="https://arxiv.org/abs/2402.06753",
        read="full",
        locations="The model definition and Fig. 1, the reduction to ordinary bond "
                  "percolation for C = 1 with p_c = 1 - 1/k, Table I (p_c = 0.750, 0.701, "
                  "0.682 and 0.646 for C = 1, 2, 3 and infinity; exponent ratios), Fig. 2 "
                  "(P and S against p; p_c(N)), Fig. 3 (event-based ensemble) and Fig. 4 "
                  "(the mapping between p and the number of demands t, with t ~ N^2 for finite "
                  "C and the kink t_c(N) ~ N^0.86 for infinite C)",
        notes="The shortest path is drawn uniformly among all shortest paths, through the path "
              "counts of the breadth-first search. Reproduced, at N = 2^12 rather than the "
              "source's 2^20: the ordering p_c(C = 1) > p_c(2) > p_c(3) > p_c(infinity), with "
              "the pseudocritical points (peak of S) close to Table I and shifted in the "
              "directions the source's finite-size fits give (below p_c for finite C, above it "
              "for infinite C); C = 1 behaving as random bond removal with threshold 1 - 1/k; "
              "the infinite-C transition being more abrupt (a larger single-edge drop of P, "
              "into many clusters of similar size); and the number of demands scaling as N^2 "
              "for finite C and far more slowly before the transition for infinite C. The "
              "critical exponents of Table I and the collapse exponents of Figs. 3-4 need "
              "finite-size scaling over graphs up to 2^20-2^27 and are not reproduced; nor is "
              "the Supplemental Material, which is not in the arXiv copy.",
    ),
    analytic=("er_bond_threshold", "spp_critical_point", "spp_demand_exponents"),
    verification=(
        _T + "test_a_budget_of_one_is_ordinary_bond_percolation",
        _T + "test_the_critical_point_falls_with_the_budget",
        _T + "test_an_unlimited_budget_shatters_the_network_abruptly",
        _T + "test_the_number_of_demands_scales_as_the_source_says",
    ),
)

SPP_SPECS = (SPP,)
