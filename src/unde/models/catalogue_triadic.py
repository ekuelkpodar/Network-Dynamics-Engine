"""Specification of triadic percolation of batch B02 (PM-567, engine E1).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, TriadicPercolationRule

_T = "tests/verification/test_b02_triadic.py::"

TRIADIC = ModelSpec(
    id="PM-567", name="Triadic percolation", engine="E1",
    summary="Links of a network are switched on and off by other nodes: a positive regulator keeps a "
            "link on, a negative one turns it off, and only nodes in the giant connected component "
            "act. The giant component then changes from step to step: it can settle, blink between "
            "two sizes, or change chaotically.",
    rule=TriadicPercolationRule(positive_param="c_pos", negative_param="c_neg", retain_param="p",
                                initial_param="p0"),
    params=(
        ParamSpec(name="c_pos", symbol="c+", meaning="mean number of positive regulators per link",
                  lower=0.0, default=10.0, default_origin="source", source_symbol="c+",
                  default_reason="Sun et al. 2023, Fig. 3: c+ = 10"),
        ParamSpec(name="c_neg", symbol="c-", meaning="mean number of negative regulators per link",
                  lower=0.0, default=2.1, default_origin="source", source_symbol="c-",
                  default_reason="Sun et al. 2023, Fig. 3b, e: c- = 2.1 (period-two oscillation)"),
        ParamSpec(name="p", symbol="p", meaning="probability that a link allowed by its regulators is "
                  "active", lower=0.0, upper=1.0, default=0.8, default_origin="source", source_symbol="p",
                  default_reason="Sun et al. 2023, Fig. 3: p = 0.8"),
        ParamSpec(name="p0", symbol="p0", meaning="share of links active at time 0", lower=0.0,
                  upper=1.0, default=0.1, default_origin="source", source_symbol="p_L^(0)",
                  default_reason="Sun et al. 2023, Fig. 5: initial condition p_L^(0) = 0.1"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/s41467-023-37019-5",
        implemented_from="H. Sun, F. Radicchi, J. Kurths, G. Bianconi, 'The dynamic nature of "
                         "percolation on networks with triadic interactions', Nat. Commun. 14, 1308 "
                         "(2023) (open access, all pages read; the supplement was not read)",
        url="https://www.nature.com/articles/s41467-023-37019-5.pdf",
        read="full",
        locations="'Triadic percolation' (steps 1 and 2); 'Theory of triadic percolation' (Eqs. 1 to "
                  "4); Figs. 3 to 6",
        notes="The regulatory network is drawn anew in each run: each link gets Poisson(c+) positive "
              "and Poisson(c-) negative regulators drawn uniformly from all nodes (so the nodes' "
              "regulatory degrees are Poisson too, the uncorrelated Poisson case of Eq. 1); a node "
              "drawn with both signs for one link has its negative draw repeated. Regulators may "
              "include the link's own end nodes. The giant component is the largest connected "
              "component of the active links. The source's time-delay and node-percolation "
              "versions are not built.",
    ),
    analytic=("triadic_map", "triadic_orbit"),
    verification=(
        _T + "test_without_regulation_it_is_bond_percolation",
        _T + "test_steady_state_matches_the_map_of_eq_2",
        _T + "test_negative_regulation_gives_period_two_blinking",
        _T + "test_positive_regulation_alone_reaches_a_steady_state",
    ),
)

TRIADIC_SPECS = (TRIADIC,)
