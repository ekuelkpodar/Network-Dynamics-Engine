"""Specification of coalescence-fragmentation herding of batch B02 (PM-339,
engine E1, no given network).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import HerdingClusterRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b02_herding.py::"

HERDING = ModelSpec(
    id="PM-339", name="Coalescence-fragmentation herding", engine="E1",
    summary="Traders share information by making random links, which join them into clusters. "
            "Now and then a trader places a buy or sell order, and its whole cluster follows at once, "
            "after which the cluster breaks up. When links are made much faster than orders, "
            "clusters grow large and the price returns get fat tails.",
    rule=HerdingClusterRule(agents_param="N", activation_param="a", liquidity_param="lambda"),
    substrates=("none",),
    params=(
        ParamSpec(name="N", symbol="N", meaning="number of agents", lower=2.0, default=10_000.0,
                  default_origin="source", source_symbol="N",
                  default_reason="Eguíluz, Zimmermann 2000: 'a population of N = 10^4 agents'"),
        ParamSpec(name="a", symbol="a", meaning="probability that the picked agent places an order "
                  "(otherwise it makes a link); h = 1/a - 1 is the herding parameter",
                  lower=0.0, upper=1.0, default=0.1, default_origin="source", source_symbol="a",
                  default_reason="Eguíluz, Zimmermann 2000, Fig. 4: a = 0.10"),
        ParamSpec(name="lambda", symbol="λ", meaning="market liquidity: the log price moves by "
                  "(order size) / lambda", lower=0.0, default=10_000.0, default_origin="chosen",
                  default_reason="the source gives no value; lambda = N makes an order by every agent "
                                 "move the log price by 1"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.85.5659",
        implemented_from="V. M. Eguíluz, M. G. Zimmermann, 'Transmission of information and herd "
                         "behavior: an application to financial markets', Phys. Rev. Lett. 85, 5659 "
                         "(2000): the authors' version arXiv:cond-mat/9908069v4 (all pages read)",
        url="https://arxiv.org/pdf/cond-mat/9908069",
        read="full",
        locations="'The model' (states 0, +1, -1; steps 1 to 3); herding parameter h = 1/a - 1; "
                  "'An application to price dynamics' (P <- P exp(s / lambda)); Fig. 1 (mean "
                  "connectivity 0.78); Fig. 2 (returns with exponent 1.5); Fig. 3 (clusters, 2.5)",
        notes="Connectivity is read as the mean degree 2L/N (the source's 'average number of links per "
              "agent', whose critical value c* = 1 is the random-graph percolation point). A new link "
              "may join two agents that are already linked; it then adds to the cluster's links but "
              "not to its size. One engine step runs the iterations up to the next order.",
    ),
    analytic=("herding_parameter", "herding_two_agent_order_share", "herding_return_exponent"),
    verification=(
        _T + "test_two_agents_match_the_exact_chain",
        _T + "test_every_order_comes_from_isolated_agents_when_a_is_one",
        _T + "test_connectivity_rises_with_herding_and_stays_below_one",
        _T + "test_order_sizes_have_the_fat_tail_of_figure_2",
    ),
)

HERDING_SPECS = (HERDING,)
