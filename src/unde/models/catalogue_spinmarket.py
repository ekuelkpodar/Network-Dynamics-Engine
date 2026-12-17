"""Specification of the spin model of markets of batch B02 (PM-451, engine
E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, SpinMarketRule

_T = "tests/verification/test_b02_spinmarket.py::"

SPIN_MARKET = ModelSpec(
    id="PM-451", name="Spin model of markets", engine="E1",
    summary="Traders are buyers or sellers. Each copies its neighbours but also feels a pull from the "
            "whole market: traders in the majority want to join the minority. The clash between the "
            "two pulls gives calm bubble phases broken by turbulent bursts, with fat-tailed returns "
            "and clustered volatility.",
    rule=SpinMarketRule(coupling_param="J", global_param="alpha", temperature_param="T"),
    variants={"instant": SpinMarketRule(coupling_param="J", global_param="alpha", temperature_param="T",
                                        strategy="instant")},
    params=(
        ParamSpec(name="J", symbol="J", meaning="coupling to each neighbour", default=1.0,
                  default_origin="source", source_symbol="J",
                  default_reason="Bornholdt 2001, Fig. 1: J = 1"),
        ParamSpec(name="alpha", symbol="α", meaning="coupling to the overall magnetisation", lower=0.0,
                  default=4.0, default_origin="source", source_symbol="α",
                  default_reason="Bornholdt 2001, Fig. 1: α = 4 (Figs. 3 and 4 use α = 8)"),
        ParamSpec(name="T", symbol="T", meaning="temperature (noise); 1/T is beta", lower=0.0,
                  default=1.5, default_origin="source", source_symbol="T",
                  default_reason="Bornholdt 2001, Fig. 1: T = 1/β = 1.5 (Figs. 3 and 4 use T = 1)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1142/s0129183101001845",
        implemented_from="S. Bornholdt, 'Expectation bubbles in a spin model of markets: "
                         "intermittency from frustration across scales', Int. J. Mod. Phys. C 12, "
                         "985 (2001): the author's version arXiv:cond-mat/0105224v2 (all pages read)",
        url="https://arxiv.org/pdf/cond-mat/0105224",
        read="full",
        locations="Eqs. (1) to (4); text after Fig. 1 (32 x 32 lattice, random serial heat bath, "
                  "strategy updated after each spin, T = 1.5, J = 1, α = 4); Figs. 2 to 5",
        notes="The source uses a 32 x 32 square lattice; here any network without link weights can "
              "be given, and J couples each node to its neighbours. The starting spins and "
              "strategies are not given in the source; here both are drawn at random. The return "
              "ln M(t) - ln M(t-1) is taken of |M| between sweeps, and set to 0 when M is 0 at "
              "either end. In the 'instant' variant (Eq. 4) the chartists reported are the traders "
              "in the minority.",
    ),
    analytic=("spin_market_critical_temperature", "spin_market_ising_magnetization"),
    verification=(
        _T + "test_without_the_global_coupling_it_is_the_ising_model",
        _T + "test_strategies_follow_the_majority_rule_of_eq_3",
        _T + "test_returns_are_fat_tailed_with_clustered_volatility",
        _T + "test_chartists_come_with_volatility",
    ),
)

SPIN_MARKET_SPECS = (SPIN_MARKET,)
