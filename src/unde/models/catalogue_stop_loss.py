"""Specification of Osler's stop-loss price cascades of batch B04 (PM-480,
engine E2).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SourceRef, StopLossCascadeRule

_T = "tests/verification/test_b04_stop_loss.py::"
_R: dict[str, Any] = {"shock_param": "sigma", "impact_param": "lam", "density_param": "D",
                      "ratio_param": "rho", "lifetime_param": "L"}

STOP_LOSS = ModelSpec(
    id="PM-480", name="Stop-loss price cascade", engine="E2",
    summary="Traders leave orders with their bank to buy or sell a currency when its price reaches a "
            "chosen level. Stop-loss orders buy when the price rises to the level (or sell when it falls), "
            "so executing them pushes the price further the same way and can reach the next cluster of "
            "stop-loss orders: a price cascade. Take-profit orders do the opposite and slow the move. "
            "Orders cluster at and around round numbers.",
    rule=StopLossCascadeRule(**_R),
    substrates=("none",),
    variants={"stop-loss": StopLossCascadeRule(**_R, orders="stop-loss"),
              "take-profit": StopLossCascadeRule(**_R, orders="take-profit"),
              "uniform": StopLossCascadeRule(**_R, clustering="uniform")},
    params=(
        ParamSpec(name="sigma", symbol="sigma", meaning="s.d. of the price shock each minute, in points",
                  lower=0.0, default=3.0, default_origin="chosen",
                  default_reason="the source reports no minute-by-minute volatility in points; three points "
                                 "makes a round number (every 50 points) a frequent event"),
        ParamSpec(name="lam", symbol="lambda", meaning="price impact: points the price moves per order of net "
                                                       "buying executed in the minute before",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source gives no impact per order; one point per order makes the "
                                 "feedback of executed orders comparable to the shocks"),
        ParamSpec(name="D", symbol="D", meaning="take-profit orders resting at a price level, on average",
                  lower=0.0, upper=100.0, default=2.0, default_origin="chosen",
                  default_reason="the source's order book data give shares by price ending, not numbers per "
                                 "level"),
        ParamSpec(name="rho", symbol="rho", meaning="stop-loss orders per take-profit order",
                  lower=0.0, upper=100.0, default=0.72, default_origin="source",
                  default_reason="Appendix: rho, the value of executed stop-loss buys over executed "
                                 "take-profit sells, 'is 72 percent in the original orders dataset'"),
        ParamSpec(name="L", symbol="L", meaning="mean life of a resting order, in minutes", lower=1.0,
                  default=60.0, default_origin="chosen",
                  default_reason="the source does not give how long orders rest; an hour keeps the book "
                                 "near its average between cascades"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.jimonfin.2004.12.002",
        implemented_from="C. L. Osler, 'Stop-loss orders and price cascades in currency markets', Federal "
                         "Reserve Bank of New York Staff Report No. 150 (June 2002), the author's working "
                         "paper of the J. Int. Money Finance 24, 219-241 (2005) article (all pages read)",
        url="https://doi.org/10.1016/j.jimonfin.2004.12.002",
        read="full",
        locations="Introduction (price cascades, waves of stop-loss orders); Sec. I.A (order clustering, "
                  "Table III shares); Sec. I.C (fat tails); Sec. II (crossing test, MVR and MVA); Secs. III-IV "
                  "(take-profit reversals, stop-loss against take-profit responses); Appendix (expected net "
                  "price-contingent order flow)",
        notes="Read from the author's staff report; the registry cites the journal article. The source is "
              "empirical: it states the cascade mechanism in words and tests it on minute quotes. The "
              "order book, the normal shocks and the linear price impact one minute later are chosen here; "
              "the clustering shares (10% at endings 00, 3% at other endings in 0, 2% at endings in 5; "
              "stop-loss buys 14.3% at 01-10, 6.9% at 90-99 and 3.8% at 00) and rho = 0.72 are the "
              "source's. Shares not stated are spread in proportion to the take-profit clustering.",
    ),
    analytic=("osler_shares", "osler_net_flow", "osler_crossing_moves", "osler_kurtosis"),
    verification=(
        _T + "test_clustering_shares_of_section_one",
        _T + "test_appendix_net_order_flow",
        _T + "test_stop_losses_speed_trends_after_round_numbers",
        _T + "test_take_profits_stop_trends_at_round_numbers",
        _T + "test_stop_losses_fatten_the_tails",
    ),
)

STOP_LOSS_SPECS = (STOP_LOSS,)
