"""Specification of the latent order book of batch B10 (PM-569, engine
E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import LatentBookRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b10_llob.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "diffusion", "current", "cancellation", "intensity", "duration", "probe", "span",
    "cells", "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str,
       origin: str = "chosen", unit: str | None = None, lower: float = 0.0,
       upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


LLOB = ModelSpec(
    id="PM-569", name="Latent order book (reaction-diffusion)", engine="E4",
    summary="Why buying twice as much moves the price by only about forty percent more. "
            "The orders that would be placed if the price moved are treated as a density on "
            "the price axis: buy intentions below the price, sell intentions above it, "
            "drifting as their owners change their minds, cancelled after a while, replaced "
            "by new ones, and annihilating in pairs where they meet, which is a trade. That "
            "leaves almost no liquidity right at the price and a book that grows linearly "
            "away from it, and a large order eating into a linear book moves the price by the "
            "square root of its size. The same picture says what happens after the order "
            "stops, and why turning it round is expensive.",
    rule=LatentBookRule(**_R),
    variants={"reversal": LatentBookRule(**_R, reversal=True),
              "front_loaded": LatentBookRule(**_R, front_loaded=True)},
    substrates=("none",),
    params=(
        _p("diffusion", "D", "diffusion constant of the latent orders along the price axis",
           1.0, "one, which sets the unit of price: the source works throughout in units of "
           "the diffusion constant and the current, and plots everything against "
           "sqrt(D t)", unit="price^2/day", lower=1e-9, upper=1e9),
        _p("current", "J", "volume transacted per unit time in the stationary book", 1.0,
           "one, which with the diffusion constant above sets the unit of volume and makes "
           "the latent liquidity L = J / D one as well", unit="volume/day", lower=1e-9,
           upper=1e12),
        _p("cancellation", "nu", "rate at which a latent order is cancelled", 4.0,
           "four a day, which puts the memory of the book at a few hours and the width of "
           "its linear region at half a price unit, the order of magnitude the source argues "
           "for; the locally linear limit the paper works in is the limit of this rate going "
           "to zero, so it enters the run only through the stationary shape it is compared "
           "against", unit="1/day", lower=1e-9, upper=1e9),
        _p("intensity", "m_0/J", "meta-order's trading rate, as a multiple of the current",
           10.0, "ten, the largest of the three rates the source's Figs. 3 and 5 are drawn "
           "for, and well into the non-linear regime where the impact stops depending on the "
           "rate", origin="source", lower=1e-6, upper=1e6),
        _p("duration", "T", "how long the meta-order is executed for", 0.1,
           "a tenth of a day, about an hour, which is the scale the source says the locally "
           "linear picture is good for", unit="day", lower=1e-9, upper=1e3),
        _p("probe", "q", "volume the bid and the ask are quoted for", 0.01,
           "a hundredth of a volume unit, a thousandth of the meta-order, which is the ratio "
           "the source's Fig. 4 uses", origin="source", lower=1e-12, upper=1e12),
        _p("span", "span", "half-width of the integrated book, either side of the price", 6.0,
           "six price units, several times the furthest the price travels and wide enough "
           "that the boundary is still the stationary linear book", unit="price", lower=1e-6,
           upper=1e6),
        _p("cells", "n", "cells the book is integrated on", 1200.0,
           "1200, a cell every hundredth of a price unit, which is a hundredth of the impact "
           "the default meta-order has", lower=16.0, upper=1e6),
        _p("step", "dt", "integration step", 2e-5,
           "two hundred-thousandths of a day, under half the explicit diffusion limit at "
           "this resolution", unit="day", lower=1e-12, upper=1.0),
        _p("block", "block", "time between recorded rows", 0.025,
           "a quarter of the meta-order's duration", unit="day", lower=1e-12, upper=1e3),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1080/14697688.2015.1040056",
        implemented_from="J. Donier, J. Bonart, I. Mastromatteo and J.-P. Bouchaud, 'A fully "
                         "consistent, minimal model for non-linear market impact', "
                         "arXiv:1412.0141v4, the authors' version of the Quantitative "
                         "Finance 15 (2015) 1109-1121 paper",
        url="https://arxiv.org/abs/1412.0141",
        read="full",
        locations="Section II for the reaction-diffusion equations of the latent book (Eqs. "
                  "1-a, 1-b) and the price condition of Eq. 1, Section III for the linear "
                  "equation in phi (Eq. 2) and the stationary shape of Eq. 4, Section IV for "
                  "the locally linear limit (Eqs. 5-6), the meta-order equation of Eq. 7, "
                  "the self-consistent price of Eq. 9, the propagator limit of Eq. 10 and "
                  "the volume-weighted quotes of Eq. 11, Section V and Fig. 2 for the "
                  "amplitude of Eq. 12 and the square-root law of Eq. 15, Section VI with "
                  "Figs. 3, 4 and 6 for the decay of Eq. 17 and the reversal, Section VII "
                  "for the path independence of Eq. 19, and Section VIII for the absence of "
                  "price manipulation",
        notes="The book is integrated as the source's own footnote 6 recommends -- Eq. 7 "
              "stepped forward with a point source at the price, rather than the integral "
              "equation of Eq. 9 solved -- so the run gives a price for any schedule, not "
              "only a constant rate. Reproduced: the amplitude of Eq. 12, whose fixed point "
              "runs from the propagator value m_0 / (J sqrt(pi)) at a slow rate to sqrt(2 "
              "m_0 / J) at a fast one, which is the whole of the source's Fig. 2 left panel; "
              "the square-root growth of the price during execution, measured here to within "
              "a percent of the Eq. 12 amplitude at rates of a tenth and of one times the "
              "current and within two percent at ten times it; the decay of Eq. 17 after the "
              "meta-order ends, to within two percent at a slow rate; the asymmetry of the "
              "quotes of Eq. 11, which a fast meta-order leaves with far less volume behind "
              "the price than in front of it; and the non-negative cost of Section VIII on "
              "the reversed round trip. Three gaps. Section VI says a reversed meta-order "
              "brings the price back a quarter of the duration after the reversal in the "
              "propagator limit; its own Eq. 10 gives a third of the duration instead, which "
              "is what the run measures, 0.344 of it at a rate of a tenth, so the printed "
              "quarter looks like a slip. The fast-rate reversal time of the same section, T "
              "/ (2 m_0 / J), is not reproduced: at rates of a hundred and above the price "
              "moves several cells a step and the explicit scheme can no longer follow it, "
              "so the measured amplitude is already six percent low there and the reversal "
              "time is meaningless; that claim is untested here rather than contradicted. "
              "The path independence of Eq. 19 is approached but not reached: a front-loaded "
              "schedule of the same volume ends seven percent below the uniform one at a "
              "rate of ten and five percent below it at thirty, which is the size of the "
              "correction of order J / m that Eq. 18 carries. Not built: the "
              "appendices -- the alternative drift models of Appendix A and the Ito "
              "correction to the diffusion constant, the deposition profiles of Appendix B, "
              "the short-time analysis of Appendix C and the systematic corrections of "
              "Appendix D -- the informational component of Section IX, and the finite "
              "reaction rate, whose limit of infinity is assumed throughout.",
    ),
    analytic=("llob_width", "llob_deposition", "llob_liquidity", "llob_stationary_shape",
              "llob_amplitude", "llob_impact", "llob_impact_limits",
              "llob_propagator_impact", "llob_decay", "llob_path_impact",
              "llob_volume_price", "llob_reversal_time"),
    verification=(
        _T + "test_the_amplitude_interpolates_between_the_two_regimes",
        _T + "test_the_price_grows_as_the_square_root_of_the_time",
        _T + "test_the_impact_grows_as_the_square_root_of_the_volume",
        _T + "test_the_impact_decays_as_the_propagator_says",
        _T + "test_a_front_loaded_schedule_ends_at_the_same_impact",
        _T + "test_a_reversed_meta_order_finds_no_liquidity_behind_the_price",
    ),
)

LLOB_SPECS = (LLOB,)
