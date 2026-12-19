"""Specification of polar auxin transport of batch B09 (PM-546, engine
E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import AuxinTransportRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b09_auxin.py::"
_KEYS = ("cells", "passive", "active", "total_pin", "level", "spread", "step")
_R: dict[str, Any] = {f"{k}_param": k for k in _KEYS}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


AUXIN = ModelSpec(
    id="PM-546", name="Polar auxin transport", engine="E4",
    summary="Each cell pumps the hormone auxin towards whichever neighbour already holds the "
            "most of it, so a cell that is slightly ahead draws yet more from around it. From a "
            "nearly even start the hormone gathers into evenly spaced peaks, which is where the "
            "next leaves and flowers of a shoot will grow.",
    rule=AuxinTransportRule(**_R),
    variants={"square-sheet": AuxinTransportRule(**_R, grid=True),
              "no-carrier": AuxinTransportRule(**_R, no_active=True)},
    substrates=("none",),
    params=(
        _p("cells", "-", "cells in the periodic row, or the side of the square sheet", 40.0,
           "long enough to hold several peaks at the default strengths; the source does not say "
           "how many cells Fig. 3 uses", lower=3.0),
        _p("passive", "D", "strength of passive transport", 0.25,
           "a ratio D / TP of 0.25, inside the patterning range the source reports and one of "
           "the values its Fig. 3 scans"),
        _p("active", "T", "strength of the carrier-mediated active transport", 1.0,
           "the source reduces the model to the single ratio D / TP, so this only sets the time "
           "scale", "source"),
        _p("total_pin", "P", "total PIN1 per cell, membrane and interior together", 1.0,
           "the source takes the total to be the same in every cell and sets the maximal "
           "membrane concentration to one", "source"),
        _p("level", "A", "auxin concentration of the homogeneous fixed point", 1.0,
           "the source starts its simulations at an auxin concentration of one", "source"),
        _p("spread", "-", "how far the starting concentrations stray from that level", 0.001,
           "the [0.999, 1.001] of Fig. 3", "source"),
        _p("step", "dt", "time the clock advances in one step, taken in stable pieces", 1.0,
           "sets the reporting interval only, since the engine sub-divides it for stability"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.0509839103",
        implemented_from="H. Jonsson, M. G. Heisler, B. E. Shapiro, E. M. Meyerowitz and "
                         "E. Mjolsness, 'An auxin-driven polarized transport model for "
                         "phyllotaxis', Proc. Natl. Acad. Sci. USA 103 (2006) 1633-1638, a copy "
                         "held on a Swarthmore College course page",
        url="https://www.sccs.swarthmore.edu/users/08/bblonder/phys120/docs/jonsson.pdf",
        read="full",
        locations="Eq. 1 with the equilibrium polarization of the linear feedback, the "
                  "one-dimensional simulations of Fig. 3, the linear stability threshold "
                  "D / TP = 0.5, and the polarity reversal of Fig. 6",
        notes="Eq. 1 with the equilibrium PIN1 polarization, on a periodic row and on a square "
              "sheet, the linear stability of the homogeneous fixed point and the wavelength of "
              "its fastest-growing mode are built. The detailed chemiosmotic transport model of "
              "Eq. 3, the PIN1 cycling model of Eq. 4 with its Hill feedback, and the growing "
              "shoot with its mechanical model are not: the paper prints none of those "
              "equations, which are in supporting methods held on the publisher's site, and the "
              "confocal template they are fitted to is not published with the text.",
    ),
    analytic=("unde.analytic_auxin.growth_rate",
              "unde.analytic_auxin.is_unstable",
              "unde.analytic_auxin.fastest_wavenumber",
              "unde.analytic_auxin.peak_spacing",
              "unde.analytic_auxin.polarisation"),
    verification=(
        f"{_T}test_auxin_is_conserved",
        f"{_T}test_the_fixed_point_turns_unstable_at_half",
        f"{_T}test_peaks_stand_further_apart_as_passive_transport_grows",
        f"{_T}test_the_pattern_grows_at_the_wavelength_predicted",
        f"{_T}test_without_the_carrier_nothing_patterns",
        f"{_T}test_polarity_reverses_between_an_old_and_a_new_peak",
    ),
)

AUXIN_SPECS = (AUXIN,)
