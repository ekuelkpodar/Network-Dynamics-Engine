"""Specification of the adaptive frequency oscillator of batch B08
(PM-575, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import AdaptiveOscillatorRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b08_adaptosc.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("mu", "eps", "omega_init", "base_freq", "amp1", "amp2",
                                                "amp3", "amp4", "mean", "alpha", "dt")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper, default=default,
                     default_origin=origin, default_reason=reason, **extra)


ADAPTOSC = ModelSpec(
    id="PM-575", name="Adaptive-frequency oscillators", engine="E4",
    summary="An oscillator driven by a rhythm does not just fall into step with it: it shifts its own "
            "natural frequency towards the rhythm, a little on every cycle, and keeps the new frequency "
            "after the rhythm stops. Which beat of a complex input it settles on depends on where it "
            "started.",
    rule=AdaptiveOscillatorRule(**_R),
    variants={"van-der-pol": AdaptiveOscillatorRule(**_R, van_der_pol=True)},
    substrates=("none",),
    params=(
        _p("mu", "mu", "amplitude parameter of the Hopf oscillator", 1.0,
           "mu = 1, as in Sections 3.1 and 3.2", origin="source", upper=100.0),
        _p("eps", "epsilon", "coupling of the input, which is also the learning rate", 0.9,
           "epsilon = 0.9, the value of Figs. 3 and 4; it must stay below 1 for the perturbation "
           "series of Section 2.2", origin="source", upper=1.0),
        _p("omega_init", "omega_0", "frequency the oscillator starts with", 40.0,
           "omega(0) = 40 with an input at 30, as in Section 3.1 and Fig. 2", origin="source",
           unit="rad/s", upper=1000.0),
        _p("base_freq", "omega_F", "base frequency of the periodic input", 30.0,
           "the input F = cos(30 t) of Section 3.1; the components are whole multiples of this",
           origin="source", unit="rad/s", upper=1000.0),
        _p("amp1", "a_1", "amplitude of the input component at the base frequency", 1.0,
           "a single component of unit amplitude, as in Sections 3.1 and 3.2", origin="source",
           upper=10.0),
        _p("amp2", "a_2", "amplitude of the component at twice the base frequency", 0.0,
           "no second component unless the multi-frequency input of Eq. 43 is wanted", upper=10.0),
        _p("amp3", "a_3", "amplitude of the component at three times the base frequency", 0.0,
           "no third component by default", upper=10.0),
        _p("amp4", "a_4", "amplitude of the component at four times the base frequency", 0.0,
           "no fourth component by default", upper=10.0),
        _p("mean", "A_0", "constant part of the input (its zero-frequency component)", 0.0,
           "Section 3.4 centres the input, because a non-zero mean can pull the frequency to zero and "
           "kill the oscillations", origin="source", lower=-10.0, upper=10.0),
        _p("alpha", "alpha", "nonlinearity of the Van der Pol oscillator (that variant only)", 50.0,
           "alpha = 50, the value of Figs. 7 and 8", origin="source", upper=1000.0),
        _p("dt", "dt", "integration step", 0.002,
           "about 80 points per cycle at the default frequencies; the learned frequency changes by "
           "less than 1e-3 when the step is halved", unit="s", upper=0.05),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.physd.2006.02.009",
        implemented_from="L. Righetti, J. Buchli and A. J. Ijspeert, 'Dynamic Hebbian learning in "
                         "adaptive frequency oscillators', Physica D 216 (2006) 269-281, the authors' "
                         "copy in the EPFL Infoscience repository",
        url="https://infoscience.epfl.ch/record/98363",
        read="full",
        locations="Sections 2-4: the Hopf oscillator and the learning rule (Eqs. 1-8, 36-38), the "
                  "perturbation proof of Section 2.2 (Eqs. 9-35, 39-41), the deviation and basin "
                  "boundaries of Section 3.3 (Eqs. 42-44), the adaptive Van der Pol oscillator of "
                  "Section 4.1 (Eqs. 48-53); Figs. 2-4, 7-9 and Table 1",
        notes="The Hopf oscillator and the Van der Pol variant are built, with inputs made of up to "
              "four sine components on a common base frequency plus a constant. The chaotic Lorenz "
              "input of Section 3.4 and the Rayleigh, Fitzhugh-Nagumo and Roessler oscillators of "
              "Section 4.2 are not built. The source integrates with an adaptive "
              "Runge-Kutta-Fehlberg(4, 5) scheme and gives no step size; this engine uses a "
              "fixed-step fourth order scheme.",
    ),
    analytic=("adaptive_osc_first_order", "adaptive_osc_second_order", "adaptive_osc_deviation_rate",
              "adaptive_osc_basin_bounds"),
    verification=(
        _T + "test_learns_the_input_frequency",
        _T + "test_coupling_sets_the_learning_rate",
        _T + "test_second_order_approximation_matches_table_1",
        _T + "test_multi_frequency_basins",
        _T + "test_frequency_is_kept_after_the_input_stops",
        _T + "test_adaptive_van_der_pol",
    ),
)

ADAPTOSC_SPECS = (ADAPTOSC,)
