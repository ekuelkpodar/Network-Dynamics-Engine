"""Specification of the leaky competing accumulator of batch B09
(PM-327, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import LeakyAccumulatorRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b09_lca.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("alternatives", "rho_correct", "rho_other", "leak",
                                                "inhibition", "noise", "dt_tau", "threshold",
                                                "background", "onset")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper, default=default,
                     default_origin=origin, default_reason=reason, **extra)


LCA = ModelSpec(
    id="PM-327", name="Leaky competing accumulator", engine="E4",
    summary="Each choice gets an accumulator that gathers noisy evidence for it, forgets a little of "
            "what it has gathered, and holds the others down. The choice is made when one accumulator "
            "runs away from the rest, so leak and inhibition together set both how fast and how well "
            "the decision is made.",
    rule=LeakyAccumulatorRule(**_R),
    variants={"linear": LeakyAccumulatorRule(**_R, linear=True),
              "most-minus-next": LeakyAccumulatorRule(**_R, difference_criterion=True)},
    substrates=("none",),
    params=(
        _p("alternatives", "N", "number of competing accumulators, one per choice", 2.0,
           "two alternatives, the case of Sections 3-5", origin="source", lower=2.0, upper=64.0),
        _p("rho_correct", "rho_c", "mean input to the accumulator for the correct choice", 1.0,
           "rho_c = 1 in the Hick's law simulations", origin="source", upper=100.0),
        _p("rho_other", "rho_i", "mean input to each of the other accumulators", 0.2,
           "rho_i = 0.2, the more confusable of the two values used for Hick's law", origin="source",
           upper=100.0),
        _p("leak", "k", "net leakage of each accumulator (lambda - alpha of Eq. 3)", 0.5,
           "k = 0.5, the Hick's law value; Section 3 uses k = 0.2 instead", origin="source",
           upper=100.0),
        _p("inhibition", "beta", "weight with which each accumulator inhibits the others", 0.2,
           "beta = 0.2, the Hick's law value", origin="source", upper=100.0),
        _p("noise", "sigma", "standard deviation of the Gaussian noise on each accumulator", 0.38,
           "sigma = 0.38, the Hick's law value", origin="source", upper=100.0),
        _p("dt_tau", "dt/tau", "Euler step, as a fraction of the time scale tau", 0.1,
           "dt/tau = 0.1 throughout the source (footnote 3)", origin="source", upper=0.5),
        _p("threshold", "theta", "response criterion; zero leaves the choice to the end of the run",
           0.35, "a criterion that the default parameters reach in a few tens of steps, as in Fig. 23; "
           "the source tunes it per set size to hold accuracy fixed", upper=100.0),
        _p("background", "I_0", "input every unit receives before the stimulus arrives", 0.2,
           "I_0 = 0.2, the background of Fig. 1", origin="source", upper=100.0),
        _p("onset", "t_on", "steps of background input before the stimulus", 0.0,
           "no background phase by default, since Sections 3-5 start their trials at the stimulus; "
           "Fig. 1 applies the stimulus at t = 1, which is ten steps", upper=10000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1037/0033-295x.108.3.550",
        implemented_from="M. Usher and J. L. McClelland, 'On the time course of perceptual choice: the "
                         "leaky competing accumulator model', Psychological Review 108 (2001) 550-592, "
                         "the first author's copy at Tel Aviv University",
        url="https://people.socsci.tau.ac.il/mu/usherlab/files/2014/03/m5.pdf",
        read="full",
        locations="Section 2: the accumulator equations (Eqs. 1-4) and Fig. 1; Section 3: the "
                  "two-alternative reduction and the Ornstein-Uhlenbeck results (Eqs. 5-11, Fig. 2); "
                  "the Hick's law section (its simulation parameters and Fig. 23)",
        notes="The accumulator dynamics, the truncation at zero, the linear form of Eq. 3 and the "
              "most-minus-next criterion are built. The fits to the authors' own experiments "
              "(Tables 1-4), which need their data, and the response-time distributions of the later "
              "sections are not built.",
    ),
    analytic=("lca_net_leak", "lca_mean", "lca_spread", "lca_dprime", "lca_asymptotic_dprime",
              "lca_accuracy", "lca_steady_activation"),
    verification=(
        _T + "test_difference_follows_the_ornstein_uhlenbeck_process",
        _T + "test_balanced_leak_and_inhibition_give_a_diffusion",
        _T + "test_accuracy_follows_the_time_accuracy_function",
        _T + "test_lateral_inhibition_of_figure_1",
        _T + "test_hicks_law",
        _T + "test_truncation_keeps_the_same_winner",
    ),
)

LCA_SPECS = (LCA,)
