"""Specification of the predictive-coding hierarchy of batch B09
(PM-434, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, PredictiveCodingRule, SourceRef

_T = "tests/verification/test_b09_predcode.py::"
_KEYS = ("level1_units", "level2_units", "patch", "modules", "offset", "noise", "top_noise",
         "prior1", "prior2", "weight_decay", "learning_rate", "learning_decay",
         "inputs_per_decay", "learning_step", "rate", "window_width", "image_size",
         "lines_per_image", "images")
_R: dict[str, Any] = {f"{k}_param": k for k in _KEYS}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


PREDCODE = ModelSpec(
    id="PM-434", name="Predictive coding hierarchy", engine="E4",
    summary="Each level of a visual hierarchy tries to guess what the level below it is seeing, "
            "and only what the guess gets wrong is passed upwards. Neurons that carry that "
            "residual answer a short bar strongly and a long one hardly at all, because a long "
            "bar is what the level above expects, which is how the model explains endstopping "
            "and other effects that reach beyond the classical receptive field.",
    rule=PredictiveCodingRule(**_R),
    variants={"no-feedback": PredictiveCodingRule(**_R, no_feedback=True),
              "lateral-weights": PredictiveCodingRule(**_R, lateral=True)},
    substrates=("none",),
    params=(
        _p("level1_units", "-", "responses r in each level-1 module", 32.0,
           "the 32 feedforward neurons of each level-1 module", "source", lower=1.0),
        _p("level2_units", "-", "responses r_h in the level-2 module", 128.0,
           "the 128 feedforward neurons of the level-2 module", "source", lower=1.0),
        _p("patch", "-", "width of the window each level-1 module sees, in pixels", 16.0,
           "the 16 by 16 level-1 receptive field", "source", unit="pixel", lower=1.0),
        _p("modules", "-", "level-1 modules under the one level-2 module", 3.0,
           "the three level-1 modules of Fig. 1c", "source", lower=1.0),
        _p("offset", "-", "horizontal offset between neighbouring windows", 5.0,
           "the patches are offset by 5 pixels horizontally, giving the 16 by 26 level-2 "
           "receptive field", "source", unit="pixel", lower=1.0),
        _p("noise", "sigma^2", "variance of the bottom-up noise n, which weighs the residual "
           "from the level below by its inverse", 1.0, "the sigma^2 = 1 of the Methods",
           "source"),
        _p("top_noise", "sigma_td^2", "variance of the top-down noise n_td", 10.0,
           "the sigma_td^2 = 10 of the Methods", "source"),
        _p("prior1", "alpha", "Gaussian prior on the level-1 responses, g(r) = alpha sum r^2",
           1.0, "the alpha = 1 the Methods give for level 1", "source"),
        _p("prior2", "alpha_h", "Gaussian prior on the level-2 responses", 0.05,
           "the alpha = 0.05 the Methods give for level 2", "source"),
        _p("weight_decay", "lambda", "Gaussian prior on the bases, h(U) = lambda sum U^2", 0.02,
           "the lambda = 0.02 of the Methods", "source"),
        _p("learning_rate", "k2", "starting rate of the learning rule of Eq. 9", 1.0,
           "the Methods set k2 to one at the start", "source"),
        _p("learning_decay", "-", "factor the learning rate is divided by", 1.015,
           "the Methods divide k2 by 1.015", "source", lower=1.0),
        _p("inputs_per_decay", "-", "training inputs between one division and the next", 40.0,
           "the Methods divide k2 after every 40 training inputs", "source", lower=1.0),
        _p("learning_step", "dt", "time step of the learning rule, and of Eq. 8 where that is "
           "integrated", 0.1,
           "the source gives rates rather than a step, and this is the largest step at which the "
           "learning stays stable at the default sizes"),
        _p("rate", "k1", "rate of descent of Eqs. 7 and 8", 0.5,
           "the k1 = 0.5 of the Methods; it affects only the lateral variant here, since the "
           "other variants solve Eq. 7 for its stationary point", "source"),
        _p("window_width", "-", "width of the Gaussian weighting profile on the input arbor",
           5.0, "the Methods say only that the arbor is weighted by a Gaussian profile, so this "
           "width, about a third of the window, is a choice", unit="pixel"),
        _p("image_size", "-", "width of a training image", 96.0,
           "wide enough for the 26-pixel level-2 window and the 26-pixel probe bars, and for "
           "the correlations of Fig. 4 to be measured", unit="pixel", lower=1.0),
        _p("lines_per_image", "-", "straight edges drawn on each training image", 12.0,
           "enough that every window sees oriented structure; the source trains on photographs "
           "it reproduces only as figures", lower=1.0),
        _p("images", "-", "training images", 5.0,
           "the five natural images of Fig. 2a", "source", lower=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/4580",
        implemented_from="R. P. N. Rao and D. H. Ballard, 'Predictive coding in the visual "
                         "cortex: a functional interpretation of some extra-classical "
                         "receptive-field effects', Nature Neuroscience 2 (1999) 79-87, the copy "
                         "on the author's university page",
        url="https://www.cs.utexas.edu/~dana/nn.pdf",
        read="full",
        locations="The hierarchical generative model and the optimisation function of the "
                  "Methods (Eqs. 3 to 6), the response dynamics and learning rule (Eqs. 7 to 9), "
                  "the simulation parameters, the endstopping results of Figs. 3 and 5, and the "
                  "correlation analysis of Fig. 4",
        notes="The generative model, the optimisation function, the response dynamics in both "
              "the form of Eq. 7 and the lateral form of Eq. 8, the learning rule of Eq. 9 with "
              "its decaying rate, the endstopping measure of Fig. 5b and the oriented-energy "
              "correlation analysis of Fig. 4 are built, on images this engine draws itself. "
              "The sigmoidal generative model with the kurtotic prior of Eq. 6, which serves "
              "Fig. 2d and the extra-classical surround effects of Fig. 6, and the temporal "
              "prediction the Methods mention but do not use, are not built.",
    ),
    analytic=("unde.analytic_predcode.optimisation_function",
              "unde.analytic_predcode.response_gradient",
              "unde.analytic_predcode.lateral_gradient",
              "unde.analytic_predcode.response_fixed_point",
              "unde.analytic_predcode.basis_gradient",
              "unde.analytic_predcode.learning_rate",
              "unde.analytic_predcode.endstopping",
              "unde.analytic_predcode.oriented_correlation"),
    verification=(
        f"{_T}test_the_fixed_point_is_where_equation_7_stops",
        f"{_T}test_the_lateral_form_is_the_same_dynamics",
        f"{_T}test_learning_lowers_the_optimisation_function",
        f"{_T}test_error_neurons_are_endstopped",
        f"{_T}test_weighting_the_prediction_sharpens_endstopping",
        f"{_T}test_correlations_run_along_the_dominant_orientation",
    ),
)

PREDCODE_SPECS = (PREDCODE,)
