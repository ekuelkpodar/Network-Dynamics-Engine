"""Specification of the coherent-noise model of batch B02 (PM-379, engine E1,
no given network).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import CoherentNoiseRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b02_coherent.py::"

COHERENT = ModelSpec(
    id="PM-379", name="Coherent-noise model", engine="E1",
    summary="Many agents each withstand stress up to their own threshold. At every step a common "
            "random stress hits all of them at once, and every agent whose threshold is below it "
            "gives way and gets a new threshold; a small share of agents also get new thresholds "
            "at random. The number that give way at once has a power-law size distribution.",
    rule=CoherentNoiseRule(agents_param="N", renewal_param="f", stress_param="sigma", types_param="M"),
    variants={"gaussian": CoherentNoiseRule(agents_param="N", renewal_param="f", stress_param="sigma",
                                            types_param="M", stress="gaussian")},
    substrates=("none",),
    params=(
        ParamSpec(name="N", symbol="N", meaning="number of agents", lower=1.0, default=10_000.0,
                  default_origin="chosen",
                  default_reason="the source computes N = infinity directly; 10^4 agents resolve "
                                 "avalanches from about N sigma f = 0.5 agent up"),
        ParamSpec(name="f", symbol="f", meaning="fraction of agents given new thresholds at random at "
                  "every step (rounded to a whole number of agents)", lower=0.0, upper=1.0,
                  default=0.001, default_origin="source", source_symbol="f",
                  default_reason="Newman, Sneppen 1996, Figs. 1 and 2: f = 10^-3"),
        ParamSpec(name="sigma", symbol="σ", meaning="scale of the stress distribution", lower=0.0,
                  default=0.05, default_origin="source", source_symbol="σ",
                  default_reason="Newman, Sneppen 1996, Figs. 1 and 2: σ = 1/20"),
        ParamSpec(name="M", symbol="M", meaning="number of independent types of stress (and of "
                  "thresholds per agent)", lower=1.0, default=1.0, default_origin="source",
                  source_symbol="M",
                  default_reason="Newman, Sneppen 1996, Sec. IV: M = 1 is the model of Sec. I"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.54.6226",
        implemented_from="M. E. J. Newman, K. Sneppen, 'Avalanches, scaling and coherent noise', "
                         "Phys. Rev. E 54, 6226 (1996): the authors' version arXiv:cond-mat/9606066v1 "
                         "(all pages read)",
        url="https://arxiv.org/pdf/cond-mat/9606066",
        read="full",
        locations="Sec. I (steps 1 and 2); Eq. (2) (exponential stresses); Sec. II (Gaussian "
                  "stresses; Eqs. 3 to 11); Sec. IV (M types of stress); Figs. 1 and 2 (f = 10^-3, "
                  "σ = 1/20)",
        notes="The 'Gaussian' stresses are read as the density proportional to exp(-(η/σ)^2) on η ≥ 0, "
              "the q = 2 case of the source's exp(-(η/σ)^q). With M types of stress, M independent "
              "stress levels are drawn at every step and an agent gives way if any of its thresholds "
              "is below the stress of its type; the source does not say how the M stresses are "
              "drawn. The fraction f is rounded to a whole number of agents. Not built: the lattice "
              "version that also removes neighbours, which the source only mentions.",
    ),
    analytic=("coherent_threshold_density", "coherent_source_threshold_density",
              "coherent_mean_avalanche_full_renewal", "coherent_taa_avalanche_density"),
    verification=(
        _T + "test_full_renewal_gives_the_exact_mean_avalanche",
        _T + "test_threshold_density_matches_the_balance_of_eq_5",
        _T + "test_avalanches_follow_the_power_law_of_figure_1",
        _T + "test_more_types_of_stress_act_independently",
    ),
)

COHERENT_SPECS = (COHERENT,)
