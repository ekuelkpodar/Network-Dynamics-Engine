"""Specification of model collapse under recursive training (PM-442, engine
E12; registry batch B16, built with batch B15).  Listed in
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelCollapseRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b16_model_collapse.py::"
_R = wiring("samples", "dimension", "states", "ratio", "original")

MODEL_COLLAPSE = ModelSpec(
    id="PM-442", name="Recursive-training model collapse", engine="E12",
    summary="Each new model is trained only on data made by the previous one. Every round "
            "of sampling misses some rare cases, and what is missed is never seen again, "
            "so the tails of the distribution disappear first. Over many generations the "
            "spread itself shrinks to nothing: the models end up producing one thing, and "
            "drift ever further from the original data.",
    rule=ModelCollapseRule(**_R),
    variants={"discrete": ModelCollapseRule(**_R, family="discrete")},
    substrates=("none",),
    params=(
        p("samples", "M", "samples drawn from each generation to fit the next", 100.0,
          "a hundred", lower=2.0, upper=1e7),
        p("dimension", "d", "dimension of the Gaussian (Gaussian family)", 1.0, "one",
          lower=1.0, upper=100.0),
        p("states", "K", "number of states (discrete family)", 20.0, "twenty", lower=2.0,
          upper=1e6),
        p("ratio", "r", "D_0 of the discrete family: probability of state i proportional to "
          "r^i", 0.7, "0.7, so the last states have probability below 1/M", lower=1e-9,
          upper=1.0),
        p("original", "alpha", "share of each generation's sample drawn from the original "
          "data D_0", 0.0, "zero, the setting of the source's theory", origin="source",
          lower=0.0, upper=0.999),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/s41586-024-07566-y",
        implemented_from="I. Shumailov, Z. Shumaylov, Y. Zhao, N. Papernot, R. Anderson and "
                         "Y. Gal, 'AI models collapse when trained on recursively generated "
                         "data', Nature 631 (2024) 755-759",
        url="https://europepmc.org/article/PMC/PMC11269175",
        read="sections",
        locations="Main text: 'What is model collapse?', 'Theoretical intuition' (discrete "
                  "distributions with exact approximation, Theorem 3.1 Gaussian model "
                  "collapse)",
        substitute=False,
        notes="Read from the open-access full text in Europe PMC (PMC11269175, CC BY). Only "
              "the two theoretical settings are built; the language-model, VAE and GMM "
              "experiments and the Supplementary Materials are not. The share of original "
              "data is the registry's 'share of generated data' parameter; the theory "
              "covers only share 0 (REGISTRY_ISSUES 40.C).",
    ),
    verification=(
        _T + "test_discrete_chain_is_absorbed_in_a_delta",
        _T + "test_final_state_has_its_original_probability",
        _T + "test_rare_states_are_lost_first",
        _T + "test_gaussian_variance_collapses_almost_surely",
        _T + "test_expected_wasserstein_distance_grows",
    ),
)

MODEL_COLLAPSE_SPECS = (MODEL_COLLAPSE,)
