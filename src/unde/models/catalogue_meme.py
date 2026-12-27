"""Specification of the message mutation cascade of batch B12 (PM-348, engine E6).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import MemeMutationRule, ModelSpec, SourceRef
from ._b12 import p, wiring

_T = "tests/verification/test_b12_meme.py::"
_R = wiring("mutation", "fitness_spread", "copies", "steps")

MEME = ModelSpec(
    id="PM-348", name="Message mutation cascade", engine="E6",
    summary="A copy-and-paste status message spreads from person to person. Most people "
            "copy it exactly, but now and then someone changes it, and the new version "
            "spreads in its own right. This is a Yule process: popular versions get copied "
            "more, so a few versions collect most copies and the sizes follow a power law, "
            "unless the message mutates so often that no version gets far ahead.",
    rule=MemeMutationRule(**_R),
    substrates=("none",),
    params=(
        p("mutation", "mu", "share of copies that change the message", 0.11,
          "0.11, the rate of the source's example meme ('No one should die because they "
          "cannot afford health care')", origin="source", upper=1.0),
        p("fitness_spread", "sigma_f", "spread of the variants' fitness around 1 (0: all "
          "equally catchy)", 0.0, "zero, the plain Yule process; the source also simulates "
          "normally distributed fitness without giving its spread", upper=10.0),
        p("copies", "N", "copies made", 100000.0, "a hundred thousand; the source asks for "
          "over 1,000 variants before trusting a Gini coefficient", lower=1.0, upper=1e8),
        p("steps", "steps", "recording points, spaced on a log scale", 60.0, "sixty",
          lower=2.0, upper=1e4),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/2835776.2835827",
        implemented_from="L. A. Adamic, T. M. Lento, E. Adar and P. C. Ng, 'Information "
                         "evolution in social networks', WSDM 2016, 473-482",
        url="https://arxiv.org/abs/1402.6792v1",
        read="full",
        locations="'Population genetics of memes' (Eqs. 1-2, Figs. 3-4) for the Yule process, "
                  "the Gini relations and the simulations; Methods for the 1,000-variant "
                  "threshold",
        substitute=False,
        notes="Built from arXiv 1402.6792v1 (February 2014), an earlier preprint of the WSDM "
              "2016 paper; Ekue approved this source on 2026-12-26. Eq. 1 as printed is "
              "P(Y >= y) = r Gamma(1+r) Gamma(y)/Gamma(y+1+r) with r = mu/(1 - mu), which "
              "neither equals 1 at y = 1 nor gives the source's own limit 1/(y(y+1)) as mu "
              "-> 0; read here as the Yule-Simon share P(Y = y) with 1 + r in place of r, "
              "which gives both and the source's Eq. 2. The spread of the normal fitness in "
              "Fig. 4 is not printed (chosen 0.3 in the check). Reproduced: the variant-size "
              "law, the y^-(1+r) tail, G = (1 - mu)/(1 + mu) for small mu, simulated G "
              "between that curve and 1 - mu at every mu, and variable fitness raising G. "
              "Not built: the Facebook data, the diffusion trees, and the political "
              "selection of variants.",
    ),
    analytic=("yule_size_pmf", "yule_tail_exponent", "yule_gini", "nonviable_gini"),
    verification=(
        _T + "test_variant_sizes_follow_the_yule_law",
        _T + "test_tail_exponent_of_eq_2",
        _T + "test_gini_lies_between_the_two_curves",
        _T + "test_variable_fitness_raises_inequality",
    ),
)

MEME_SPECS = (MEME,)
