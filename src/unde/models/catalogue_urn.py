"""Specification of the urn model with triggering of batch B12 (PM-400, engine E6).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, SourceRef, UrnTriggeringRule
from ._b12 import p, wiring

_T = "tests/verification/test_b12_urn.py::"
_R = wiring("rho", "nu", "eta", "initial", "draws", "steps")

URN = ModelSpec(
    id="PM-400", name="Urn model with triggering", engine="E6",
    summary="A Polya urn whose contents grow when something new happens. Each ball drawn "
            "goes back with extra copies of itself, so familiar things get likelier; a ball "
            "drawn for the first time also brings a handful of brand-new balls into the "
            "urn, so each novelty opens the way to more. The balance between the two sets "
            "how fast new things keep appearing (Heaps' law) and how unequal their "
            "frequencies become (Zipf's law). Labels that group each novelty's offspring "
            "make related novelties come in bursts.",
    rule=UrnTriggeringRule(**_R),
    variants={"semantic": UrnTriggeringRule(**_R, semantic=True)},
    substrates=("none",),
    params=(
        p("rho", "rho", "extra copies returned with each ball drawn (reinforcement)", 10.0,
          "ten, so that with nu = 5 the predicted Heaps exponent nu/rho is 1/2", lower=0.0,
          upper=1e4),
        p("nu", "nu", "brand-new balls added by a novelty, minus one (triggering)", 5.0,
          "five, half of rho", lower=0.0, upper=1e4),
        p("eta", "eta", "weight of balls unrelated to the last one drawn (semantic "
          "variant only; 1 gives back the simple urn)", 0.3, "0.3, the source's value (Fig. 2d)",
          origin="source",
          lower=1e-9, upper=1.0),
        p("initial", "N_0", "distinct balls in the urn at the start", 6.0,
          "nu + 1, as in the source's Figs. 2-3", lower=1.0, upper=1e6),
        p("draws", "N", "number of draws", 100000.0,
          "a hundred thousand, enough for the Heaps slope to settle within a few hundredths "
          "(the source runs 10^7)", lower=1.0, upper=1e8),
        p("steps", "steps", "recording points, spaced on a log scale", 60.0, "sixty",
          lower=2.0, upper=1e4),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/srep05890",
        implemented_from="F. Tria, V. Loreto, V. D. P. Servedio and S. H. Strogatz, 'The "
                         "dynamics of correlated novelties', Sci. Rep. 4 (2014) 5890",
        url="https://doi.org/10.1038/srep05890",
        read="full",
        locations="'A simple generative model' for the urn with triggering, 'A model with "
                  "semantics' for the labelled version, Fig. 1 caption for the Heaps and Zipf "
                  "exponents, Fig. 2 caption for the semantic parameters, Methods for the "
                  "normalized entropy and the reshuffling",
        substitute=False,
        notes="Read from the publisher's JATS full text (Europe PMC, PMC5376195). Its "
              "displayed formulas are images that could not be fetched, so the Heaps and "
              "Zipf laws are taken from the Fig. 1 caption (Heaps exponent nu/rho, Zipf "
              "exponent its inverse) and the text (sublinear growth when reinforcement beats "
              "triggering, linear when triggering wins); the entropy is the Shannon entropy "
              "of the interval counts normalized by log k, which the text fixes through its "
              "maximum log k and minimum 0. The Supplementary Information (the derivation and "
              "the semantic model's Heaps exponent) was not read. Data sets not used.",
    ),
    analytic=("urn_heaps_exponent", "urn_zipf_exponent", "label_entropy", "reshuffled"),
    verification=(
        _T + "test_heaps_exponent_is_nu_over_rho",
        _T + "test_triggering_stronger_than_reinforcement_grows_linearly",
        _T + "test_zipf_tail_is_the_inverse_exponent",
        _T + "test_semantic_triggering_clusters_labels",
    ),
)

URN_SPECS = (URN,)
