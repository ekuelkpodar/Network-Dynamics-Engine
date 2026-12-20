"""Specification of colour-avoiding percolation of batch B11 (PM-548,
engine E10).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ColorAvoidingRule, ModelSpec, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_coloravoid.py::"
_R = wiring("nodes", "colors", "min_degree", "max_degree", "steps", "pairs")

COLOR_AVOIDING = ModelSpec(
    id="PM-548", name="Colour-avoiding percolation", engine="E10",
    summary="Who can still talk securely when every router belongs to some owner who might be "
            "listening. Each node has a colour standing for its owner, its country or "
            "anything else that fails all at once. Two nodes are safely connected if, whichever "
            "colour is the threat, a path between them avoids it; a message can then be split "
            "across those paths so that no single owner sees all of it. The set of nodes that "
            "are safely connected with one another appears only in networks well above the "
            "usual percolation threshold, and grows extremely slowly at first.",
    rule=ColorAvoidingRule(**_R),
    variants={},
    substrates=("none",),
    params=(
        p("nodes", "N", "number of nodes", 100000.0,
          "a hundred thousand, the size of the Poisson graphs of the source's Fig. 1c (its "
          "Fig. 2a uses a million)", origin="source", lower=10.0, upper=1e7),
        p("colors", "C", "number of colours, each node's drawn uniformly", 3.0,
          "three, the case of the source's Figs. 1c and 2c", origin="source", lower=2.0,
          upper=100.0),
        p("min_degree", "k_min", "mean degree at the first step", 1.0,
          "one, the threshold of ordinary percolation, below every colour-avoiding threshold",
          lower=0.0, upper=1e4),
        p("max_degree", "k_max", "mean degree at the last step", 5.0,
          "five, the right edge of the source's Fig. 2a", origin="source", lower=0.0,
          upper=1e4),
        p("steps", "steps", "number of mean degrees, evenly spaced", 41.0,
          "41, a step of 0.1 in mean degree", lower=1.0, upper=10000.0),
        p("pairs", "pairs", "random pairs tested for colour-avoiding connectivity at each step",
          400.0, "four hundred, enough to tell the fraction of connected pairs from "
          "S_color^2 to a few percent", lower=0.0, upper=1e7),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevx.6.041022",
        implemented_from="S. M. Krause, M. M. Danziger and V. Zlatic, 'Optimal redundancy "
                         "against disjoint vulnerabilities in networks', arXiv:1503.04058v1 "
                         "(2015), the authors' preprint of 'Hidden connectivity in networks "
                         "with vulnerable classes of nodes', Phys. Rev. X 6 (2016) 041022",
        url="https://arxiv.org/abs/1503.04058",
        read="full",
        locations="Section II for the definition of colour-avoiding connectivity and the "
                  "algorithm for L_color (Fig. 1a-b), Fig. 1c for the fraction of CAC pairs "
                  "against S_color, Section III for Eqs. 1-6 (S_color for random graphs, the "
                  "uniform-colour closed form, C = 2, and C to infinity as the giant 2-core) "
                  "and Fig. 2a-b, Section IV for k_crit = C/(C - 1) and beta = C (Eqs. 7-8, "
                  "Fig. 2c), Section V for the AS-level internet (Fig. 3)",
        substitute=False,
        notes="The PRX paper itself sits behind a browser check that cannot be passed "
              "without sign-in, so the model is built from the same authors' preprint, which "
              "arXiv lists as that paper (journal reference Phys. Rev. X 6, 041022); Ekue "
              "approved this source on 2026-12-20. The preprint has an earlier title and may "
              "differ from the published text. Reproduced on Erdos-Renyi graphs: S_color "
              "against Eq. 4 over the whole range of Fig. 2a for C = 3, Eq. 5 for C = 2, "
              "S_color approaching the giant 2-core of Eq. 6 as C grows, the threshold "
              "k_crit = C/(C - 1) and the exponent beta = C of Eq. 8 (from the closed form, "
              "and as a vanishing simulated component below the threshold), and the fraction "
              "of colour-avoiding connected pairs matching S_color^2 above the threshold "
              "(Fig. 1c). Not built: scale-free graphs (Fig. 2b, with the polylogarithm "
              "generating functions) and the AS-level internet coloured by country (Fig. 3), "
              "whose data are not bundled; the supplementary information is not in the "
              "preprint.",
    ),
    analytic=("color_avoiding_size", "color_avoiding_two", "color_avoiding_infinite",
              "color_avoiding_threshold", "er_giant_component"),
    verification=(
        _T + "test_the_largest_component_is_colour_avoiding_connected",
        _T + "test_the_component_follows_eq_4",
        _T + "test_the_threshold_and_exponent_of_eq_8",
        _T + "test_many_colours_approach_the_two_core",
    ),
)

COLOR_AVOIDING_SPECS = (COLOR_AVOIDING,)
