"""Specification of entanglement percolation of batch B11 (PM-435, engine
E10).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import EntanglementPercolationRule, ModelSpec, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_entanglement.py::"
_R = wiring("side", "min_schmidt", "max_schmidt", "steps", "trials")

ENTANGLEMENT = ModelSpec(
    id="PM-435", name="Entanglement percolation", engine="E10",
    summary="How to send a perfect quantum link across a network whose individual links are "
            "imperfect. Each pair of neighbouring stations shares a partly entangled state, "
            "which can be turned into a perfect one only by chance. Doing that link by link "
            "and looking for an unbroken path is ordinary percolation. But stations can do "
            "better: by measuring cleverly they can trade their own links for new ones "
            "between their neighbours, turning one lattice into another with a lower "
            "percolation threshold, and so get across a network where the link-by-link "
            "approach fails.",
    rule=EntanglementPercolationRule(**_R),
    variants={},
    substrates=("none",),
    params=(
        p("side", "L", "side of the brick-wall honeycomb lattice; L^2 nodes", 256.0,
          "256, large enough for the crossing probability to separate the two strategies "
          "inside their narrow window; the source's argument is for infinite lattices",
          lower=4.0, upper=4096.0),
        p("min_schmidt", "lambda_min", "smallest largest Schmidt coefficient lambda_1", 0.80,
          "0.80, below the source's lambda_1 = sqrt(1/2 + sin(pi/18)) = 0.8208 (Eq. 2), so "
          "both strategies cross at first", lower=0.5, upper=1.0),
        p("max_schmidt", "lambda_max", "largest lambda_1", 0.85,
          "0.85, above 1 - sin(pi/18) = 0.8264 (Eq. 3), so both fail at the end",
          lower=0.5, upper=1.0),
        p("steps", "steps", "number of lambda_1 values, evenly spaced", 26.0,
          "26, a step of 0.002 in lambda_1, a third of the window between the thresholds",
          lower=1.0, upper=1000.0),
        p("trials", "trials", "random lattices played at each lambda_1", 40.0,
          "forty, enough to place each crossing point to a few thousandths", lower=1.0,
          upper=1e5),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nphys549",
        implemented_from="A. Acin, J. I. Cirac and M. Lewenstein, 'Entanglement percolation "
                         "in quantum networks', arXiv:quant-ph/0612167v1 (2006), the "
                         "authors' preprint of Nature Physics 3 (2007) 256",
        url="https://arxiv.org/abs/quant-ph/0612167",
        read="full",
        locations="'Classical entanglement percolation' for p_ok = min(1, 2 (1 - lambda_1)) "
                  "and the reduction to bond percolation, '1D chains' and Methods Eqs. 4-11 "
                  "for the one-repeater SCP and the exponential decay of the concurrence, "
                  "'2D lattices' for the 2 x 2 square and the honeycomb-to-triangular "
                  "swapping strategy (Eqs. 2-3, Fig. 3), Table I for the thresholds",
        substitute=False,
        notes="arXiv lists this preprint as the Nature Physics paper (same authors, title "
              "and results); it was read in full. Reproduced: the bond thresholds of Table "
              "I as crossing points of classical percolation on the doubled honeycomb, at "
              "lambda_1 = sqrt(1/2 + sin(pi/18)) (Eq. 2), and of the swapping strategy on "
              "the triangular lattice it leaves, at lambda_1 = 1 - sin(pi/18) (Eq. 3), so "
              "that inside that window only the swapping strategy gets across; the 2 x 2 "
              "square formulas, the one-repeater SCP p_ok against (p_ok)^2 for CEP, and the "
              "exponential decay of the concurrence along a chain (Eqs. 9 and 11). Not "
              "built: the claim that a 2 x 2 square gives a singlet with certainty for "
              "1/2 <= lambda_1 <= 0.6498 (no protocol is given), and the d > 2 results. "
              "Table I's text layer prints the square-lattice threshold as 1; the text and "
              "percolation theory give 1/2.",
    ),
    analytic=("singlet_conversion_probability", "triangular_bond_threshold",
              "honeycomb_bond_threshold", "swapping_window", "square_diagonal_classical",
              "square_diagonal_repeater", "one_repeater_concurrence", "chain_concurrence"),
    verification=(
        _T + "test_classical_percolation_fails_at_the_honeycomb_threshold",
        _T + "test_swapping_gets_across_where_classical_fails",
        _T + "test_the_small_networks_beat_classical_percolation",
        _T + "test_chain_concurrence_decays_exponentially",
    ),
)

ENTANGLEMENT_SPECS = (ENTANGLEMENT,)
