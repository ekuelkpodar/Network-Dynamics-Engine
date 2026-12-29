"""Specification of the evolution of technology by combination (PM-335, engine
E12; registry batch B16).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, SourceRef, TechnologyEvolutionRule
from ._b15 import p, wiring

_T = "tests/verification/test_b16_technology.py::"
_R = wiring("components", "primitive", "constant", "fresh")

TECHNOLOGY = ModelSpec(
    id="PM-335", name="Combinatorial technology evolution", engine="E12",
    summary="Technologies as logic circuits that start from a single NAND gate. Each step "
            "wires a few existing technologies together at random; a combination that comes "
            "closer to one of a list of needs (negation, adders, comparators) than what "
            "exists, or does the same job more cheaply, becomes a new technology and a "
            "building block for later ones. Simple needs are met first, complicated ones "
            "only by way of them, and better inventions make older ones obsolete in "
            "avalanches.",
    rule=TechnologyEvolutionRule(**_R),
    variants={
        "adders": TechnologyEvolutionRule(**_R, goals="adders"),
        "adders_no_full": TechnologyEvolutionRule(**_R, goals="adders_no_full"),
    },
    substrates=("none",),
    params=(
        p("components", "components", "most components combined in one step", 12.0,
          "12, the source's Experimental Conditions", origin="source", lower=2.0, upper=30.0),
        p("primitive", "p_primitive", "probability that a component is the NAND gate or a "
          "technology meeting a need exactly", 0.5, "0.5, the source's Experimental "
          "Conditions", origin="source", lower=0.0, upper=1.0),
        p("constant", "p_constant", "probability that a component is the constant 0 or 1",
          0.015, "0.015, the source's Experimental Conditions", origin="source", lower=0.0,
          upper=1.0),
        p("fresh", "p_input", "probability that an input of a later component becomes a new "
          "input of the circuit", 0.2, "0.2, the source's Experimental Conditions",
          origin="source", lower=0.0, upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1002/cplx.20130",
        implemented_from="W. B. Arthur and W. Polak, 'The evolution of technology within a "
                         "simple computer model', Santa Fe Institute working paper "
                         "2004-12-042 (the text published in Complexity 11(5) (2006) 23-31)",
        url=("https://www.santafe.edu/research/results/working-papers/"
             "the-evolution-of-technology-within-a-simple-compu"),
        read="full",
        locations="The Model (Table 1), Experimental Results (Figs. 1-3), The Build-Out of "
                  "Technologies (Figs. 4-5), Properties of the Network (Figs. 7-8), "
                  "Experimental Conditions",
        substitute=False,
        notes="Built from the Santa Fe Institute working paper, an earlier version of the "
              "Complexity article; Ekue approved using it on 2026-12-29. Not stated there and "
              "chosen here: the number of components per step (uniform from 2 to the "
              "maximum), that later components may be wired to the circuit's inputs as well "
              "as to outputs (as the source's figures show), the cost of a constant (1), and "
              "how several approximations of one need are kept: a new circuit must be at "
              "least as close on every output as one kept technology and closer on one, or "
              "equally close and cheaper (REGISTRY_ISSUES 41.B.6).",
    ),
    verification=(
        _T + "test_needs_truth_tables",
        _T + "test_simple_needs_met_first",
        _T + "test_standing_reserve_and_active_repertoire",
        _T + "test_adder_needs_bootstrap",
        _T + "test_no_two_bit_adder_without_full_adder",
        _T + "test_avalanches_of_collapse",
    ),
)

TECHNOLOGY_SPECS = (TECHNOLOGY,)
