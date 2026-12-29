"""Specification of networked exploration and exploitation (PM-376, engine E12;
registry batch B16).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, NetworkExplorationRule, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b16_exploration.py::"
_R = wiring("bits", "epistasis", "velocity", "error", "exponent")

EXPLORATION = ModelSpec(
    id="PM-376", name="Networked exploration and exploitation", engine="E12",
    summary="A group works on a hard problem with many good-but-not-best answers. Each "
            "person copies the best answer among their contacts, and when nobody they "
            "know does better, tinkers with their own. A well-connected group agrees on a "
            "decent answer fast, but loses the variety it needs to find a great one; a "
            "sparsely connected group is slower but ends up better. How well the network "
            "spreads ideas trades short-run against long-run success.",
    rule=NetworkExplorationRule(**_R),
    substrates=("static",),
    params=(
        p("bits", "N", "number of activities (bits of a solution)", 20.0,
          "20, the source's Data Generation and Analysis", origin="source", lower=1.0,
          upper=24.0),
        p("epistasis", "K", "number of other bits each bit's contribution depends on", 5.0,
          "5, the source's moderately rugged space", origin="source", lower=0.0, upper=23.0),
        p("velocity", "velocity", "probability that an actor looks at its contacts in a round",
          1.0, "one, the source's base model (every round)", origin="source", lower=0.0,
          upper=1.0),
        p("error", "e", "probability that a differing bit is not copied", 0.0,
          "zero, the source's base model (perfect copying)", origin="source", lower=0.0,
          upper=1.0),
        p("exponent", "8", "power applied to the share of the global maximum", 8.0,
          "8, the transformation r^8 of the source's Appendix A", origin="source",
          lower=1e-6, upper=100.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.2189/asqu.52.4.667",
        implemented_from="D. Lazer and A. Friedman, 'The network structure of exploration "
                         "and exploitation', Administrative Science Quarterly 52 (2007) "
                         "667-694",
        url="https://doi.org/10.2189/asqu.52.4.667",
        read="sections",
        locations="Research Design (Problem Space, Behavioral Rules, Network Configuration, "
                  "Data Generation), Results (Figs. 4, 5, 8, 10, 11), Appendix A",
        substitute=False,
        notes="Read from a copy of the published article (typeset.io), the journal's pages "
              "667-694. Built: NK landscapes, synchronous rounds of copying the best contact "
              "or tinkering with one bit, velocity and copying error, scores as r^8 of the "
              "global maximum. The paper does not say whether an actor that does not look "
              "at its contacts in a round tinkers instead; here it does. The modified "
              "small-world rewiring that avoids isolated components is not built (use the "
              "library's network generators). See REGISTRY_ISSUES 41.B.1.",
    ),
    verification=(
        _T + "test_nk_scores_and_global_maximum",
        _T + "test_fig_4_short_run_and_long_run",
        _T + "test_fig_5_diversity",
        _T + "test_fig_8_simple_problem",
        _T + "test_fig_11_copying_error_helps_in_the_long_run",
        _T + "test_fig_10_lower_velocity_helps_in_the_long_run",
    ),
)

EXPLORATION_SPECS = (EXPLORATION,)
