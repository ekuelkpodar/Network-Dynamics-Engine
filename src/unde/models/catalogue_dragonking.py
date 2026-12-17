"""Specification of self-organized dragon kings of batch B02 (PM-579,
engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import DragonKingRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b02_dragonking.py::"

DRAGON_KING = ModelSpec(
    id="PM-579", name="Self-organized dragon kings", engine="E1",
    summary="Nodes of a network slowly degrade from strong to weak, a weak node that is hit fails and "
            "its failure spreads to weak neighbours, and failed nodes are sometimes reinforced. When "
            "strong nodes fail once two neighbours have failed, the network organises itself to a "
            "state where, besides a power law of small failures, nearly the whole network fails "
            "now and then: dragon kings.",
    rule=DragonKingRule(reinforce_param="epsilon"),
    variants={"inoculation": DragonKingRule(reinforce_param="epsilon", contagion="inoculation")},
    params=(
        ParamSpec(name="epsilon", symbol="ε", meaning="probability that a failed weak node is "
                  "reinforced to strong when it is repaired", lower=0.0, upper=1.0, default=3.2e-4,
                  default_origin="source", source_symbol="ε",
                  default_reason="Lin et al. 2018, Fig. 1: ε = 3.2 × 10^-4"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.98.022127",
        implemented_from="Y. Lin, K. Burghardt, M. Rohden, P.-A. Noël, R. M. D'Souza, "
                         "'Self-organization of dragon king failures', arXiv:1705.10831v3 (2017), the "
                         "preprint of Phys. Rev. E 98, 022127 (2018) (all pages read, supplement "
                         "included)",
        url="https://arxiv.org/pdf/1705.10831v3",
        read="full",
        locations="'Self-organizing models' (Degradation, Cascade, Repair, Reinforcement); Fig. 1; "
                  "Eq. 1; supplement Sec. I (Figs. S5 to S7) and Sec. II (Eqs. S2 to S6)",
        notes="Run on any static undirected network; the source uses random 3-regular graphs. All "
              "nodes start weak, as in the source. The registry's 'rate of weakening' is not a "
              "parameter of the source: a strong node degrades only when it is the node picked in a "
              "time step, so the rate is fixed at 1/N per node and time step. One engine step is N "
              "time steps. The control strategy of Fig. 4 is not built. A failure of more than "
              "99.9% of the nodes is counted as a dragon king; the scalars measure after the first "
              "quarter of the run (the source waits 5N of 20N time steps).",
    ),
    analytic=("dragon_effective_days", "dragon_one_step_probability", "dragon_one_step_critical_size"),
    verification=(
        _T + "test_inoculation_failures_stay_in_one_weak_cluster",
        _T + "test_complex_contagion_makes_dragon_kings",
        _T + "test_weak_share_settles",
        _T + "test_one_step_cascade_matches_the_birthday_problem",
    ),
)

DRAGON_KING_SPECS = (DRAGON_KING,)
