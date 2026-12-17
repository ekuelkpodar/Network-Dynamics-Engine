"""Specification of the Emperor's Dilemma of batch B01 (PM-417, engine E1).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import FalseEnforcementRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b01_enforcement.py::"

EMPERORS_DILEMMA = ModelSpec(
    id="PM-417", name="Emperor's dilemma", engine="E1",
    summary="A few true believers back a norm that almost everyone privately rejects. People comply "
            "when enough neighbours pressure them, and those who comply against their belief may "
            "also pressure others, to look sincere. In a network of small overlapping "
            "neighbourhoods a small cluster of believers can set off a cascade in which nearly "
            "everyone complies with and enforces the unpopular norm; scattered believers, or a "
            "population where everyone sees everyone, do not.",
    rule=FalseEnforcementRule(updating="asynchronous", cost_param="K", conviction_param="S_max"),
    variants={"synchronous": FalseEnforcementRule(updating="synchronous", cost_param="K",
                                                  conviction_param="S_max")},
    params=(
        ParamSpec(name="K", symbol="K", lower=0.0, upper=1.0, source_symbol="K",
                  meaning="extra cost of enforcing a norm on top of complying with it",
                  default=0.125, default_origin="source",
                  default_reason="Centola, Willer, Macy 2005, model section: 'K, which we fix at .125'"),
        ParamSpec(name="S_max", symbol="S_max", lower=0.0, upper=1.0, source_symbol="S",
                  meaning="largest conviction of a disbeliever (convictions are uniform on (0, S_max])",
                  default=0.38, default_origin="source",
                  default_reason="Centola, Willer, Macy 2005: disbelievers' convictions 'uniformly "
                                 "distributed in the range 0 < S <= .38'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1086/427321",
        implemented_from="D. Centola, R. Willer, M. Macy, 'The Emperor's Dilemma: A Computational Model "
                         "of Self-Enforcing Norms', American Journal of Sociology 110(4), 1009-1040 "
                         "(2005): the published article, from the University of Pennsylvania "
                         "repository (all pages read)",
        url="https://repository.upenn.edu/bitstreams/906047ce-e097-489e-b116-f6041af8d6eb/download",
        read="full",
        locations="'Unpopular norms: an agent-based computational model' (beliefs B, convictions S, "
                  "compliance Eq. 1, enforcement Eq. 2, need for enforcement Eq. 3, n. 7 on "
                  "asynchronous updating in random order, start-up assumptions, K = .125, S up to .38); "
                  "'Experimental design' (40 x 25 torus, Moore neighbourhoods, rewiring); Results, "
                  "Experiments 1 and 2 (Fig. 1, Fig. 2), the conversion extension (Eq. 4, 5, Fig. 3), "
                  "Experiment 3 (small worlds)",
        notes="True believers are the run's initial nodes: 'random' places them at random (the "
              "source's randomly distributed believers) and 'nodes' places them where given (for "
              "the source's clustered believers). Not offered: the conversion of false enforcers "
              "into believers (Eq. 4, 5), the stochastic logistic decisions the source mentions as a "
              "robustness check without giving their slope, and the 'diehard' disbelievers with "
              "S = 1 (they can be made by hand only with another tool). The synchronous variant is "
              "the source's robustness check of n. 7.",
    ),
    analytic=("enforcement_decision", "enforcement_threshold_share"),
    verification=(
        _T + "test_synchronous_updates_follow_equations_1_to_3",
        _T + "test_asynchronous_runs_end_at_a_fixed_point",
        _T + "test_clustered_believers_ignite_a_cascade_scattered_ones_do_not",
        _T + "test_a_fully_connected_population_resists_a_few_believers",
        _T + "test_threshold_shares_of_the_model_section",
    ),
)

ENFORCEMENT_SPECS = (EMPERORS_DILEMMA,)
