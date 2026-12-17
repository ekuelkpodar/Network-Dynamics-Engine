"""Specification of multilevel selection by group splitting of batch B01
(PM-516, engine E1, no network).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import GroupSplittingRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b01_multilevel.py::"

_FIG2 = "Traulsen, Nowak 2006, Fig. 2"

MULTILEVEL = ModelSpec(
    id="PM-516", name="Multilevel selection (group splitting)", engine="E1",
    summary="Cooperators pay a cost so that the others in their group get a benefit; defectors pay "
            "nothing. Individuals reproduce in proportion to fitness and their offspring join the "
            "same group. A group that grows too large splits in two and pushes out another group, "
            "so groups of cooperators, which grow faster, spread. Cooperation wins when the "
            "benefit-to-cost ratio exceeds about 1 + (group size) / (number of groups).",
    rule=GroupSplittingRule(group_size="n", groups="m", split="q", benefit="b", cost="c", selection="w",
                            migration="lambda", initial_cooperators="cooperators"),
    substrates=("none",),
    params=(
        ParamSpec(name="n", symbol="n", meaning="largest number of individuals in a group", lower=2.0,
                  default=10.0, default_origin="source", source_symbol="n",
                  default_reason=f"{_FIG2}(a): group size n = 10"),
        ParamSpec(name="m", symbol="m", meaning="number of groups", lower=1.0, default=10.0,
                  default_origin="source", source_symbol="m",
                  default_reason=f"{_FIG2}(b): m = 10 groups"),
        ParamSpec(name="q", symbol="q", meaning="probability that a group larger than n splits (it "
                  "otherwise loses a random member)", lower=0.0, upper=1.0, default=1e-3,
                  default_origin="source", source_symbol="q",
                  default_reason=f"{_FIG2}: simulations for q = 10^-3"),
        ParamSpec(name="b", symbol="b", meaning="benefit a cooperator gives, shared among the other "
                  "members of its group", lower=0.0, default=3.0, default_origin="chosen",
                  default_reason="the source varies b/c (Fig. 2); b/c = 3 lies above the critical "
                                 "1 + n/(m - 2) = 2.25 for n = m = 10"),
        ParamSpec(name="c", symbol="c", meaning="cost a cooperator pays", lower=0.0, default=1.0,
                  default_origin="chosen", default_reason="unit cost; only b/c matters at weak selection"),
        ParamSpec(name="w", symbol="w", meaning="intensity of selection (fitness 1 - w + w * payoff)",
                  lower=0.0, upper=1.0, default=0.1, default_origin="source", source_symbol="w",
                  default_reason=f"{_FIG2}: 'All simulations are performed for weak selection, w = 0.1'"),
        ParamSpec(name="lambda", symbol="λ", meaning="probability that an offspring moves to another "
                  "group (migration)", lower=0.0, upper=1.0, default=0.0, default_origin="source",
                  source_symbol="λ",
                  default_reason="Traulsen, Nowak 2006: the basic model has no migration; Fig. 3 adds it"),
        ParamSpec(name="cooperators", symbol="", meaning="number of cooperators at the start, filling "
                  "the groups in order (all others are defectors)", lower=1.0, default=1.0,
                  default_origin="source",
                  default_reason="Traulsen, Nowak 2006: 'Imagine that a single cooperator is added to a "
                                 "population of defectors'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.0602530103",
        implemented_from="A. Traulsen, M. A. Nowak, 'Evolution of cooperation by multilevel selection', "
                         "PNAS 103(29), 10952-10955 (2006): the author's copy in Harvard's DASH "
                         "repository (all pages read; the Supporting Text was not read)",
        url="http://nrs.harvard.edu/urn-3:HUL.InstRepos:41467395",
        read="full",
        locations="The model paragraphs and Fig. 1 (reproduction in proportion to fitness, offspring "
                  "in the same group, splitting with probability q at size n, random assignment to "
                  "two daughter groups, elimination of another group, otherwise of a random member); "
                  "phi_C and Phi_C; rho_C > 1/(nm) giving b/c > 1 + n/(m - 2); Eq. 1; Fig. 2; "
                  "migration, Eq. 2 and Fig. 3; h levels, Eq. 3",
        notes="Read from the formulas, not stated in words: the payoff (b (i - 1) / (k - 1) - c for a "
              "cooperator, b i / (k - 1) for a defector, in a group of k with i cooperators) and "
              "fitness 1 - w + w * payoff, the only choice with which the exact single-group "
              "fixation gives the source's phi_C at weak selection; and that a group holds n "
              "individuals between events and splits or loses a member when an offspring takes it "
              "to n + 1 (so phi_C is 1/n at neutrality and the population stays between m and mn). "
              "Daughter groups are drawn by assigning each member to either at random, redrawn "
              "until both are non-empty. Migration follows Fig. 3's caption (the offspring moves). "
              "The initial cooperators fill the groups in order. Only two levels are offered "
              "(Eq. 3 is given as an analytic result).",
    ),
    analytic=("multilevel_group_fixation", "multilevel_phi_c", "multilevel_big_phi_c",
              "multilevel_moran_fixation", "multilevel_critical_ratio"),
    verification=(
        _T + "test_one_group_is_the_moran_process_of_the_lower_level",
        _T + "test_weak_selection_formulas_and_the_critical_ratio",
        _T + "test_rare_splitting_is_a_moran_process_of_groups",
        _T + "test_population_stays_within_its_bounds",
    ),
)

MULTILEVEL_SPECS = (MULTILEVEL,)
