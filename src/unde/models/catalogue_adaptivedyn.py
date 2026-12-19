"""Specification of the adaptive dynamics model of batch B08 (PM-332,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import AdaptiveDynamicsRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b08_adaptivedyn.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("patches", "difference", "width", "total", "start",
                                                "mutation_rate", "mutation_radius", "inoculation",
                                                "extinction", "cluster")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason)


ADAPTIVEDYN = ModelSpec(
    id="PM-332", name="Adaptive dynamics", engine="E4",
    summary="A population creeps uphill in small inherited steps, and the hill it is climbing is one "
            "its own members keep reshaping. It can arrive at a point that attracts it from afar but "
            "is the worst place to be once there, and then it splits in two and the halves move "
            "apart, which is how one branch of the tree becomes two.",
    rule=AdaptiveDynamicsRule(**_R),
    substrates=("none",),
    params=(
        _p("patches", "m", "patches the population is spread over", 3,
           "the three patches the source's example settles on", origin="source", lower=2, upper=12),
        _p("difference", "d", "spread of the within-patch optima, from -d to +d", 1.5,
           "d / sigma = 1.5, the branching case of Figs. 5b and 6", origin="source", upper=20.0),
        _p("width", "sigma", "width of the survival curve in each patch", 1.0,
           "sigma = 1, so the patch difference is read straight as d / sigma", upper=20.0),
        _p("total", "sum K", "established individuals the patches hold together", 1000.0,
           "the source gives no population size; a thousand makes the shares smooth", upper=1e7),
        _p("start", "x0", "strategy the population starts with", 0.8,
           "away from the singular strategy at 0, so that the run shows the approach to it as well "
           "as what happens there", lower=-20.0, upper=20.0),
        _p("mutation_rate", "nu", "chance per generation that a mutant appears", 0.02,
           "the source says only that mutants are rare; a mutant every fifty generations keeps the "
           "population near its equilibrium between mutations", upper=1.0),
        _p("mutation_radius", "sigma_mut", "typical size of a mutation", 0.05,
           "the source says only that mutations are small; this is a twentieth of the patch "
           "difference", upper=5.0),
        _p("inoculation", "p_in", "share of the population a new mutant enters at", 0.01,
           "the source gives no value; it must sit above the extinction threshold", upper=1.0),
        _p("extinction", "p_out", "share below which a strategy is taken to be extinct", 0.001,
           "the source gives no value; a tenth of the inoculation share", upper=1.0),
        _p("cluster", "w", "distance within which strategies count as one branch", 0.15,
           "three times the mutation radius, so that the spread of near-neutral variants around one "
           "branch is not counted as several", upper=5.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1023/a:1006554906681",
        implemented_from="S. A. H. Geritz, E. Kisdi, G. Meszena and J. A. J. Metz, 'Evolutionarily "
                         "singular strategies and the adaptive growth and branching of the "
                         "evolutionary tree', the authors' IIASA working paper WP-96-114 (IIASA "
                         "Studies in Adaptive Dynamics no. 12), published as Evolutionary Ecology 12 "
                         "(1998) 35-57",
        url="https://pure.iiasa.ac.at/id/eprint/4913/",
        read="full",
        locations="The whole paper: invasion fitness and the fitness gradient (Eqs. 1-4), the four "
                  "properties of a singular strategy and their algebraic conditions (Eqs. 5-11), "
                  "singular coalitions in polymorphic populations (Eqs. 12-16, 23-24), the Levene "
                  "soft-selection example (Eqs. 17-22) and its analysis in Appendix B (Eqs. B1-B8); "
                  "Figs. 5-8",
        notes="The haploid three-patch example and the simulation of Figs. 6b and 7b-c are built, "
              "together with the classification of singular strategies and the results of Appendix B. "
              "The eight pairwise invasibility plots of Fig. 2, the proofs of Appendix A and the "
              "diploid and multi-trait extensions discussed at the end are not built. The source "
              "gives no mutation rate, mutation size, inoculation or extinction threshold, and says "
              "they do not change the outcome.",
    ),
    analytic=("levene_patches", "levene_equilibrium", "levene_fitness", "levene_gradient",
              "levene_singular_strategy", "levene_second_derivatives", "levene_ess_condition",
              "levene_three_patch_ess_bound", "singular_classification"),
    verification=(
        _T + "test_singular_strategy_and_its_derivatives",
        _T + "test_fitness_matches_the_second_derivatives",
        _T + "test_ess_boundary_at_d_over_sigma_of_root_one_and_a_half",
        _T + "test_close_patches_give_one_generalist",
        _T + "test_branching_gives_the_dimorphic_coalition",
        _T + "test_far_apart_patches_give_a_specialist_in_each",
    ),
)

ADAPTIVEDYN_SPECS = (ADAPTIVEDYN,)
