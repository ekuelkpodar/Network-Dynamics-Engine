"""Specification of the biased-assimilation model of batch B08 (PM-358,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import BiasedAssimilationRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b08_assimilation.py::"
_T4 = "Theorem 4, which takes two islands of the same size with unit weights and no self-weight"
_R: dict[str, Any] = {f"{k}_param": k for k in ("n1", "n2", "ps", "pd", "bias", "self_weight", "x0", "env",
                                                 "flock")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper, default=default,
                     default_origin=origin, default_reason=reason)


ASSIMILATION = ModelSpec(
    id="PM-358", name="Biased assimilation", engine="E4",
    summary="People take evidence that agrees with them at face value and pick holes in the rest. Two "
            "groups that mostly talk among themselves start close together and, if the bias is strong "
            "enough, drift to opposite extremes; with little bias they meet in the middle instead.",
    rule=BiasedAssimilationRule(**_R),
    variants={"environment": BiasedAssimilationRule(**_R, environment=True),
              "flocking": BiasedAssimilationRule(**_R, flocking=True)},
    substrates=("none",),
    params=(
        _p("n1", "n1", "people in island 1", 20, "large enough for the required degrees to be whole "
           "numbers; the source's theorem holds for any size", lower=4, upper=400),
        _p("n2", "n2", "people in island 2", 20, "the same size as island 1, as " + _T4, origin="source",
           lower=4, upper=400),
        _p("ps", "p_s", "share of one's own island one is joined to", 0.4,
           "a value giving whole even degrees; the source leaves p_s free beyond p_s > p_d", upper=1.0),
        _p("pd", "p_d", "share of the other island one is joined to", 0.2,
           "gives a degree of homophily of 2, so the three regimes of Theorem 4 are all reachable",
           upper=1.0),
        _p("bias", "b", "bias with which neighbours' opinions are taken", 1.0,
           "b = 1 is the urn dynamic of Section 2.3 and the polarizing case of Theorem 4",
           origin="source"),
        _p("self_weight", "w_ii", "weight one puts on one's own opinion", 0.0, _T4, origin="source"),
        _p("x0", "x0", "starting opinion in island 1 (island 2 starts at 1 - x0)", 0.6,
           "Theorem 4 asks for 1/2 < x0 < 1", upper=1.0),
        _p("env", "s", "average opinion of the environment (environment variant)", 0.6,
           "Section 2.4 leaves s free in (0, 1); 0.6 leans the same way as x0", upper=1.0),
        _p("flock", "epsilon", "step towards the average in the flocking variant", 0.5,
           "Definition 3.2 leaves epsilon free in [0, 1]", upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.1217220110",
        implemented_from="P. Dandekar, A. Goel and D. T. Lee, 'Biased assimilation, homophily, and the "
                         "dynamics of polarization', PNAS 110 (2013), the authors' arXiv preprint of the "
                         "same work (1209.5998)",
        url="https://arxiv.org/abs/1209.5998",
        read="full",
        locations="Sections 2-4: Definitions 2.1-2.3, 3.1-3.2, 4.1-4.2; Eqs. 2.1-2.5, 3.1-3.2; "
                  "Theorems 1-4",
        notes="The two-island network of Definition 4.1 is built here as a concrete graph: each person is "
              "joined to the n p_s nearest people of their own island on a ring and to n p_d of the other "
              "island, evenly spaced, which gives exactly the degrees the definition asks for. The source "
              "leaves the wiring open. Section 5 (recommender algorithms, Theorems 5-6) and Section 6's "
              "other measures of divergence are not built.",
    ),
    analytic=("assimilation_step", "assimilation_ndi", "assimilation_gdi", "assimilation_threshold",
              "assimilation_two_island"),
    verification=(
        _T + "test_update_rule_and_degroot_limit",
        _T + "test_single_person_threshold",
        _T + "test_degroot_never_polarizes",
        _T + "test_flocking_never_raises_the_global_index",
        _T + "test_two_island_regimes",
        _T + "test_homophily_moves_the_consensus_bound",
    ),
)

ASSIMILATION_SPECS = (ASSIMILATION,)
