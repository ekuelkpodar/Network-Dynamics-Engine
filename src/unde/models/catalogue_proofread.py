"""Specification of kinetic proofreading of batch B09 (PM-545, engine
E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import KineticProofreadingRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b09_proofread.py::"
_KEYS = ("f0", "on_rate", "off_rate", "star_on", "star_off", "forward", "back", "product_rate",
         "substrate", "enzyme", "stages", "step")
_R: dict[str, Any] = {f"{k}_param": k for k in _KEYS}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


PROOFREAD = ModelSpec(
    id="PM-545", name="Kinetic proofreading", engine="E4",
    summary="A copying enzyme that simply picks the better-fitting of two look-alike building "
            "blocks can only be as accurate as the difference in fit allows. Hopfield showed "
            "that if the enzyme first commits the block to a short-lived, energy-consuming "
            "intermediate from which it can still be thrown out, the same single reading is "
            "applied twice, and the error rate falls to its square.",
    rule=KineticProofreadingRule(**_R),
    variants={"undriven": KineticProofreadingRule(**_R, undriven=True),
              "no-rejection": KineticProofreadingRule(**_R, no_rejection=True)},
    substrates=("none",),
    params=(
        _p("f0", "f0", "error fraction one reading affords, k_C / k_D = exp(-dG/RT)", 0.01,
           "the 1 in 10^4 error rate of protein synthesis that the source opens with needs two "
           "readings at 1 in 100", upper=1.0),
        _p("on_rate", "k'", "rate at which either substrate binds the recognition site", 10.0,
           "the source takes the on rates to be equal and carries no discrimination in them, so "
           "the value only sets the scale of the amounts"),
        _p("off_rate", "k_C", "rate at which the correct substrate leaves the Michaelis complex",
           1.0, "the source works in units of this rate, the wrong substrate leaving at "
           "k_C / f0"),
        _p("star_on", "l'", "rate at which free substrate reaches the driven intermediate "
           "directly, the back reaction of the rejection path", 0.0,
           "the source takes l' as negligible for a high-energy intermediate", "source"),
        _p("star_off", "l_C", "rate at which the correct substrate leaves the driven "
           "intermediate, the rejection path of reaction 3", 1.0,
           "the source gives the rejection path the same discrimination as the first reading, so "
           "the wrong substrate leaves at l_C / f0; this value sets it equal to the first"),
        _p("forward", "m'", "rate of the driven step onto the high-energy intermediate", 0.001,
           "the source requires m' well below k_C, which this is by a factor of a thousand"),
        _p("back", "m", "rate of the back reaction of the driven step", 1e-06,
           "the source makes m negligible by keeping the pyrophosphate concentration low"),
        _p("product_rate", "W", "rate at which the intermediate is turned into product", 0.001,
           "the source requires W well below the rejection rate l, which this is"),
        _p("substrate", "[C]", "concentration of each substrate, the two being equal", 1.0,
           "the error fraction is defined at equal concentrations of C and D", "source"),
        _p("enzyme", "[c]", "concentration of free recognition sites", 1.0,
           "sets the scale of the amounts only"),
        _p("stages", "n", "driven intermediates in series", 1.0,
           "one driven stage, the scheme of Eq. 8; the source stacks more to reach f0^(n+1)",
           lower=1.0),
        _p("step", "dt", "time step of the integration", 1.0,
           "small against the slowest rate of the default set, so the amounts settle"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.71.10.4135",
        implemented_from="J. J. Hopfield, 'Kinetic proofreading: a new mechanism for reducing "
                         "errors in biosynthetic processes requiring high specificity', Proc. "
                         "Nat. Acad. Sci. USA 71 (1974) 4135-4139, the copy on a University of "
                         "California laboratory page",
        url="https://garcialab.berkeley.edu/courses/papers/Hopfield1974.pdf",
        read="full",
        locations="The Michaelis scheme of Eq. 1 and its error fraction Eq. 3, the two-stage "
                  "scheme of Eq. 4 with its error fraction Eq. 5 and equilibrium constraint "
                  "Eq. 6, the driven scheme of Eqs. 7 to 9, the conditions of Eq. 10, the "
                  "stacking of driven stages, and the applications to protein synthesis and "
                  "tRNA charging",
        notes="The kinetics of the driven scheme of Eq. 8, with any number of stacked stages, "
              "the error fractions of Eqs. 3 and 5, the equilibrium constraint of Eq. 6, the "
              "driving condition of Eq. 10 and the hydrolysis-per-incorporation measurement the "
              "source proposes are built. The Michaelis reading of the delayed W(t) of Eq. 11, "
              "and the DNA-replication and tRNA-charging applications, which the source "
              "discusses without giving rate constants, are not.",
    ),
    analytic=("unde.analytic_proofread.michaelis_error",
              "unde.analytic_proofread.two_stage_error",
              "unde.analytic_proofread.equilibrium_ratio",
              "unde.analytic_proofread.driving_needed",
              "unde.analytic_proofread.stacked_limit",
              "unde.analytic_proofread.intermediate_steady_state"),
    verification=(
        f"{_T}test_one_intermediate_follows_equation_3",
        f"{_T}test_the_kinetics_settle_where_equation_5_says",
        f"{_T}test_driving_the_step_squares_the_discrimination",
        f"{_T}test_the_equilibrium_constraint_forbids_proofreading",
        f"{_T}test_stacked_stages_raise_the_power_of_f0",
        f"{_T}test_wrong_substrate_costs_more_driven_steps",
    ),
)

PROOFREAD_SPECS = (PROOFREAD,)
