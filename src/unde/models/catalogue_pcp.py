"""Specification of planar cell polarity of batch B09 (PM-459, engine
E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, PlanarPolarityRule, SourceRef

_T = "tests/verification/test_b09_pcp.py::"
_KEYS = ("cells", "clone_cells", "dsh_total", "fz_total", "pk_total", "vang_total", "bias",
         "feedback_strength", "feedback_power", "weight_pk", "weight_vang", "diffusion_fz",
         "diffusion_vang", "diffusion_dshfz", "diffusion_vangpk", "hair_threshold",
         "overexpression", "step")
_R: dict[str, Any] = {f"{k}_param": k for k in _KEYS}
_R["forward_param"] = "forward_rate_"
_R["reverse_param"] = "reverse_rate_"

#: the fitted rate constants: the source prints its own only as crosses on
#: Fig. S4, so these were fitted here to the same phenotypes
_FORWARD = (0.00145735, 153.599, 0.0977601, 236.533, 59.0546, 0.184435, 0.60629, 0.0166083, 32.6041, 41.0018)
_REVERSE = (0.913665, 0.58916, 55.9149, 0.0019429, 1.44701, 11.1088, 0.00115684, 0.0911406, 0.0303457, 0.0409405)

_FIT = ("the source fits its rate constants to the phenotypes and prints them only as crosses "
        "on Fig. S4, so this value was fitted here instead, against the wild type and the four "
        "loss-of-function clones")


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


_RATES = tuple(
    _p(f"forward_rate_{i}", f"R{i}", f"forward rate constant of reaction {i} of Eqs. S1-S10",
       _FORWARD[i - 1], _FIT, upper=1000.0) for i in range(1, 11)
) + tuple(
    _p(f"reverse_rate_{i}", f"lambda{i}", f"reverse rate constant of reaction {i} of Eqs. S1-S10",
       _REVERSE[i - 1], _FIT, upper=1000.0) for i in range(1, 11)
)


PCP = ModelSpec(
    id="PM-459", name="Planar cell polarity", engine="E4",
    summary="Frizzled gathers on the far side of a wing cell and Van Gogh on the near side, "
            "each shutting the other out across the junction between two cells, so that a sheet "
            "of cells all point the same way and every hair grows outward. A patch of cells "
            "missing Frizzled turns the hairs of its neighbours around, which is how one cell's "
            "polarity is shown to be set by the cell beside it.",
    rule=PlanarPolarityRule(**_R),
    variants={"fz-clone": PlanarPolarityRule(**_R, genotype="fz-clone"),
              "vang-clone": PlanarPolarityRule(**_R, genotype="vang-clone"),
              "dsh-clone": PlanarPolarityRule(**_R, genotype="dsh-clone"),
              "pk-clone": PlanarPolarityRule(**_R, genotype="pk-clone"),
              "overexpress-pk": PlanarPolarityRule(**_R, genotype="overexpress-pk")},
    substrates=("none",),
    params=(
        _p("cells", "-", "cells in the periodic row, each with a proximal and a distal face",
           13.0, "wide enough to hold a three-cell clone with four wild-type cells on either "
                 "side; the source does not say how many cells its simulations use", lower=5.0),
        _p("clone_cells", "-", "cells of the mutant clone, in the middle of the row", 3.0,
           "the clones of Fig. 3 span a few cells; the source gives no number"),
        _p("dsh_total", "[Dsh]", "Dishevelled per cell, in every form together", 1.0,
           "the amounts are only fixed up to a scale, so Dishevelled sets it", "chosen"),
        _p("fz_total", "[Fz]", "Frizzled per cell, in every form together", 0.782379, _FIT),
        _p("pk_total", "[Pk]", "Prickle per cell, in every form together", 0.801272, _FIT),
        _p("vang_total", "[Vang]", "Van Gogh per cell, in every form together", 0.566207, _FIT),
        _p("bias", "M1", "the global signal: the distal face multiplies the reverse rates of "
                         "reactions 1, 5 and 8 by this", 0.15841,
           "the source states only that M1 < 1; the value was fitted here", upper=1.0),
        _p("feedback_strength", "Kb", "how strongly Prickle and Van Gogh on a face raise the "
                                      "rate at which Dishevelled leaves Frizzled there",
           9.63739, _FIT),
        _p("feedback_power", "Kp", "the power that load is raised to in the same factor",
           2.41657, _FIT, lower=1.0, upper=5.0),
        _p("weight_pk", "K_Pk", "how much free Prickle counts towards that load", 0.5,
           "the source does not print the weights; both were held at a half"),
        _p("weight_vang", "K_Vang", "how much Van Gogh without Prickle counts towards it", 0.5,
           "the source does not print the weights; both were held at a half"),
        _p("diffusion_fz", "mu_Fz", "diffusion of Frizzled between the two faces of a cell",
           0.497316, _FIT),
        _p("diffusion_vang", "mu_Vang", "diffusion of Van Gogh between the two faces",
           15.4328, _FIT),
        _p("diffusion_dshfz", "mu_DshFz", "diffusion of the Dsh-Fz complex between the faces",
           0.123189, _FIT),
        _p("diffusion_vangpk", "mu_VangPk", "diffusion of the Vang-Pk complex between the faces",
           0.541515, _FIT),
        _p("hair_threshold", "-", "asymmetry a cell needs before its hair points away from the "
                             "centre", 0.1,
           "the source draws a hair at the centre below a threshold value it does not print"),
        _p("overexpression", "-", "factor the clone's Prickle is multiplied by in the "
                                  "overexpression variant", 5.0,
           "inside the 1x to 11.58x band of Fig. 4", lower=1.0),
        _p("step", "dt", "time the clock advances in one step, taken in stable pieces", 1.0,
           "sets the reporting interval only, since the engine sub-divides it for stability"),
        *_RATES,
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1126/science.1105471",
        implemented_from="K. Amonlirdviman, N. A. Khare, D. R. P. Tree, W.-S. Chen, "
                         "J. D. Axelrod and C. J. Tomlin, 'Mathematical modeling of planar cell "
                         "polarity to understand domineering nonautonomy', Science 307 (2005) "
                         "423-426, with its supporting online material, both held on the last "
                         "author's university page",
        url="https://people.eecs.berkeley.edu/~tomlin/papers/journals/",
        read="full",
        locations="the ten reactions of Eqs. S1-S10, the net rates of Eqs. S11-S20, the "
                  "reaction-diffusion equations S21-S30, the global signal M1 of the "
                  "reaction-based asymmetry, the wild-type and clone phenotypes of Fig. 3 and "
                  "their constraint functions in Table S1",
        notes="The reactions, their net rates and the conservation the source relies on are "
              "built on a periodic row of cells with one control volume per face. The rate "
              "constants are not the source's: it fits them to the phenotypes and prints them "
              "only as crosses on Fig. S4, so they were fitted again here against the same five "
              "phenotypes. Not built: the triangular finite-volume mesh and cell geometry of "
              "Fig. S2, the second asymmetry mechanism M2 of Eqs. S23-S30 with its diffusible "
              "fraction, the sixteen-equation Fz-autonomous system of Fig. S11, and the "
              "optimisation by which the source searched for the constants.",
    ),
    analytic=("net_rates",
              "inhibition",
              "asymmetry",
              "hair_direction",
              "protein_totals",
              "domineering",
              "dsh_on_face",
              "across"),
    verification=(
        f"{_T}test_every_protein_is_conserved_cell_by_cell",
        f"{_T}test_the_wild_type_gathers_dishevelled_distally",
        f"{_T}test_without_the_global_signal_nothing_polarizes",
        f"{_T}test_an_fz_clone_turns_the_cell_on_its_distal_side_around",
        f"{_T}test_a_vang_clone_turns_the_cell_on_its_proximal_side_around",
        f"{_T}test_a_dsh_clone_is_nearly_autonomous",
        f"{_T}test_a_pk_clone_reverses_no_polarity",
        f"{_T}test_the_inhibition_factor_follows_its_closed_form",
    ),
)

PCP_SPECS = (PCP,)
