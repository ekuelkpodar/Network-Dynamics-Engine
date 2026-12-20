"""Specification of the self-organizing map of batch B09 (PM-346,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SelfOrganizingMapRule, SourceRef

_T = "tests/verification/test_b09_som.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("rows", "cols", "gain", "gain_decay", "outer_gain",
                                                "dimension",
                                                "resonators", "quality", "resonator_low",
                                                "resonator_high", "train_low", "train_high",
                                                "inputs_per_unit")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper, default=default,
                     default_origin=origin, default_reason=reason, **extra)


SOM = ModelSpec(
    id="PM-346", name="Self-organizing map", engine="E4",
    summary="An array of units, each with random weights, is shown one signal after another. "
            "Whichever unit answers most strongly, and its neighbours with it, shift a little "
            "towards that signal. Nothing says which unit should stand for what, yet the array "
            "ends up laid out in order, like the tonotopic maps of the cortex.",
    rule=SelfOrganizingMapRule(**_R),
    variants={"frequency-map": SelfOrganizingMapRule(**_R, frequency=True),
              "constant-gain": SelfOrganizingMapRule(**_R, constant_gain=True),
              "winner-only": SelfOrganizingMapRule(**_R, frequency=True, winner_only=True),
              "longer-range": SelfOrganizingMapRule(**_R, frequency=True)},
    substrates=("none",),
    params=(
        _p("rows", "rows", "rows of units in the array", 1.0,
           "one row, the one-dimensional array of Simulation 4; Simulations 1-3 use a square array",
           origin="source", lower=1.0, upper=200.0),
        _p("cols", "cols", "units along each row", 10.0,
           "ten units, the array of Table 1", origin="source", lower=1.0, upper=200.0),
        _p("gain", "alpha_0", "gain of the adaptation at the first step", 2.0,
           "the source only says the gain falls as 1/t and gives no starting value; at 2.0 the "
           "frequency map of Table 1 comes out ordered for most seeds", upper=100.0),
        _p("gain_decay", "decay", "steps over which the gain falls to half its value", 1000.0,
           "a thousand steps, a third of the run of Table 1; with a much faster fall the units "
           "stop moving before the array has ordered itself", lower=1.0, upper=1000000.0),
        _p("outer_gain", "alpha_2/alpha", "share of the gain given to the ring beyond the "
           "neighbours", 0.0,
           "the nearest neighbours alone by default; Simulation 3 moves the next sixteen units "
           "with a quarter of the gain", origin="source", upper=1.0),
        _p("dimension", "n", "length of the input vectors away from the frequency variant", 3.0,
           "three dimensions, so the vectors lie on the sphere of Simulations 1 and 2",
           origin="source", lower=2.0, upper=100.0),
        _p("resonators", "N_r", "resonators in the bank (frequency variant)", 20.0,
           "twenty resonators in Table 1", origin="source", lower=1.0, upper=1000.0),
        _p("quality", "Q", "quality factor of those resonators", 2.5,
           "Q = 2.5 in Table 1", origin="source", upper=1000.0),
        _p("resonator_low", "f_min", "lowest frequency a resonator may be tuned to", 1.0,
           "the resonators are tuned at random in [1, 2]", origin="source", upper=1000.0),
        _p("resonator_high", "f_max", "highest frequency a resonator may be tuned to", 2.0,
           "the resonators are tuned at random in [1, 2]", origin="source", upper=1000.0),
        _p("train_low", "f_train_min", "lowest training frequency", 0.5,
           "the training frequencies are drawn from [0.5, 1]", origin="source", upper=1000.0),
        _p("train_high", "f_train_max", "highest training frequency", 1.0,
           "the training frequencies are drawn from [0.5, 1]", origin="source", upper=1000.0),
        _p("inputs_per_unit", "taps", "resonator outputs each unit listens to", 5.0,
           "five inputs per unit, picked at random", origin="source", lower=1.0, upper=1000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/bf00337288",
        implemented_from="T. Kohonen, 'Self-organized formation of topologically correct feature "
                         "maps', Biological Cybernetics 43 (1982) 59-69, the copy used in a course "
                         "at Carnegie Mellon University",
        url="https://www.cnbc.cmu.edu/~tai/nc19journalclubs/Kohonen1982_Article_"
            "Self-organizedFormationOfTopol.pdf",
        read="full",
        locations="Section 2: the discriminant and the adaptive process (Eqs. 1-3), Simulations 1 "
                  "to 3 on the two-dimensional array and the longer interaction range, and "
                  "Simulation 4 with Table 1 for the frequency map",
        notes="The array, the dot-product discriminant, the normalised update of Eq. 3, the longer "
              "interaction range of Simulation 3 and the frequency map of Simulation 4 are built. "
              "The physical-system model of Section 3 (Eqs. 4-12, Simulations 5 and 6) and the "
              "analysis of Section 4 are not built. The source shows the distribution of training "
              "vectors of Simulations 1 and 2 as a picture rather than a formula, so the patch of "
              "the sphere used here is a choice of this engine, and the source gives no starting "
              "gain.",
    ),
    analytic=("resonator_response", "som_update", "som_gain", "monotone_runs", "order_measure"),
    verification=(
        _T + "test_update_only_turns_the_weights",
        _T + "test_resonator_bank",
        _T + "test_frequency_map_comes_out_in_order",
        _T + "test_neighbours_are_what_order_the_map",
        _T + "test_longer_range_orders_faster",
        _T + "test_gain_must_fall_for_the_map_to_settle",
    ),
)

SOM_SPECS = (SOM,)
