"""Specification of the neural cellular automaton of batch B10
(PM-374, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, NeuralCellularAutomatonRule, ParamSpec, SourceRef

_T = "tests/verification/test_b10_nca.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "size", "channels", "hidden", "radius", "threshold", "dropout", "angle", "iterations",
    "learning_rate", "batch", "pool", "min_steps", "max_steps", "damage_step")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


NCA = ModelSpec(
    id="PM-374", name="Growing neural cellular automaton", engine="E4",
    summary="A cellular automaton whose rule is a small neural network, the same in every cell, "
            "trained by gradient descent through the unrolled automaton to grow a given pattern "
            "from a single seed cell. The cells see only their eight neighbours and have no "
            "clock in common, and the pattern they grow is an attractor: left running it holds "
            "its shape.",
    rule=NeuralCellularAutomatonRule(**_R),
    variants={"synchronous": NeuralCellularAutomatonRule(**_R, synchronous=True),
              "no_alive_masking": NeuralCellularAutomatonRule(**_R, no_alive_masking=True),
              "damaged": NeuralCellularAutomatonRule(**_R, damaged=True)},
    substrates=("none",),
    params=(
        _p("size", "N", "side of the square grid, in cells", 16.0,
           "sixteen cells, which holds the target with room around it; the source grows 40x40 "
           "emoji on a 64x64 grid, too large to train inside a test run", lower=5.0, upper=256.0),
        _p("channels", "C", "numbers each cell carries", 16.0,
           "sixteen: three of colour, one alpha and twelve hidden signals", origin="source",
           lower=5.0, upper=256.0),
        _p("hidden", "H", "width of the hidden layer of the update rule", 128.0,
           "128, which with sixteen channels makes 8,336 parameters, the source's 'approximately "
           "8,000'", origin="source", lower=1.0, upper=4096.0),
        _p("radius", "R", "radius of the disc the automaton is asked to grow", 4.0,
           "four cells, a pattern of 45 cells on the 16-cell grid", lower=0.5, upper=128.0),
        _p("threshold", "alpha_min", "alpha above which a cell counts as mature", 0.1,
           "alpha > 0.1, the source's definition of a living cell", origin="source", upper=1.0),
        _p("dropout", "p", "fraction of updates dropped at each step", 0.5,
           "a half, the source's value, which is what frees the cells from a common clock",
           origin="source", upper=0.999),
        _p("angle", "theta", "angle the perception kernels are turned by", 0.0,
           "none: the cells share one sense of direction, as in the source's first experiments",
           origin="source", unit="radian", lower=-7.0, upper=7.0),
        _p("iterations", "T", "training steps of Adam", 250.0,
           "250, which is enough on this grid to grow the disc; the source runs 8,000 on a much "
           "larger pattern", lower=0.0, upper=1e6),
        _p("learning_rate", "eta", "Adam step size", 2e-3,
           "2 x 10^-3, the source's value", origin="source", lower=1e-9, upper=1.0),
        _p("batch", "B", "grids in a training batch", 4.0,
           "four; the source uses 32, which is slower without changing what is learned",
           lower=1.0, upper=1024.0),
        _p("pool", "P", "grids kept in the sample pool", 64.0,
           "sixty-four; the source keeps 1,024", lower=1.0, upper=1e5),
        _p("min_steps", "n_min", "fewest steps a training run is given", 32.0,
           "32, scaled down from the source's 64 with the grid", lower=1.0, upper=1e4),
        _p("max_steps", "n_max", "most steps a training run is given", 40.0,
           "40, scaled down from the source's 96", lower=1.0, upper=1e4),
        _p("damage_step", "t_d", "step at which the damaged variant cuts the pattern", 48.0,
           "step 48, well past the training horizon, so the pattern is fully grown when it is "
           "cut", lower=0.0, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.23915/distill.00023",
        implemented_from="A. Mordvintsev, E. Randazzo, E. Niklasson and M. Levin, 'Growing "
                         "Neural Cellular Automata', Distill 5 (2020), the article itself",
        url="https://distill.pub/2020/growing-ca/",
        read="full",
        locations="The Model section for the cell state, the perception step with the Sobel "
                  "kernels, the update rule and its zero-initialised last layer, the stochastic "
                  "update and the alive masking; Experiment 1 for the training regime and "
                  "Experiment 2 for the sample pool; the Rotating the Perceptive Field section "
                  "for the turned kernels",
        notes="The automaton, its four steps, the training through the unrolled run and the "
              "sample pool of Experiment 2 are built, and the parameter count of 8,336 is the "
              "source's 'approximately 8,000'. What is not reproduced is the scale: the source "
              "grows 40x40 emoji on a 64x64 grid over 8,000 training steps on a GPU, while this "
              "trains on a 16x16 grid for 250 steps, because the training happens inside the "
              "run. The target here is a disc rather than an emoji, since the source's targets "
              "are image files it does not print. On this scale the source's Experiment 1 "
              "instability is reproduced faithfully: the pattern is grown by the training "
              "horizon and drifts slowly when run several times longer, and the sample pool "
              "slows that drift without stopping it. Experiments 3 and 4, regeneration from "
              "damage and rotation invariance, need damage and rotation during training and are "
              "not built; the turned perception kernels they rest on are, and the damaged "
              "variant here shows a model trained without damage failing to recover, which is "
              "what the source reports for such a model.",
    ),
    analytic=("nca_kernels", "nca_parameter_count", "nca_convolve", "nca_perceive", "nca_alive",
              "nca_seed", "nca_disc_target", "nca_loss", "nca_living_cells"),
    verification=(
        _T + "test_the_perception_step_is_the_state_and_its_two_gradients",
        _T + "test_the_update_rule_has_about_eight_thousand_parameters_and_starts_idle",
        _T + "test_alive_masking_keeps_the_empty_grid_empty",
        _T + "test_the_automaton_grows_the_pattern_from_one_cell",
        _T + "test_the_pattern_is_an_attractor_but_drifts_in_the_long_run",
        _T + "test_the_perception_kernels_can_be_turned",
    ),
)

NCA_SPECS = (NCA,)
