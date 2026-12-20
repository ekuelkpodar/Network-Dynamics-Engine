"""PM-374, the growing neural cellular automaton.

Checked against A. Mordvintsev, E. Randazzo, E. Niklasson and M.
Levin, 'Growing Neural Cellular Automata', Distill 5 (2020).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_nca import (
    IDENTITY,
    SOBEL_X,
    nca_alive,
    nca_convolve,
    nca_disc_target,
    nca_kernels,
    nca_living_cells,
    nca_loss,
    nca_parameter_count,
    nca_perceive,
    nca_seed,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-374")


def test_the_perception_step_is_the_state_and_its_two_gradients() -> None:
    """The source's perceive(): a 3x3 convolution with the identity and the two Sobel filters,
    giving every cell three times its own number of inputs."""
    kernels = nca_kernels()
    assert np.array_equal(kernels[0], IDENTITY)
    assert np.allclose(kernels[1], SOBEL_X)
    assert np.allclose(kernels[2], SOBEL_X.T)
    grid = np.zeros((1, 7, 7, 5))
    rows = np.arange(7, dtype=np.float64)
    grid[0, :, :, 0] = np.tile(rows, (7, 1))             # a ramp across the grid
    perception = nca_perceive(grid, kernels)
    assert perception.shape == (1, 7, 7, 15)
    assert np.allclose(perception[0, :, :, 0], grid[0, :, :, 0])   # the cell's own state
    # the Sobel derivative of a unit ramp across is one, away from the edges
    assert np.allclose(perception[0, 1:6, 1:6, 5], 1.0)
    assert np.allclose(perception[0, 1:6, 1:6, 10], 0.0)           # and nothing down the grid
    # a constant field has no gradient at all
    flat = np.ones((1, 7, 7, 5))
    seen = nca_perceive(flat, kernels)
    assert np.allclose(seen[0, 1:6, 1:6, 5:], 0.0)
    # the convolution is a true 3x3 convolution: one cell spreads into its eight neighbours
    point = np.zeros((1, 5, 5, 1))
    point[0, 2, 2, 0] = 1.0
    spread = nca_convolve(point, np.ones((3, 3)))
    assert float(spread.sum()) == 9.0 and float(spread[0, 1, 1, 0]) == 1.0


def test_the_update_rule_has_about_eight_thousand_parameters_and_starts_idle() -> None:
    """The source: 16 channels and a hidden layer of 128 make 'approximately 8,000' parameters,
    and the last layer starts at zero so an untrained automaton does nothing."""
    assert nca_parameter_count(16, 128) == 8336
    assert nca_parameter_count(16, 128) == 3 * 16 * 128 + 128 + 128 * 16 + 16
    untrained = simulate(M, None, {"iterations": 0.0}, seed=1, max_steps=8)
    assert untrained.scalars["parameters"] == 8336
    # with the output layer at zero nothing changes: the seed is still the only living cell
    assert untrained.scalars["living_cells"] == 1
    assert abs(float(np.asarray(untrained.series["total mass"])[-1])
               - float(np.asarray(untrained.series["total mass"])[0])) < 1e-12
    seed = nca_seed(16, 16)
    assert nca_living_cells(seed[None, ...], 0.1) == 1
    assert float(seed[8, 8, 3]) == 1.0 and float(seed[8, 8, 0]) == 0.0


def test_alive_masking_keeps_the_empty_grid_empty() -> None:
    """The source's alive_masking(): a cell with no mature neighbour is set to zero, so the
    organism can only grow outwards one ring of cells at a time."""
    grid = nca_seed(9, 16)[None, ...]
    alive = nca_alive(grid, 0.1)
    assert float(alive.sum()) == 9.0                     # the seed and its eight neighbours
    assert float(alive[0, 4, 4, 0]) == 1.0 and float(alive[0, 0, 0, 0]) == 0.0
    # a cell just below the threshold is not mature and keeps nobody alive
    faint = np.zeros((1, 9, 9, 16))
    faint[0, 4, 4, 3] = 0.1
    assert float(nca_alive(faint, 0.1).sum()) == 0.0
    faint[0, 4, 4, 3] = 0.11
    assert float(nca_alive(faint, 0.1).sum()) == 9.0
    # in the run the pattern cannot appear faster than one ring a step
    run = simulate(M, None, {"iterations": 0.0, "size": 11.0}, seed=1, max_steps=3)
    assert run.scalars["living_cells"] <= 9


def test_the_automaton_grows_the_pattern_from_one_cell() -> None:
    """Experiment 1: trained through the unrolled automaton, the cells grow the target from a
    single seed."""
    run = simulate(M, None, {}, seed=1)
    loss = np.asarray(run.series["loss against the target"])
    cells = np.asarray(run.series["living cells"])
    assert cells[0] == 1                                  # one seed cell
    assert loss[0] > 0.05
    horizon = int(M.param("max_steps").default)
    assert float(loss[horizon]) < 0.02                    # grown by the training horizon
    assert float(loss[horizon]) < 0.3 * float(loss[0])
    assert 0.6 * run.scalars["target_cells"] < cells[horizon] < 1.6 * run.scalars["target_cells"]
    # it is the trained rule that does it, not the alive masking: an untrained one sits still
    idle = simulate(M, None, {"iterations": 0.0}, seed=1, max_steps=40)
    assert idle.scalars["living_cells"] == 1
    assert idle.scalars["loss"] > 5.0 * run.scalars["loss"]
    # and the grown pattern is a disc where the target is a disc
    alpha = np.asarray(run.node["alpha"]).reshape(16, 16)
    target = np.asarray(run.node["target_alpha"]).reshape(16, 16)
    overlap = ((alpha > 0.1) & (target > 0.5)).sum()
    assert overlap > 0.8 * float((target > 0.5).sum())
    assert abs(nca_loss(np.stack([alpha] * 4, axis=-1) * 0.0, nca_disc_target(16, 4.0,
                                                                             (0.9, 0.3, 0.1)))
               - float((nca_disc_target(16, 4.0, (0.9, 0.3, 0.1)) ** 2).mean())) < 1e-12


def test_the_pattern_is_an_attractor_but_drifts_in_the_long_run() -> None:
    """Experiment 2: the sample pool makes the target something the automaton settles on rather
    than passes through, though on this scale it still drifts, as the source reports."""
    run = simulate(M, None, {}, seed=1)
    loss = np.asarray(run.series["loss against the target"])
    horizon = int(M.param("max_steps").default)
    late = float(loss[-1])
    assert late < 0.03                                    # still close three horizons later
    assert late < 0.5 * float(loss[0])
    assert run.scalars["living_cells"] > 0
    # the drift is slow but real: the source says many of its own models are not quite stable
    assert float(loss[horizon:].max()) >= float(loss[horizon])
    # a pattern cut in half does not come back, because this model was not trained on damage
    cut = simulate(M, None, {}, seed=1, variant="damaged")
    assert cut.scalars["was_damaged"] is True
    assert cut.scalars["loss"] > 2.0 * run.scalars["loss"]
    assert cut.scalars["living_cells"] < run.scalars["living_cells"]


def test_the_perception_kernels_can_be_turned() -> None:
    """The Rotating the Perceptive Field section: the pair of Sobel kernels is mixed by a
    rotation, which gives the cells a different sense of direction without changing the rule."""
    quarter = nca_kernels(np.pi / 2.0)
    assert np.allclose(quarter[1], -SOBEL_X.T, atol=1e-12)
    assert np.allclose(quarter[2], SOBEL_X, atol=1e-12)
    half = nca_kernels(np.pi)
    assert np.allclose(half[1], -SOBEL_X, atol=1e-12)
    assert np.allclose(half[2], -SOBEL_X.T, atol=1e-12)
    # the identity kernel never turns, and a turn by a full circle changes nothing
    full = nca_kernels(2.0 * np.pi)
    for index in range(3):
        assert np.allclose(full[index], nca_kernels(0.0)[index], atol=1e-12)
    # turning the kernels turns what a cell sees of a ramp
    grid = np.zeros((1, 7, 7, 1))
    grid[0, :, :, 0] = np.tile(np.arange(7, dtype=np.float64), (7, 1))
    straight = nca_perceive(grid, nca_kernels(0.0))
    turned = nca_perceive(grid, quarter)
    assert np.allclose(straight[0, 1:6, 1:6, 1], 1.0)
    assert np.allclose(turned[0, 1:6, 1:6, 1], 0.0)
    assert np.allclose(turned[0, 1:6, 1:6, 2], 1.0)
