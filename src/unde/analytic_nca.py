"""The pieces of the neural cellular automaton of PM-374 (A.
Mordvintsev, E. Randazzo, E. Niklasson and M. Levin, 'Growing Neural
Cellular Automata', Distill, 2020).

Every cell of a square grid carries a vector of ``channels`` numbers.
The first three are its colour, the fourth is its alpha, which says
whether it is alive, and the rest are hidden signals the rule is free
to use.  One step of the automaton is four things in order:

* perception, a 3x3 convolution with three fixed kernels, the identity
  and the two Sobel derivatives, giving each cell three times its own
  number of inputs;
* the update rule, a dense layer to ``hidden`` with a ReLU and a
  second dense layer back to ``channels``, whose weights start at zero
  so that an untrained automaton does nothing at all;
* a stochastic mask that drops half the updates, so that the cells do
  not share a clock;
* alive masking, which zeroes every cell with no mature neighbour.

Only the two dense layers are learned, and they are the same for every
cell.  This module holds those pieces; the training is in the engine.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

SOBEL_X: Array = np.array([[-1.0, 0.0, 1.0],
                           [-2.0, 0.0, 2.0],
                           [-1.0, 0.0, 1.0]]) / 8.0
IDENTITY: Array = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])


def nca_kernels(angle: float = 0.0) -> tuple[Array, Array, Array]:
    """The three perception kernels, the Sobel pair turned by ``angle``.

    The source turns the pair by mixing them, which is how it gives
    each cell its own sense of direction without changing the rule.
    """
    first, second = SOBEL_X, SOBEL_X.T
    cosine, sine = math.cos(angle), math.sin(angle)
    return (IDENTITY,
            np.asarray(cosine * first - sine * second),
            np.asarray(sine * first + cosine * second))


def nca_parameter_count(channels: int, hidden: int) -> int:
    """How many numbers the update rule holds: the source says about 8,000."""
    return int(3 * channels * hidden + hidden + hidden * channels + channels)


def nca_convolve(grid: Array, kernel: Array) -> Array:
    """A 3x3 pass over every channel of a batch of grids, with zero padding.

    The kernel is applied the way the source's reference implementation
    does, as a correlation rather than a flipped convolution, so that
    the Sobel kernel measures the gradient with its usual sign.
    """
    padded = np.pad(grid, ((0, 0), (1, 1), (1, 1), (0, 0)))
    rows, columns = grid.shape[1], grid.shape[2]
    out = np.zeros_like(grid)
    for i in range(3):
        for j in range(3):
            weight = float(kernel[i, j])
            if weight:
                out += weight * padded[:, i:i + rows, j:j + columns, :]
    return np.asarray(out)


def nca_perceive(grid: Array, kernels: tuple[Array, Array, Array]) -> Array:
    """The perception vector of every cell: its own state and the two gradients."""
    return np.asarray(np.concatenate([nca_convolve(grid, k) for k in kernels], axis=3))


def nca_alive(grid: Array, threshold: float) -> Array:
    """One where a cell has a mature neighbour within its 3x3 square, zero elsewhere."""
    alpha = grid[:, :, :, 3]
    pooled = np.zeros_like(alpha)
    for down in (-1, 0, 1):
        for across in (-1, 0, 1):
            pooled = np.maximum(pooled, np.roll(np.roll(alpha, down, 1), across, 2))
    return np.asarray((pooled > threshold).astype(np.float64)[:, :, :, None])


def nca_seed(size: int, channels: int) -> Array:
    """A grid of zeros with one cell in the middle, alpha and hidden channels set to one."""
    grid = np.zeros((size, size, channels))
    grid[size // 2, size // 2, 3:] = 1.0
    return grid


def nca_disc_target(size: int, radius: float, colour: tuple[float, float, float]) -> Array:
    """The pattern the automaton is asked to grow: a coloured disc on an empty field."""
    rows, columns = np.mgrid[0:size, 0:size]
    inside = (np.hypot(rows - size // 2, columns - size // 2) < radius).astype(np.float64)
    target = np.zeros((size, size, 4))
    for index, value in enumerate(colour):
        target[:, :, index] = inside * value
    target[:, :, 3] = inside
    return target


def nca_loss(grid: Array, target: Array) -> float:
    """The squared error between the visible channels and the target pattern."""
    return float(((grid[..., :4] - target) ** 2).mean())


def nca_living_cells(grid: Array, threshold: float) -> int:
    """How many cells are mature, which is the size of the growing organism."""
    return int((grid[..., 3] > threshold).sum())
