"""Engine E4, the growing neural cellular automaton (A. Mordvintsev,
E. Randazzo, E. Niklasson and M. Levin, 'Growing Neural Cellular
Automata', Distill, 2020).

Executes :class:`~unde.spec.NeuralCellularAutomatonRule` with no
network.  The rule of the automaton is a small neural network, the
same in every cell, and it has to be learned before the automaton can
be run: the engine therefore trains it in ``_begin`` by
backpropagation through the unrolled automaton, then runs the trained
automaton from a single seed cell and records how the pattern grows.

Training follows the source's second experiment: a pool of grids is
kept, a batch is drawn from it, the worst of the batch is replaced by
the seed, the batch is run for a random number of steps, the squared
error against the target is taken, and the ending grids go back into
the pool.  That is what makes the target an attractor rather than a
place the automaton passes through.  Gradients are normalised per
variable before Adam, as the source does to keep the training stable.

The backward pass is written out by hand: each step is a convolution,
two dense layers with a ReLU between them, a multiplication by the
stochastic mask and a multiplication by the alive mask.  Both masks
are constants of the step, so the gradient passes straight through
them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_nca import (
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
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, NeuralCellularAutomatonRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("size", "channels", "hidden", "radius", "threshold", "dropout", "angle", "iterations",
         "learning_rate", "batch", "pool", "min_steps", "max_steps", "damage_step")


class NeuralCellularAutomatonEngine(SteppedEngine):
    """Engine E4 for the growing neural cellular automaton (see the module docstring)."""

    code = "E4"
    default_max_steps = 120
    substrate_kinds = ("none",)
    time_label = "Step"

    def _values(self, params: dict[str, Any],
                rule: NeuralCellularAutomatonRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, NeuralCellularAutomatonRule)
        v = self._values(params, rule)
        if v["channels"] < 5:
            raise ValueError(f"{spec.id}: the first four channels are colour and alpha, so the "
                             "automaton needs at least one hidden channel")
        if v["size"] < 5:
            raise ValueError(f"{spec.id}: the grid must hold a seed and room to grow")
        if v["hidden"] < 1:
            raise ValueError(f"{spec.id}: the update rule needs a hidden layer")
        if not 0.0 <= v["dropout"] < 1.0:
            raise ValueError(f"{spec.id}: the fraction of updates dropped lies in [0, 1)")
        if not 0.0 < v["threshold"] < 1.0:
            raise ValueError(f"{spec.id}: the maturity threshold lies strictly inside [0, 1]")
        if v["radius"] <= 0 or 2.0 * v["radius"] >= v["size"]:
            raise ValueError(f"{spec.id}: the target disc must fit inside the grid")
        if v["min_steps"] < 1 or v["max_steps"] < v["min_steps"]:
            raise ValueError(f"{spec.id}: the training horizon must be a range of at least one "
                             "step")
        if v["batch"] < 1 or v["pool"] < v["batch"]:
            raise ValueError(f"{spec.id}: the pool must hold at least one batch")
        if v["learning_rate"] <= 0 or v["iterations"] < 0:
            raise ValueError(f"{spec.id}: the learning rate is positive and the number of "
                             "training steps cannot be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, NeuralCellularAutomatonRule)
        v = self._values(params, rule)
        size, channels = int(v["size"]), int(v["channels"])
        return {**v, "synchronous": rule.synchronous, "damaged": rule.damaged,
                "no_alive_masking": rule.no_alive_masking,
                "n": size, "c": channels, "h": int(v["hidden"]),
                "kernels": nca_kernels(v["angle"]),
                "target": nca_disc_target(size, v["radius"], (0.9, 0.3, 0.1)),
                "parameters": nca_parameter_count(channels, int(v["hidden"]))}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("living cells", "loss against the target", "mean alpha", "total mass")

    # ---- the automaton itself -------------------------------------------------

    def _forward(self, c: dict[str, Any], weights: list[NDArray[np.float64]],
                 grid: NDArray[np.float64], mask: NDArray[np.float64]
                 ) -> tuple[NDArray[np.float64], tuple[Any, ...]]:
        """One step of the automaton, returning the new grid and what the backward pass needs."""
        first, bias_one, second, bias_two = weights
        perception = nca_perceive(grid, c["kernels"])
        flat = perception.reshape(-1, 3 * c["c"])
        hidden = flat @ first + bias_one
        rectified = np.maximum(hidden, 0.0)
        change = (rectified @ second + bias_two).reshape(grid.shape)
        moved = grid + change * mask
        alive = (np.ones_like(moved[..., :1]) if c["no_alive_masking"]
                 else nca_alive(moved, c["threshold"]))
        return moved * alive, (flat, hidden, rectified, mask, alive)

    def _mask(self, c: dict[str, Any], rng: Any, shape: tuple[int, ...]) -> NDArray[np.float64]:
        if c["synchronous"]:
            return np.ones(shape)
        return np.asarray((rng.random(shape) > c["dropout"]).astype(np.float64))

    # ---- training -------------------------------------------------------------

    def _train(self, c: dict[str, Any], rng: Any) -> list[NDArray[np.float64]]:
        channels, hidden, size = c["c"], c["h"], c["n"]
        weights = [rng.normal(0.0, np.sqrt(2.0 / (3 * channels)), (3 * channels, hidden)),
                   np.zeros(hidden),
                   np.zeros((hidden, channels)),             # zero, so an untrained cell idles
                   np.zeros(channels)]
        first_moment = [np.zeros_like(w) for w in weights]
        second_moment = [np.zeros_like(w) for w in weights]
        batch, target = int(c["batch"]), c["target"]
        seed = nca_seed(size, channels)
        pool = np.stack([seed] * int(c["pool"]))
        for iteration in range(1, int(c["iterations"]) + 1):
            steps = int(rng.integers(int(c["min_steps"]), int(c["max_steps"]) + 1))
            chosen = rng.choice(len(pool), batch, replace=False)
            grid = pool[chosen].copy()
            losses = ((grid[..., :4] - target) ** 2).mean(axis=(1, 2, 3))
            grid[int(np.argmax(losses))] = seed      # the worst one goes back to the seed
            tape = []
            for _ in range(steps):
                mask = self._mask(c, rng, (batch, size, size, 1))
                grid, cache = self._forward(c, weights, grid, mask)
                tape.append(cache)
            difference = grid[..., :4] - target
            upstream = np.zeros_like(grid)
            upstream[..., :4] = 2.0 * difference / difference.size
            gradients = [np.zeros_like(w) for w in weights]
            for flat, raw, rectified, mask, alive in reversed(tape):
                upstream = upstream * alive
                change = (upstream * mask).reshape(-1, channels)
                gradients[2] += rectified.T @ change
                gradients[3] += change.sum(0)
                through = (change @ weights[2].T) * (raw > 0.0)
                gradients[0] += flat.T @ through
                gradients[1] += through.sum(0)
                back = (through @ weights[0].T).reshape(batch, size, size, 3 * channels)
                for index, kernel in enumerate(c["kernels"]):
                    upstream = upstream + nca_convolve(
                        back[..., index * channels:(index + 1) * channels], kernel[::-1, ::-1])
            for index, gradient in enumerate(gradients):
                norm = float(np.sqrt((gradient**2).sum()))
                if norm > 1e-8:                      # the source's per-variable normalisation
                    gradient = gradient / norm
                first_moment[index] = 0.9 * first_moment[index] + 0.1 * gradient
                second_moment[index] = 0.999 * second_moment[index] + 0.001 * gradient**2
                weights[index] -= c["learning_rate"] * (
                    (first_moment[index] / (1.0 - 0.9**iteration))
                    / (np.sqrt(second_moment[index] / (1.0 - 0.999**iteration)) + 1e-8))
            pool[chosen] = grid
        return weights

    # ---- the run --------------------------------------------------------------

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        weights = self._train(c, rng)
        grid = nca_seed(c["n"], c["c"])[None, ...]
        state.data.update(weights=weights, grid=grid, rng=rng, step=0,
                          trained_loss=nca_loss(grid[0], c["target"]), cut=False)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        grid = d["grid"][0]
        return [float(nca_living_cells(grid[None, ...], c["threshold"])),
                nca_loss(grid, c["target"]),
                float(grid[..., 3].mean()), float(np.abs(grid).sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if c["damaged"] and not d["cut"] and d["step"] >= int(c["damage_step"]):
            d["grid"][:, :, c["n"] // 2:, :] = 0.0       # half the pattern is wiped out
            d["cut"] = True
        mask = self._mask(c, d["rng"], (1, c["n"], c["n"], 1))
        d["grid"], _ = self._forward(c, d["weights"], d["grid"], mask)
        d["step"] += 1
        state.time = float(d["step"])
        if not np.all(np.isfinite(d["grid"])):
            return "the automaton has blown up: the update rule is unstable"
        if nca_living_cells(d["grid"], c["threshold"]) == 0:
            return "every cell has died: the pattern did not take"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        grid = d["grid"][0]
        return {
            "loss": nca_loss(grid, c["target"]),
            "living_cells": nca_living_cells(d["grid"], c["threshold"]),
            "target_cells": int((c["target"][..., 3] > 0.5).sum()),
            "parameters": int(c["parameters"]),
            "steps_run": int(d["step"]),
            "mean_alpha": float(grid[..., 3].mean()),
            "was_damaged": bool(d["cut"]),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        grid = d["grid"][0]
        rows, columns = np.mgrid[0:c["n"], 0:c["n"]]
        return {"row": np.asarray(rows.ravel(), dtype=np.float64),
                "column": np.asarray(columns.ravel(), dtype=np.float64),
                "alpha": np.asarray(grid[..., 3].ravel(), dtype=np.float64),
                "red": np.asarray(grid[..., 0].ravel(), dtype=np.float64),
                "target_alpha": np.asarray(c["target"][..., 3].ravel(), dtype=np.float64)}
