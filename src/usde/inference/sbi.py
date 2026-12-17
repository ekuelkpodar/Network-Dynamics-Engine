"""Simulation-based inference: the simulator INTERFACE only (Bayesian / sbi inference is PROPOSED, not implemented).

A :class:`Simulator` turns a parameter vector into an observed summary by composing
three pieces USDE already has: a calibration model (latent trajectory), an observation
model (reporting, delay, aggregation, noise) and a summary function. This is the
interface a future likelihood-free method (neural posterior estimation, ABC, ...)
would call; no such method and no ``sbi`` dependency are part of USDE. See
``docs/SIMULATION_BASED_INFERENCE.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..observation import ObservationModel, observe
from .calibration.models import CalibrationModel

FloatArray = NDArray[np.float64]

STATUS = "proposed"


@runtime_checkable
class SimulatorProtocol(Protocol):
    """What a simulation-based inference method needs: parameters in, observed summary out."""

    param_names: list[str]

    def __call__(self, theta: Sequence[float] | Mapping[str, float], seed: int | None = None) -> FloatArray: ...


def identity_summary(observations: Mapping[str, FloatArray]) -> FloatArray:
    """The default summary: all observed series, concatenated in column order."""
    return np.concatenate([np.asarray(v, np.float64) for v in observations.values()])


@dataclass
class Simulator:
    """``theta -> summary(observe(model.simulate(theta)))`` with explicit seeds.

    ``observations`` maps each observed column to its observation model and times.
    Each call draws the observation noise from ``np.random.default_rng(seed)``; the
    model's own randomness (stochastic UNDE models) is seeded with the same ``seed``.
    ``seed=None`` returns the expected values (no observation noise) with the model
    seeded at 0.
    """

    model: CalibrationModel
    observations: Mapping[str, tuple[ObservationModel, FloatArray]]
    grid: FloatArray
    summary: Callable[[Mapping[str, FloatArray]], FloatArray] = identity_summary
    param_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.param_names:
            self.param_names = list(self.model.param_names)
        unknown = set(self.param_names) - set(self.model.param_names)
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}")
        self.grid = np.asarray(self.grid, np.float64)

    def __call__(self, theta: Sequence[float] | Mapping[str, float], seed: int | None = None) -> FloatArray:
        if isinstance(theta, Mapping):
            th = {k: float(theta[k]) for k in self.param_names}
        else:
            vals = [float(x) for x in theta]
            if len(vals) != len(self.param_names):
                raise ValueError(f"theta needs {len(self.param_names)} values ({self.param_names})")
            th = dict(zip(self.param_names, vals, strict=True))
        lat = self.model.simulate(th, self.grid, 0 if seed is None else int(seed))
        rng = None if seed is None else np.random.default_rng(seed)
        obs = {c: observe(lat, self.grid, om, rng, t_obs=t) for c, (om, t) in self.observations.items()}
        return np.asarray(self.summary(obs), np.float64)


__all__ = ["STATUS", "Simulator", "SimulatorProtocol", "identity_summary"]
