"""Simulation-based inference: the simulator that the likelihood-free methods of D24 call.

A :class:`Simulator` turns a parameter vector into an observed summary by composing
three pieces USDE already has: a calibration model (latent trajectory), an observation
model (reporting, delay, aggregation, noise) and a summary function. The methods
(ABC rejection, ABC-SMC, neural posterior estimation) are in
:mod:`usde.inference.likelihood_free`; see ``docs/SIMULATION_BASED_INFERENCE.md``.
Likelihood-based Bayesian inference (D23) is still PROPOSED.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..observation import ObservationModel, observe
from .calibration.models import CalibrationModel

FloatArray = NDArray[np.float64]

#: D24 (likelihood-free inference) is implemented; D23 (likelihood-based Bayes) is not
STATUS = "implemented"


@runtime_checkable
class SimulatorProtocol(Protocol):
    """What a simulation-based inference method needs: parameters in, observed summary out."""

    param_names: list[str]

    def __call__(self, theta: Sequence[float] | Mapping[str, float], seed: int | None = None) -> FloatArray: ...


def identity_summary(observations: Mapping[str, FloatArray]) -> FloatArray:
    """The default summary: all observed series, concatenated in column order."""
    return np.concatenate([np.asarray(v, np.float64) for v in observations.values()])


def log_series_summary(observations: Mapping[str, FloatArray]) -> FloatArray:
    """All observed series as ``log(1 + max(y, 0))``, concatenated in column order."""
    return np.concatenate([np.log1p(np.clip(np.asarray(v, np.float64), 0.0, None)) for v in observations.values()])


@dataclass
class PatternsSummary:
    """The epidemic patterns (:func:`usde.inference.patterns.summary_vector`) of each observed column.

    ``times`` gives each column's observation times. A column observed as ``cumulative``
    or ``removed`` gives its own final size.
    """

    times: Mapping[str, FloatArray]
    cumulative_columns: Sequence[str] = ()

    def __call__(self, observations: Mapping[str, FloatArray]) -> FloatArray:
        from .patterns import summary_vector

        parts = []
        for c, y in observations.items():
            cum = y if c in self.cumulative_columns else None
            parts.append(summary_vector(self.times[c], y, cumulative=cum))
        return np.concatenate(parts)

    def names(self) -> list[str]:
        from .patterns import summary_names

        return [n for c in self.times for n in summary_names(c)]


@dataclass
class Simulator:
    """``theta -> summary(observe(model.simulate(theta)))`` with explicit seeds.

    ``observations`` maps each observed column to its observation model and times.
    Each call draws the observation noise from ``np.random.default_rng(seed)``; the
    model's own randomness (stochastic UNDE models) is seeded with the same ``seed``.
    ``seed=None`` returns the expected values (no observation noise) with the model
    seeded at 0.

    ``realisation="one"`` simulates ONE stochastic realisation (``simulate_one``, when
    the model has it), which is the generative model likelihood-free inference needs;
    ``"mean"`` (the default, as before) uses the model's ``simulate`` (for UNDE models
    the mean of its realisations).
    """

    model: CalibrationModel
    observations: Mapping[str, tuple[ObservationModel, FloatArray]]
    grid: FloatArray
    summary: Callable[[Mapping[str, FloatArray]], FloatArray] = identity_summary
    param_names: list[str] = field(default_factory=list)
    realisation: Literal["mean", "one"] = "mean"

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
        sd = 0 if seed is None else int(seed)
        one = getattr(self.model, "simulate_one", None) if self.realisation == "one" else None
        lat = one(th, self.grid, sd) if one is not None else self.model.simulate(th, self.grid, sd)
        rng = None if seed is None else np.random.default_rng(seed)
        obs = {c: observe(lat, self.grid, om, rng, t_obs=t) for c, (om, t) in self.observations.items()}
        return np.asarray(self.summary(obs), np.float64)


__all__ = ["STATUS", "PatternsSummary", "Simulator", "SimulatorProtocol", "identity_summary", "log_series_summary"]
