"""Pluggable observables.

An observable is a named function of a :class:`~unde.run.results.RunResult`.
Engines record raw output (time series of counts, per-node first-activation
times, events); observables derive quantities from it.  Register your own with
:func:`register`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .run.results import RunResult

Observable = Callable[["RunResult"], Any]
_REGISTRY: dict[str, Observable] = {}


def register(name: str) -> Callable[[Observable], Observable]:
    """Decorator: make ``fn`` available as ``result.observe(name)``."""

    def deco(fn: Observable) -> Observable:
        _REGISTRY[name] = fn
        return fn

    return deco


def available() -> list[str]:
    return sorted(_REGISTRY)


def evaluate(name: str, result: RunResult) -> Any:
    if name not in _REGISTRY:
        raise KeyError(f"unknown observable {name!r}; available: {available()}")
    return _REGISTRY[name](result)


def _n(result: RunResult) -> int:
    return int(result.scalars["n_nodes"])


@register("prevalence")
def prevalence(result: RunResult) -> Any:
    """Fraction of nodes in each recorded state (or active) over time."""
    if not result.series:
        raise ValueError("this run recorded no time series")
    return {k: np.asarray(v, np.float64) / _n(result) for k, v in result.series.items()
            if np.asarray(v).ndim == 1 and k not in {"position", "sum", "min", "max", "std"}}


@register("cascade_size")
def cascade_size(result: RunResult) -> int:
    """Number of nodes ever activated (seeds included)."""
    return int(result.scalars["cascade_size"])


@register("attack_rate")
def attack_rate(result: RunResult) -> float:
    """Fraction of nodes ever activated: the order parameter of spreading models."""
    return float(result.scalars["cascade_size"]) / _n(result)


@register("duration")
def duration(result: RunResult) -> float:
    """Time (or round) of the last state change."""
    return float(result.scalars["duration"])


@register("first_activation_time")
def first_activation_time(result: RunResult) -> Any:
    """Per node: when it was first activated (NaN if never)."""
    return result.node["first_activation_time"]


@register("event_stream")
def event_stream(result: RunResult) -> Any:
    """The recorded events as (t, node, from, to) arrays."""
    if not result.events:
        raise ValueError("this run recorded no event stream")
    return result.events
