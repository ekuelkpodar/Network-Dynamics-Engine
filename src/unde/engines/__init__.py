"""Computational engines.  Phase 1 provides E1, E2 and E3."""

from __future__ import annotations

from .base import STOP_REASONS, BatchOutput, Compiled, Engine
from .e1_discrete import DiscreteStateEngine
from .e2_monotone import MonotoneActivationEngine
from .e3_linear import LinearOperatorEngine

ENGINES: dict[str, Engine] = {
    "E1": DiscreteStateEngine(),
    "E2": MonotoneActivationEngine(),
    "E3": LinearOperatorEngine(),
}

__all__ = ["ENGINES", "STOP_REASONS", "BatchOutput", "Compiled", "Engine"]
