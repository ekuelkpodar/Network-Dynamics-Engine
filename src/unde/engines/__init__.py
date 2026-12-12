"""Computational engines: E1-E8, E10 and E13."""

from __future__ import annotations

from .base import STOP_REASONS, BatchOutput, Compiled, Engine
from .e1_discrete import DiscreteStateEngine
from .e2_monotone import MonotoneActivationEngine
from .e3_linear import LinearOperatorEngine
from .e4_ode import OdeEngine
from .e5_point import PointProcessEngine
from .e6_branching import BranchingEngine
from .e7_load import LoadEngine
from .e8_flow import FlowEngine
from .e10_structural import StructuralEngine
from .e13_network_solver import NetworkSolverEngine

ENGINES: dict[str, Engine] = {
    "E1": DiscreteStateEngine(),
    "E2": MonotoneActivationEngine(),
    "E3": LinearOperatorEngine(),
    "E4": OdeEngine(),
    "E5": PointProcessEngine(),
    "E6": BranchingEngine(),
    "E7": LoadEngine(),
    "E8": FlowEngine(),
    "E10": StructuralEngine(),
    "E13": NetworkSolverEngine(),
}

__all__ = ["ENGINES", "STOP_REASONS", "BatchOutput", "Compiled", "Engine"]
