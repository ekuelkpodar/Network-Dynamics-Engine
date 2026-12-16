"""Validation helpers shared by discovery engines: splits, Pareto fronts, residual diagnostics."""

from .pareto import pareto_front
from .residuals import SHAPIRO_MAX, residual_diagnostics
from .splits import split_indices

__all__ = ["SHAPIRO_MAX", "pareto_front", "residual_diagnostics", "split_indices"]
