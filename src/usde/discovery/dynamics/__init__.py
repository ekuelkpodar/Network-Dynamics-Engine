"""D12 system identification: sparse candidate equations dx/dt = f(x) from time series."""

from .engine import OPTIONS, RANKING_RULE, SystemIdentificationEngine, recommend

__all__ = ["OPTIONS", "RANKING_RULE", "SystemIdentificationEngine", "recommend"]
