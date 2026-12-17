"""D11 symbolic regression: backends (templates, sparse, gplearn, PySR) and the engine."""

from .common import Candidate, compile_expr, fit_constants
from .sparse import stlsq

__all__ = ["Candidate", "compile_expr", "fit_constants", "stlsq"]
