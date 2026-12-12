"""UNDE: the Universal Network Dynamics Engine.

    import unde
    g = unde.graphs.erdos_renyi(10_000, mean_degree=10, seed=1)
    run = unde.simulate("SIR", g, beta=0.3, initial=5, seed=42)
    ens = unde.ensemble("SIR", g, beta=0.3, n=100, seed=42)
"""

from . import analytic, extremes, models, observables
from . import substrates as graphs
from .explain import explain
from .registry import load_registry
from .run import (
    EnsembleResult,
    InitSpec,
    LiveEnsemble,
    LiveRun,
    RunConfig,
    RunResult,
    StopSpec,
    ensemble,
    rerun,
    simulate,
    to_json,
    to_python,
)
from .substrates import StaticGraph

from . import problems  # isort: skip  (imports the engines, which need .run loaded first)

__version__ = "0.1.0"

__all__ = [
    "EnsembleResult", "InitSpec", "LiveEnsemble", "LiveRun", "RunConfig", "RunResult", "StaticGraph", "StopSpec",
    "analytic", "ensemble", "explain", "extremes", "graphs", "load_registry", "models", "observables", "problems",
    "rerun", "simulate", "to_json", "to_python",
]
