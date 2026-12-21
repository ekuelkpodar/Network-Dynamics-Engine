"""The catalogue of discovery capabilities D01–D40, with truthful statuses.

Each ID is a *capability label*. The ``package`` field says which real package the
capability belongs to (see ``docs/DISCOVERY_ENGINES.md``). Only capabilities with a
working engine and passing tests are ``implemented``; the rest are ``proposed`` or
``experimental`` with the reason in ``status_reason``.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

from ..schemas import DataKind, DiscoveryEngineSpec, EngineStatus
from .base import DiscoveryEngine


class NotImplementedEngine(LookupError):
    """The capability exists in the catalogue but has no engine that may be run."""


_T: list[DataKind] = ["table"]
_TS: list[DataKind] = ["time-series"]
_TT: list[DataKind] = ["table", "time-series"]
_N: list[DataKind] = ["network"]
_NTS: list[DataKind] = ["network", "time-series"]

# id, name, package, data kinds, summary
_ROWS: list[tuple[str, str, str, list[DataKind], str]] = [
    ("D01", "Data profiling", "statistics", ["table", "time-series", "network"], "Per-variable statistics, data-quality findings and recommendations."),
    ("D02", "Dependence analysis", "statistics", _TT, "Correlations with multiple-testing control, partial correlations, mutual information."),
    ("D03", "Causal discovery", "statistics", _TT, "Causal graph search from observational data (PC, GES and similar)."),
    ("D04", "Change-point detection", "statistics", _TS, "Detect abrupt changes in level, trend or variance."),
    ("D05", "Distribution fitting", "statistics", _T, "Fit and compare candidate probability distributions."),
    ("D06", "Time-series decomposition", "statistics", _TS, "Trend, seasonality and remainder."),
    ("D07", "Anomaly detection", "statistics", _TT, "Flag observations inconsistent with the bulk of the data."),
    ("D08", "Dimensionality reduction", "statistics", _T, "Principal components and related projections."),
    ("D09", "Clustering", "statistics", _T, "Groupings of observations."),
    ("D10", "Feature relevance", "statistics", _T, "Which inputs matter for a target."),
    ("D11", "Symbolic regression", "equations", _TT, "Closed-form equations y = f(x) from tabular data."),
    ("D12", "System identification", "dynamics", _TS, "Sparse identification of dx/dt = f(x, u) from time series."),
    ("D13", "ODE and PDE discovery", "dynamics", _TS, "Governing equations of ordinary and partial differential systems."),
    ("D14", "Network dynamics discovery", "networks", _NTS, "Known network, unknown dynamics: f and g in dx_i/dt = f(x_i) + sum_j A_ij g(x_i, x_j)."),
    ("D15", "Network reconstruction", "networks", _TS, "Known dynamics, unknown network: infer links from node time series."),
    ("D16", "Community and structure inference", "networks", _N, "Which graph generator or growth rule could have produced a network; block structure."),
    ("D17", "Temporal network inference", "networks", _NTS, "Time-varying links."),
    ("D18", "Higher-order interaction inference", "networks", _NTS, "Interactions among groups of more than two nodes."),
    ("D19", "Source localisation", "networks", _NTS, "Where and when a spreading process started."),
    ("D20", "Hidden-node inference", "networks", _NTS, "Evidence for unobserved nodes or states."),
    ("D21", "AutoUNDE model compatibility", "calibration-and-inference", _TT, "Which verified UNDE models could describe the data, and why not."),
    ("D22", "Model calibration", "calibration-and-inference", _TS, "Fit parameters of UNDE models, reference systems and candidates to data."),
    ("D23", "Bayesian inference", "calibration-and-inference", _TS, "Posterior distributions for model parameters."),
    ("D24", "Simulation-based inference", "calibration-and-inference", _TS, "Likelihood-free inference from a simulator."),
    ("D25", "Identifiability analysis", "calibration-and-inference", _TS, "Which parameters the data can determine."),
    ("D26", "Data assimilation", "calibration-and-inference", _TS, "Sequential state and parameter estimation."),
    ("D27", "Model arena", "model-selection", _TS, "Compare models of different kinds under one split and one stated metric."),
    ("D28", "Information criteria and cross-validation", "model-selection", _TT, "AIC, BIC and blocked cross-validation."),
    ("D29", "Extreme-value analysis", "extremes", _TT, "Tails, return levels and power-law tests (wraps unde.extremes)."),
    ("D30", "Early-warning signals", "extremes", _TS, "Critical slowing down and related indicators."),
    ("D31", "Hybrid mechanistic-learned models", "learning", _TS, "Neural corrections to mechanistic models."),
    ("D32", "Koopman and DMD", "learning", _TS, "Linear operators on lifted observables."),
    ("D33", "Reservoir computing", "learning", _TS, "Echo-state forecasting."),
    ("D34", "Scientific foundation model adapters", "learning", ["array"], "Adapters to pretrained models; each declares the data kinds it accepts."),
    ("D35", "Network-dynamics foundation model", "learning", _NTS, "Pretrained model of dynamics on networks."),
    ("D36", "Synthetic data factory", "synthetic-data", _TS, "Ground-truth datasets from reference systems and UNDE models."),
    ("D37", "Literature linking", "knowledge", _TT, "Link findings to published models."),
    ("D38", "Hypothesis generation", "knowledge", _TT, "Propose mechanisms consistent with findings."),
    ("D39", "Experiment design", "knowledge", _TT, "Which measurement would best discriminate candidate models."),
    ("D40", "Research agent", "knowledge", _TT, "Orchestrates the other capabilities."),
]

#: capabilities with an engine, and their status and reason; everything else is "proposed"
_STATUS: dict[str, tuple[EngineStatus, str]] = {
    "D01": ("proposed", "no engine; profiling is built as the function usde.profiling.profile (`usde dataset profile`), "
                        "with the structure fingerprint of network data (usde.structure)."),
    "D36": ("proposed", "no engine; the synthetic factory is built as usde.synthetic (`usde synthetic generate`)."),
    "D11": ("implemented", "templates, sparse and gplearn backends tested; PySR backend tested by the pysr integration test (needs Julia)."),
    "D12": ("implemented", "PySINDy and built-in STLSQ backends tested on Lotka-Volterra, SIR and Lorenz-63; "
                           "weak form experimental."),
    "D14": ("implemented", "built-in STLSQ on a known graph, tested on graph diffusion and Kuramoto (Erdos-Renyi); "
                           "ND2 foundation-model backend is an interface only (unavailable); task "
                           "network-and-dynamics (unknown graph too, alternating D15 and D14) passed its check on "
                           "small diffusion and Kuramoto networks; backend gnn-sr (torch) recovers the diffusion "
                           "coupling, not Kuramoto's."),
    "D15": ("implemented", "per-node sequential thresholding with survival scores, tested on graph diffusion "
                           "(several runs) and Kuramoto (Erdos-Renyi)."),
    "D16": ("implemented", "structure model selection over seven fitted generators: pattern-oriented acceptance, "
                           "parsimony and an ABC random-forest second opinion; tested on six undirected generators "
                           "at n = 500; graph-tool nested SBM is an interface only (unavailable); growth-rule GP "
                           "(task growth-rule-discovery) recovered a constant rule on 5 of 5 ER graphs but linear "
                           "preferential attachment on only 3 of 5 BA graphs: its gate failed. The Laplacian "
                           "renormalization group (task laplacian-rg) gave the expected verdict on 5 of 5 graphs of "
                           "each of four classes; its gate failed on the 3D-lattice specific heat (1.86, not 1.5)."),
    "D17": ("implemented", "switches of a piecewise-constant network (BIC partition on integral-form regressions) and D15 "
                           "per segment; gate passed on graph diffusion and Kuramoto (one switch, 20 nodes, noise 0 and "
                           "1 %, 5 of 5 seeds each, no false switch on controls)."),
    "D18": ("implemented", "pairwise and three-body terms by per-order sparse regression with a BIC order test against "
                           "the pairwise-only model; gate passed on higher-order Kuramoto and simplicial contagion "
                           "(15 nodes, 8 triangles, noise 0 and 1 %, 5 of 5 seeds each, no false triangle on "
                           "controls)."),
    "D20": ("implemented", "hidden-state model of D15's residuals, parallel analysis against run-permuted residuals, "
                           "joint refit for proxy edges, run-permutation tests for driven nodes; gate not passed: one "
                           "hidden node found in 4-5 of 5 seeds and no false source on controls (20 nodes, noise 0 "
                           "and 1 %), but two hidden nodes in 0-2 of 5 (merged or mixed)."),
    "D21": ("implemented", "four written rules over registry rows, ModelSpecs and the data profile; tested."),
    "D22": ("implemented", "deterministic and stochastic calibration tested on synthetic epidemics (known network, "
                           "mean-field, early-epidemic identifiability)."),
    "D24": ("implemented", "ABC rejection, ABC-SMC and NPE (optional sbi extra) for reference systems, ODE candidates "
                           "and UNDE PM-003/PM-005; ABC rejection passes simulation-based calibration on SIR on a "
                           "Barabasi-Albert graph (100 datasets); NPE failed it for beta (81 of 100 at 90 %) and "
                           "carries a warning; ABC-SMC was checked on 20 datasets only."),
    "D27": ("implemented", "D11, D12, D22 and D24 contestants on one blocked split, ranked by held-out RMSE, with "
                           "per-pattern held-out scores; tested on a synthetic network epidemic."),
}

#: engine factories: capability id -> "module:attribute" of a zero-argument constructor
_FACTORIES: dict[str, str] = {
    "D11": "usde.discovery.symbolic.engine:SymbolicRegressionEngine",
    "D12": "usde.discovery.dynamics.engine:SystemIdentificationEngine",
    "D14": "usde.discovery.network.dynamics:NetworkDynamicsEngine",
    "D15": "usde.discovery.network.reconstruction:NetworkReconstructionEngine",
    "D16": "usde.discovery.structure.engine:StructureSelectionEngine",
    "D17": "usde.discovery.network.temporal:TemporalNetworkEngine",
    "D18": "usde.discovery.network.higher_order:HigherOrderInteractionEngine",
    "D20": "usde.discovery.network.hidden:HiddenNodeEngine",
    "D21": "usde.inference.compatibility:CompatibilityEngine",
    "D22": "usde.inference.calibration.engine:CalibrationEngine",
    "D24": "usde.inference.likelihood_free.engine:SbiEngine",
    "D27": "usde.arena:ModelArenaEngine",
}


def register(engine_id: str, factory: str, status: EngineStatus, reason: str) -> None:
    """Register an engine factory (used by later phases as they are built)."""
    _FACTORIES[engine_id] = factory
    _STATUS[engine_id] = (status, reason)


def catalogue() -> list[DiscoveryEngineSpec]:
    """All capabilities, in ID order."""
    out = []
    for eid, name, package, kinds, summary in _ROWS:
        status, reason = _STATUS.get(eid, ("proposed", "not built yet"))
        if eid in _FACTORIES and status == "implemented":
            try:
                return_spec = _construct(eid).metadata()
                out.append(return_spec)
                continue
            except ImportError as e:  # an optional dependency is missing
                status, reason = "blocked", f"needs an optional dependency: {e}"
        out.append(DiscoveryEngineSpec(id=eid, name=name, package=package, status=status, summary=summary,
                                       data_kinds=kinds, status_reason=reason))
    return out


def spec(engine_id: str) -> DiscoveryEngineSpec:
    for s in catalogue():
        if s.id == engine_id:
            return s
    raise KeyError(f"unknown discovery capability {engine_id!r}")


def _construct(engine_id: str) -> DiscoveryEngine:
    mod, _, attr = _FACTORIES[engine_id].partition(":")
    factory: Callable[[], DiscoveryEngine] = getattr(import_module(mod), attr)
    return factory()


def get_engine(engine_id: str) -> DiscoveryEngine:
    """The engine for ``engine_id``; raises :class:`NotImplementedEngine` unless it may be run."""
    ids = {r[0] for r in _ROWS}
    if engine_id not in ids:
        raise NotImplementedEngine(f"unknown discovery capability {engine_id!r}")
    status, reason = _STATUS.get(engine_id, ("proposed", "not built yet"))
    if engine_id not in _FACTORIES or status not in ("implemented", "experimental"):
        raise NotImplementedEngine(f"{engine_id} is {status}: {reason}")
    return _construct(engine_id)
