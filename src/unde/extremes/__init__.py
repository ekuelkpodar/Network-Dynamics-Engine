"""Tools for rare and extreme outcomes.

* :mod:`tails`: empirical CCDF, power-law tail fits with uncertainty,
  goodness of fit and comparison with alternatives;
* :mod:`evt`: generalised Pareto and generalised extreme value fits, return
  levels with intervals;
* :mod:`early_warning`: rolling variance, autocorrelation and skewness with
  trend tests;
* :mod:`basin`: basin stability;
* :mod:`splitting`: multilevel splitting for rare-event probabilities.

Every estimator is checked in ``tests/verification/test_extremes.py`` against
synthetic data with a known answer.
"""

from .basin import (
    BasinStability,
    basin_stability,
    model_basin_stability,
    proportion,
    wilson_interval,
)
from .early_warning import EarlyWarning, detrend, early_warning, kendall_tau, rolling_indicators
from .evt import GEVFit, GPDFit, block_maxima, fit_gev, fit_gpd, mean_excess
from .splitting import SplittingResult, model_rare_event, multilevel_splitting
from .tails import Comparison, TailFit, ccdf, compare, fit_power_law, sample_power_law

__all__ = [
    "BasinStability", "Comparison", "EarlyWarning", "GEVFit", "GPDFit", "SplittingResult",
    "TailFit", "basin_stability", "block_maxima", "ccdf", "compare", "detrend", "early_warning",
    "fit_gev", "fit_gpd", "fit_power_law", "kendall_tau", "mean_excess", "model_basin_stability",
    "model_rare_event", "multilevel_splitting", "proportion", "rolling_indicators",
    "sample_power_law", "wilson_interval",
]
