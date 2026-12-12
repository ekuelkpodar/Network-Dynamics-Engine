"""Problems: tasks solved on top of the simulation models.

* :mod:`influence`: influence maximization by greedy seed selection
  (Kempe, Kleinberg, Tardos 2003) for Independent Cascade and Linear Threshold;
* :mod:`immunization`: acquaintance immunization (Cohen, Havlin, ben-Avraham
  2003) with its analytic threshold, and random immunization as the baseline;
* :mod:`source_detection`: rumor centrality (Shah & Zaman 2011).

Each method is implemented from the source named in the registry's Problems
tab and checked in ``tests/verification/test_problems.py``.  The registry's
"Early warning" problem lives in :mod:`unde.extremes`.
"""

from .immunization import (
    ImmunizationResult,
    acquaintance_immunization,
    acquaintance_immunization_threshold,
    acquaintance_immunized_fraction,
    component_sizes,
    random_immunization,
)
from .influence import (
    InfluenceResult,
    SpreadEstimate,
    SpreadSample,
    heuristic_seeds,
    influence_maximization,
)
from .source_detection import SourceEstimate, rumor_centrality

__all__ = [
    "ImmunizationResult", "InfluenceResult", "SourceEstimate", "SpreadEstimate", "SpreadSample",
    "acquaintance_immunization", "acquaintance_immunization_threshold",
    "acquaintance_immunized_fraction", "component_sizes", "heuristic_seeds",
    "influence_maximization", "random_immunization", "rumor_centrality",
]
