"""Specification of the coverage-control model of batch B08 (PM-464, engine
E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import CoverageControlRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b08_coverage.py::"
_F2 = "Fig. 2 of the source"
_R: dict[str, Any] = {f"{k}_param": k for k in ("agents", "gain", "sharp", "cx", "cy", "half_width",
                                                 "cells", "move", "dt")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper, default=default,
                     default_origin=origin, default_reason=reason)


COVERAGE = ModelSpec(
    id="PM-464", name="Coverage control (Voronoi)", engine="E4",
    summary="Mobile sensors spread out to cover a region where some places matter more than others. "
            "Each sensor takes charge of the ground closer to it than to any other, and moves towards "
            "the centre of mass of that ground. The team settles where every sensor sits at the centre "
            "of its own patch.",
    rule=CoverageControlRule(**_R),
    variants={"lloyd": CoverageControlRule(**_R, discrete=True)},
    substrates=("none",),
    params=(
        _p("agents", "n", "sensors in the region", 16, "the source's figures use 32 and 16 sensors; 16 "
           "keeps a run quick", lower=1, upper=200),
        _p("gain", "k_prop", "gain of the control law of Eq. 6", 1.0, _F2 + " (k_prop = 1)",
           origin="source"),
        _p("sharp", "a", "sharpness of the Gaussian density exp(-a ||q - centre||^2)", 5.0,
           _F2 + " (phi = exp(5(-x^2 - y^2)))", origin="source"),
        _p("cx", "x0", "x of the density's centre", 0.0, _F2 + ", where the density is centred in Q",
           origin="source", lower=-10.0, upper=10.0),
        _p("cy", "y0", "y of the density's centre", 0.0, _F2 + ", where the density is centred in Q",
           origin="source", lower=-10.0, upper=10.0),
        _p("half_width", "w", "half-width of the square region Q", 1.0,
           "the source uses a convex polygon of its own; a square of side 2 holds the Fig. 2 density"),
        _p("cells", "m", "grid points a side used for the integrals", 90,
           "the cost and the centroids change by less than 0.2% when the grid is doubled",
           lower=10, upper=400),
        _p("move", "alpha", "fraction of the way to the centroid in the lloyd variant", 1.0,
           "1 is the classic Lloyd step, a jump to the centroid", upper=1.0),
        _p("dt", "dt", "length of a step of the continuous-time law", 0.5,
           "k_prop dt = 1/2, short enough that no sensor passes its centroid", upper=100.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tra.2004.824698",
        implemented_from="J. Cortes, S. Martinez, T. Karatas and F. Bullo, 'Coverage control for mobile "
                         "sensing networks', IEEE Trans. Robotics and Automation 20 (2004), the authors' "
                         "arXiv copy (math/0212212)",
        url="https://arxiv.org/abs/math/0212212",
        read="full",
        locations="Sections II-III: Eqs. 1, 3, 4, 5, 6, 7, 8; Propositions III.1 and III.3; Fig. 2",
        notes="The region Q is a square carrying the Fig. 2 Gaussian density on a grid of cells, so every "
              "integral of Section II is a sum over cells and the Voronoi partition is read off the grid; "
              "the source works with exact polygons. Sections IV-VI (asynchronous distributed "
              "implementations, vehicles with wheeled dynamics, and the geometric-pattern density "
              "functions) are not built.",
    ),
    analytic=("coverage_cells", "coverage_assign", "coverage_cost", "coverage_centroids", "coverage_split"),
    verification=(
        _T + "test_parallel_axis_theorem",
        _T + "test_voronoi_partition_is_the_best_one",
        _T + "test_gradient_of_the_cost",
        _T + "test_continuous_time_lloyd_descent",
        _T + "test_discrete_time_lloyd_descent",
        _T + "test_sensors_gather_where_the_density_is",
    ),
)

COVERAGE_SPECS = (COVERAGE,)
