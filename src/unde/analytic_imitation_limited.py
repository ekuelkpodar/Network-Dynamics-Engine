"""Results for limited imitation contagion (PM-386).  Re-exported by
:mod:`unde.analytic`."""

from __future__ import annotations

__all__ = ["tent_map"]


def tent_map(x: float, r: float = 2.0) -> float:
    """T_r(x) = r x for x <= 1/2 and r (1 - x) above (Dodds, Harris, Danforth
    2013).  T2 is the probabilistic response, and the average over on
    thresholds uniform on [0, 1/2] and off thresholds uniform on [1/2, 1] of
    the deterministic response: P(on <= x < off) = T2(x).  Its fixed point
    in (0, 1] is 2/3.  Exact."""
    return r * x if x <= 0.5 else r * (1.0 - x)
