"""Results for the epithelial vertex model (PM-370).  The functions are
re-exported by :mod:`unde.analytic`.

They follow R. Farhadifar, J.-C. Röper, B. Aigouy, S. Eaton and F. Jülicher,
'The influence of cell mechanics, cell-cell interactions, and proliferation
on epithelial packing', Curr. Biol. 17 (2007) 2095-2104 (Box 1, Fig. 1,
Table S1), in units K = 1, A0 = 1 (normalised Lambda and Gamma).
"""

from __future__ import annotations

import math

from scipy.optimize import minimize_scalar

__all__ = ["vertex_hexagon_ground_state", "vertex_polygon_table", "vertex_soft_boundary",
           "vertex_soft_energy"]

#: perimeter of a regular hexagon of unit area
_C = math.sqrt(8 * math.sqrt(3))

#: Table S1 of the source: shares (%) of 3-, 4-, ..., 8- and 9-or-more-sided cells, and mean
#: neighbour number, for the wing disc and the simulated cases I-V (Fig. 1)
_TABLE_S1 = {
    "disc": (1.00, 6.78, 34.61, 38.28, 14.28, 2.17, 0.06, 5.51),
    "I": (0.11, 11.29, 32.10, 28.39, 16.79, 7.31, 4.02, 5.90),
    "II": (8.21, 21.63, 24.39, 16.18, 10.92, 6.63, 12.05, 5.95),
    "III": (0.05, 15.73, 40.62, 29.20, 11.25, 2.70, 0.45, 5.46),
    "IV": (0.02, 7.95, 41.07, 37.72, 11.41, 1.71, 0.12, 5.58),
    "V": (0.02, 6.24, 32.86, 37.32, 18.76, 4.23, 0.57, 5.83),
}

#: the normalised (Lambda, Gamma) of cases I-V (Fig. 1; III and IV are printed with a dash
#: the text layer turns into a 2: -0.85 and -0.32)
CASES = {"I": (0.12, 0.04), "II": (0.0, 0.1), "III": (-0.85, 0.1), "IV": (-0.32, 0.04),
         "V": (0.0, 0.04)}


def vertex_polygon_table(case: str) -> dict[str, float]:
    """Row of Table S1: shares (in %) keyed '3' to '8' and '9+', and 'mean' neighbour number."""
    row = _TABLE_S1[case]
    keys = ["3", "4", "5", "6", "7", "8", "9+", "mean"]
    return dict(zip(keys, row, strict=True))


def vertex_hexagon_ground_state(tension: float, contractility: float) -> tuple[float, float]:
    """Area and energy per cell of the regular hexagonal network, the minimum over A of
    1/2 (A - 1)^2 + Gamma/2 (c sqrt A)^2 + Lambda/2 c sqrt A with c = sqrt(8 sqrt 3) the
    perimeter of a unit hexagon (each bond is shared by two cells).  This is the ground state in
    the source's hexagonal (solid) region of Fig. 1."""
    def e(a: float) -> float:
        p = _C * math.sqrt(a)
        return 0.5 * (a - 1) ** 2 + 0.5 * contractility * p * p + 0.5 * tension * p

    res = minimize_scalar(e, bounds=(1e-9, 4.0), method="bounded",
                          options={"xatol": 1e-12})
    return float(res.x), float(res.fun)


def vertex_soft_boundary(contractility: float) -> float:
    """Line tension below which the network is soft: every cell can take area A0 and the
    preferred perimeter -Lambda/(2 Gamma) together (Fig. 1, blue region) once that perimeter is at
    least the hexagon's, the least perimeter a cell of unit area can have in a tiling.  Hence
    Lambda < -2 c Gamma with c = sqrt(8 sqrt 3)."""
    return float(-2 * _C * contractility)


def vertex_soft_energy(tension: float, contractility: float) -> float:
    """Energy per cell of the soft (degenerate) network, -Lambda^2/(8 Gamma): area term zero and
    Gamma/2 L^2 + Lambda/2 L at its least, L = -Lambda/(2 Gamma)."""
    if not (contractility > 0 and tension < vertex_soft_boundary(contractility)):
        raise ValueError("not in the soft region")
    return float(-tension ** 2 / (8 * contractility))


