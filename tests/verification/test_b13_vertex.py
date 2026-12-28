"""PM-370, the epithelial vertex model.

Checked against R. Farhadifar, J.-C. Röper, B. Aigouy, S. Eaton and
F. Jülicher, Curr. Biol. 17 (2007) 2095-2104: the hexagonal ground state of
the solid region and the degenerate soft network of Fig. 1, and the polygon
class distributions grown by repeated division (Table S1) for cases I, II
and V.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_vertex import (
    CASES,
    vertex_hexagon_ground_state,
    vertex_polygon_table,
    vertex_soft_boundary,
    vertex_soft_energy,
)
from unde.engines.e13_vertex import HEX_PERIMETER, hexagonal_network
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-370")


def _grow(case: str, divisions: int, seed: int = 1) -> dict[str, float]:
    lam, gam = CASES[case]
    run = simulate(MODEL, None, {"tension": lam, "contractility": gam, "divisions": divisions},
                   seed=seed)
    return run.scalars | {"areas": run.node["area"], "sides": run.node["sides"],
                          "perims": run.node["perimeter"]}


def test_relaxed_honeycomb_is_the_hexagonal_ground_state() -> None:
    """In the solid region a relaxed honeycomb keeps regular hexagons at the area and energy that
    minimise the energy of one hexagon (Box 1 with Fig. 1's gray region)."""
    for lam, gam in (CASES["I"], CASES["II"], CASES["V"], (0.3, 0.02)):
        net = hexagonal_network(6)
        net.relax(lam, gam, 1e-14)
        area, energy = vertex_hexagon_ground_state(lam, gam)
        assert np.allclose(net.areas(), area, rtol=1e-5)
        assert np.allclose(net.perimeters(), HEX_PERIMETER * np.sqrt(area), rtol=1e-5)
        assert abs(net.energy(lam, gam) / 36 - energy) < 1e-7
        assert lam > vertex_soft_boundary(gam)


def test_soft_network_cells_take_their_preferred_area_and_perimeter() -> None:
    """Case III lies in the soft region (Lambda < -2 sqrt(8 sqrt 3) Gamma): after divisions every
    cell has area A0 and perimeter -Lambda/(2 Gamma) = 4.25, the energy per cell is
    -Lambda^2/(8 Gamma), area does not depend on neighbour number, and no cell is removed."""
    lam, gam = CASES["III"]
    assert lam < vertex_soft_boundary(gam)
    grown = _grow("III", 20)
    assert np.allclose(grown["areas"], 1.0, atol=1e-4)
    assert np.allclose(grown["perims"], -lam / (2 * gam), atol=1e-3)
    assert abs(grown["energy_per_cell"] - vertex_soft_energy(lam, gam)) < 1e-6
    assert grown["t2"] == 0 and grown["cells"] == 36 + 20


def _off(grown: dict[str, float], case: str) -> dict[str, float]:
    """Gap in percentage points between the grown shares and Table S1, per polygon class."""
    table = vertex_polygon_table(case)
    out = {str(k): abs(100 * grown[f"share_{k}"] - table[str(k)]) for k in range(4, 9)}
    out["9+"] = abs(100 * grown["share_9"] - table["9+"])
    return out


def test_case_i_packing_matches_table_s1() -> None:
    """Case I (Lambda = 0.12, Gamma = 0.04) grown from 36 to about 300 cells: pentagons,
    heptagons, octagons and larger within 4.5 percentage points of Table S1, hexagons within 7,
    and the mean area rising with the number of sides (Lewis's law) with hexagons near the
    disc's 108% of the mean.  Squares come out at about 4-6% against the table's 11.3% (gap,
    REGISTRY_ISSUES 38.B.3)."""
    grown = _grow("I", 300)
    off = _off(grown, "I")
    assert max(off["5"], off["7"], off["8"], off["9+"]) < 4.5, off
    assert off["6"] < 7.0, off
    a, n = grown["areas"], grown["sides"]
    rel = {k: a[n == k].mean() / a.mean() for k in (5, 6, 7)}
    assert rel[5] < rel[6] < rel[7]
    assert abs(rel[6] - 1.08) < 0.1


def test_case_v_packing_matches_table_s1() -> None:
    """Case V (Lambda = 0, Gamma = 0.04): hexagons most common, and squares, pentagons,
    hexagons, octagons and larger within 5.5 percentage points of Table S1.  Heptagons come out
    about 5-6 points high (gap, REGISTRY_ISSUES 38.B.3)."""
    grown = _grow("V", 200)
    off = _off(grown, "V")
    assert max(off["4"], off["5"], off["6"], off["8"], off["9+"]) < 5.5, off
    assert grown["share_6"] == max(grown[f"share_{k}"] for k in range(3, 10))


def test_contractility_without_tension_broadens_the_distribution() -> None:
    """Case II (Lambda = 0, Gamma = 0.1) gives far more cells with 4 sides and with 9 or more
    than case V, as in Table S1 (21.6% and 12.1% against 6.2% and 0.6%)."""
    two, five = _grow("II", 200), _grow("V", 200)
    assert two["share_4"] > five["share_4"] + 0.08
    assert two["share_9"] > five["share_9"] + 0.04
    assert np.std(two["sides"]) > np.std(five["sides"]) + 0.4
