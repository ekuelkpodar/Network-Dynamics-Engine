"""Specification of the epithelial vertex model of batch B13 (PM-370, engine E13).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, SourceRef, VertexModelRule
from ._b13 import p, wiring

_T = "tests/verification/test_b13_vertex.py::"
_R = wiring("tension", "contractility", "start_side", "divisions", "growth_steps", "t1_length",
            "t2_area", "tolerance")

VERTEX = ModelSpec(
    id="PM-370", name="Epithelial vertex model", engine="E13",
    summary="A sheet of cells seen from above, each cell a polygon sharing its edges and corners "
            "with its neighbours. Every cell wants a certain area, every junction between cells "
            "pulls with a line tension and every cell's rim contracts, and the corners move until "
            "these forces balance. Cells grow and divide one at a time; edges that shrink to "
            "nothing swap neighbours and tiny cells drop out. The balance of tension and "
            "contractility sets how many sides the cells end up with, and how far the pattern "
            "is from a honeycomb.",
    rule=VertexModelRule(**_R),
    substrates=("none",),
    params=(
        p("tension", "Lambda", "line tension of every cell-cell junction, in units of K A0^(3/2)",
          0.12, "0.12, the source's case I, its best fit to the wing disc (Fig. 1, Fig. 3)",
          origin="source", lower=-10.0, upper=10.0),
        p("contractility", "Gamma", "contractility of each cell's perimeter, in units of K A0",
          0.04, "0.04, the source's case I", origin="source", upper=10.0),
        p("start_side", "n_0", "side of the starting honeycomb (n_0 x n_0 cells)", 6.0,
          "six, the source's 36 starting cells", origin="source", lower=2.0, upper=200.0),
        p("divisions", "D", "number of cell divisions", 200.0, "two hundred, about 2.5 "
          "generations (the source grows to about 10,000 cells)", upper=1e6),
        p("growth_steps", "s", "relaxed steps in which a dividing cell doubles its preferred area",
          3.0, "three ('small quasistatic steps' in the source)", lower=1.0, upper=1000.0),
        p("t1_length", "l_T1", "bond length below which a T1 process swaps neighbours", 0.05,
          "0.05 of the square root of the preferred area (the source gives no number)",
          lower=1e-6, upper=1.0),
        p("t2_area", "a_T2", "area below which a triangular cell is removed", 0.05,
          "0.05 of the preferred area (the source gives no number)", lower=1e-9, upper=1.0),
        p("tolerance", "tol", "relaxation stops when the relative energy change falls below this",
          1e-12, "1e-12 (the source relaxes to 1e-8)", lower=1e-16, upper=1e-2),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.cub.2007.11.049",
        implemented_from="R. Farhadifar, J.-C. Röper, B. Aigouy, S. Eaton and F. Jülicher, 'The "
                         "influence of cell mechanics, cell-cell interactions, and proliferation "
                         "on epithelial packing', Curr. Biol. 17 (2007) 2095-2104, with its "
                         "Supplemental Data",
        url="https://doi.org/10.1016/j.cub.2007.11.049",
        read="full",
        locations="Box 1 (energy function, force balance, normalised parameters), Fig. 1 (ground-"
                  "state diagram, cases I-V), Results (proliferation rules, packing geometry, "
                  "laser ablation), Supplemental Experimental Procedures (periodic box, conjugate "
                  "gradients, T1 and T2 processes, relaxation threshold), Table S1 (polygon class "
                  "distributions), Table S3 (T1 and T2 rates), Fig. S1",
        substitute=False,
        notes="Read from the copy in the Max Planck Institute of Molecular Cell Biology and "
              "Genetics publication repository (fetched as text) and the Supplemental Data from "
              "the Max Planck Institute for the Physics of Complex Systems group page; Ekue "
              "approved these author copies. Choices: daughters return to the reference "
              "preferred area (the text says they inherit the parent's parameters, which after "
              "growth would be the doubled area); the T1 and T2 thresholds are not printed "
              "(0.05 here); a T1 creates a bond 1.5 times the threshold; every bond has the same "
              "line tension, so laser ablation (which needs the cut bond's tension set to zero) "
              "and the annealing noise of the Supplement are not built.",
    ),
    analytic=("vertex_hexagon_ground_state", "vertex_soft_boundary", "vertex_soft_energy",
              "vertex_polygon_table"),
    verification=(
        _T + "test_relaxed_honeycomb_is_the_hexagonal_ground_state",
        _T + "test_soft_network_cells_take_their_preferred_area_and_perimeter",
        _T + "test_case_i_packing_matches_table_s1",
        _T + "test_case_v_packing_matches_table_s1",
        _T + "test_contractility_without_tension_broadens_the_distribution",
    ),
)

VERTEX_SPECS = (VERTEX,)
