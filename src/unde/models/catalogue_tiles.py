"""Specification of Rothemund and Winfree's Tile Assembly Model of batch B04
(PM-523, engine E2).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, TileAssemblyRule

_T = "tests/verification/test_b04_tiles.py::"

TILES = ModelSpec(
    id="PM-523", name="Tile self-assembly", engine="E2",
    summary="Square tiles with labelled edges stick to a growing structure on a grid. A tile joins at an "
            "empty spot when its edges match the neighbours' edges strongly enough: at temperature 1 one "
            "match is enough, at temperature 2 a tile needs two weak matches or one strong one. With "
            "cooperative binding, a handful of tile types can count in binary or build a square of a set "
            "size, like a program.",
    rule=TileAssemblyRule(size_param="N"),
    substrates=("none",),
    variants={"counter-tau1": TileAssemblyRule(size_param="N", temperature=1),
              "square-n2": TileAssemblyRule(size_param="N", tiles="square-n2"),
              "comb": TileAssemblyRule(size_param="N", tiles="comb"),
              "square-2n": TileAssemblyRule(size_param="N", tiles="square-2n"),
              "square-2n-tau1": TileAssemblyRule(size_param="N", tiles="square-2n", temperature=1)},
    params=(
        ParamSpec(name="N", symbol="N", meaning="side of the square to build, or bits of the binary counter",
                  lower=1.0, upper=200.0, default=4.0, default_origin="chosen",
                  default_reason="small enough to watch; the source's figures use 4 and 5"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/335305.335358",
        implemented_from="P. W. K. Rothemund and E. Winfree, 'The program-size complexity of self-assembled "
                         "squares', Proc. 32nd ACM STOC, 459-468 (2000), the authors' extended abstract of "
                         "Feb. 23, 2000 as printed in the proceedings (all 10 pages read)",
        url="https://doi.org/10.1145/335305.335358",
        read="full",
        locations="Sec. 2 (tiles, strength function, configurations, tau-stable assemblies, tile systems, "
                  "Prod and Term, the binary counter of Fig. 1); Sec. 3 (Theorems 1-6, Figs. 2-8); Sec. 4",
        notes="The engine runs the tile sets of Figs. 1, 2a, 2b and 4a, rebuilt from the text and captions "
              "(the figures are poorly legible in the copy read). The O(log N), log* N and Turing-machine "
              "constructions of Theorems 3-5 (Figs. 4b, 5-7) and the complexity bounds of Theorem 6 are not "
              "built. A tile joins when its summed bond strength is at least tau, as Sec. 2 says for "
              "tau = 1 and 2.",
    ),
    analytic=("ta_binary_counter", "ta_square_n2", "ta_comb_square", "ta_square_2n", "ta_assemble",
              "ta_terminal", "ta_free_energy", "ta_is_square", "ta_counter_value"),
    verification=(
        _T + "test_binary_counter_counts_at_temperature_two",
        _T + "test_counter_tiles_are_disordered_at_temperature_one",
        _T + "test_theorem_one_n_squared_tiles_at_temperature_one",
        _T + "test_theorem_two_two_n_tiles_at_temperature_two",
        _T + "test_engine_matches_the_analytic_assembly",
    ),
)

TILE_SPECS = (TILES,)
