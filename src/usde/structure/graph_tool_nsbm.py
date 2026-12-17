"""Optional nested stochastic block model through graph-tool (WP-S3, USDE decision D-23).

graph-tool (Peixoto) is distributed through conda-forge and system packages, not PyPI, so
it is not a dependency of USDE and is not installed by any extra. When it can be imported,
:func:`nested_sbm` fits a nested SBM by minimising the description length
(``minimize_nested_blockmodel_dl``, seeded with ``graph_tool.seed_rng``) and reports the
description length and the number of non-empty blocks per level, as information beside D16's
choice; it does not compete with the fitted generators. Without graph-tool the status is
``unavailable`` with the reason. The fitting path has not been run in USDE's tests because
graph-tool is not installed in the test environment; only the ``unavailable`` path is tested.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from unde.substrates.static import StaticGraph

from ._graph import edge_arrays

METHOD = "nested SBM by description-length minimisation (graph-tool minimize_nested_blockmodel_dl; Peixoto 2014)"


def available() -> tuple[bool, str]:
    try:
        import graph_tool.all  # noqa: F401
    except ImportError as e:
        return False, (f"graph-tool is not installed ({e}); it is distributed through conda-forge "
                       "(conda install -c conda-forge graph-tool), not PyPI")
    return True, ""


def nested_sbm(g: StaticGraph, seed: int = 0) -> dict[str, Any]:
    ok, why = available()
    if not ok:
        return {"status": "unavailable", "reason": why, "method": METHOD}
    import graph_tool.all as gt

    t0 = time.perf_counter()
    gt.seed_rng(int(seed))
    np.random.seed(int(seed) % 2**32)  # noqa: NPY002 - graph-tool also draws from numpy's global generator
    src, dst, _ = edge_arrays(g)
    G = gt.Graph(directed=bool(g.directed))
    G.add_vertex(g.n_nodes)
    G.add_edge_list(np.column_stack([src, dst]))
    state = gt.minimize_nested_blockmodel_dl(G)
    levels = [int(s.get_nonempty_B()) for s in state.get_levels()]
    while len(levels) > 1 and levels[-1] == 1 and levels[-2] == 1:
        levels.pop()
    return {"status": "ok", "method": METHOD, "seed": seed, "description_length": float(state.entropy()),
            "blocks_per_level": levels, "seconds": time.perf_counter() - t0}
