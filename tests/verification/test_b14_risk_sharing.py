"""PM-425, consumption risk-sharing with social collateral.

Checked against A. Ambrus, M. Mobius and A. Szeidl, 'Consumption risk-sharing
in social networks' (working paper, November 2012): transfers obey the
enforcement constraint |t_ij| <= c(i, j) and satisfy the first-order
conditions of Proposition 4; agents split into risk-sharing islands with
equal consumption inside and saturated links between (Proposition 5); equal
sharing holds exactly under the perimeter-area condition of Proposition 1;
the dispersions and island counts of Figure 5 (100 agents on a circle and
on a torus, uniform shocks) are reproduced, as is the faster decay on the
plane than on the line (Proposition 2).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic import equal_sharing_feasible, equal_sharing_supported
from unde.engines.e8_risk_sharing import islands, link_list, share
from unde.models.catalogue import SPECS
from unde.substrates import complete, erdos_renyi, lattice, ring

MODEL = next(spec for spec in SPECS if spec.id == "PM-425")


def _state(graph, c: float, seed: int):
    i, j, _ = link_list(graph)
    cap = np.full(i.size, c)
    e = np.random.default_rng(seed).uniform(-1, 1, graph.n_nodes)
    t, x = share(e, i, j, cap)
    return i, j, cap, e, t, x


def test_transfers_respect_capacities_and_are_optimal() -> None:
    """Budgets balance, every |t_ij| <= c(i, j), and each link meets Proposition 4: equal
    consumption across a link that is not full, the giver at least as well off across a full
    one (so the convex programme is at its optimum)."""
    g = erdos_renyi(60, 4, seed=1)
    for seed in range(5):
        i, j, cap, e, t, x = _state(g, 0.3, seed)
        assert abs(x.sum() - e.sum()) < 1e-9
        assert np.all(np.abs(t) <= cap + 1e-12)
        free = np.abs(t) < cap - 1e-6
        assert np.abs(x[i[free]] - x[j[free]]).max() < 1e-4
        full = ~free
        giver_richer = np.where(t[full] > 0, x[i[full]] - x[j[full]], x[j[full]] - x[i[full]])
        assert giver_richer.min() > -1e-4


def test_islands_share_equally_and_links_between_are_full() -> None:
    """Proposition 5: inside an island consumption is the same; every link between two
    islands carries its full capacity."""
    g = lattice([10, 10], periodic=True)
    i, j, cap, _e, t, x = _state(g, 0.25, 7)
    lab = islands(g.n_nodes, i, j, t, cap, x)
    for k in np.unique(lab):
        assert np.ptp(x[lab == k]) < 1e-4
    between = lab[i] != lab[j]
    assert between.any() and np.allclose(np.abs(t[between]), cap[between], atol=1e-6)


def test_equal_sharing_matches_proposition_1() -> None:
    """On the complete graph of 4 agents with links worth c and +-1 shocks (support length
    S = 2), Proposition 1 asks a[F] >= (1 - |F|/4) S, i.e. c >= 1/2. With c = 1/2 every run
    is one island; with c = 0.4 some seasons split. Per state, the engine shares equally
    exactly when the linear feasibility check says it can."""
    links = lambda c: [(a, b, c) for a in range(4) for b in range(a + 1, 4)]  # noqa: E731
    assert equal_sharing_supported(4, links(0.5), 2.0)
    assert not equal_sharing_supported(4, links(0.4), 2.0)
    k4 = complete(4)
    ok = simulate(MODEL, k4, {"capacity": 1.5, "periods": 60}, seed=1, variant="binary_shocks")
    assert ok.scalars["full_sharing_share"] == 1.0
    bad = simulate(MODEL, k4, {"capacity": 1.2, "periods": 60}, seed=1, variant="binary_shocks")
    assert bad.scalars["full_sharing_share"] < 1.0
    g = erdos_renyi(12, 4, seed=2)
    for seed in range(20):
        i, j, cap, e, t, x = _state(g, 0.35, seed)
        one = islands(12, i, j, t, cap, x).max() == 0
        assert one == equal_sharing_feasible(e, list(zip(i, j, cap, strict=True)))


def test_figure_5_line_and_plane() -> None:
    """Figure 5: 100 agents with uniform shocks (autarky SDISP 0.556 there for one draw,
    1/sqrt(3) on average). Capacity 1, 1.4, 2 per agent gives on the circle SDISP 0.246,
    0.199, 0.148 with 30, 17, 13 islands, and on the torus 0.127, 0.035, 0 with 17, 4, 1
    islands (one typical realisation each; here averaged over 40 seasons)."""
    paper = {("line", 1.0): (0.246, 30), ("line", 1.4): (0.199, 17), ("line", 2.0): (0.148, 13),
             ("plane", 1.0): (0.127, 17), ("plane", 1.4): (0.035, 4), ("plane", 2.0): (0.0, 1)}
    graphs = {"line": ring(100), "plane": lattice([10, 10], periodic=True)}
    for (name, c), (sd, isl) in paper.items():
        s = simulate(MODEL, graphs[name], {"capacity": c, "periods": 40}, seed=3).scalars
        assert abs(s["autarky_sdisp"] - 1 / np.sqrt(3)) < 0.02
        assert abs(s["sdisp"] - sd) < 0.03 + 0.35 * sd
        assert abs(s["mean_islands"] - isl) < 3 + 0.35 * isl


def test_plane_beats_line_as_capacity_grows() -> None:
    """Proposition 2: on the line dispersion falls only like 1/c, on the plane much faster,
    so the plane-to-line ratio of SDISP falls as capacity grows."""
    ratio = []
    for c in (0.5, 1.0, 2.0):
        line = simulate(MODEL, ring(144), {"capacity": c, "periods": 20}, seed=5).scalars
        plane = simulate(MODEL, lattice([12, 12], periodic=True), {"capacity": c, "periods": 20},
                         seed=5).scalars
        ratio.append(plane["sdisp"] / line["sdisp"])
        assert line["sdisp"] * c > 0.12
    assert ratio[0] > ratio[1] > ratio[2] and ratio[2] < 0.2
