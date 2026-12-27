"""Specification of self-healing distribution networks of batch B11 (PM-394,
engine E10).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, SelfHealingRule, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_selfhealing.py::"
_R = wiring("side", "redundancy", "rewiring", "attach", "min_failures", "max_failures", "steps",
            "trials")

SELF_HEALING = ModelSpec(
    id="PM-394", name="Self-healing network", engine="E10",
    summary="How a power or water network that runs as a tree can repair itself after many "
            "lines fail. Each customer is fed from one source along a tree of working lines, "
            "and some spare lines are kept switched off. When lines break, the customers cut "
            "off ask their neighbours for a connection and switch on spare lines until no more "
            "can be reconnected. How much service comes back depends on how many spares there "
            "are and on the shape of the network: a few long-distance lines help a street "
            "grid a great deal.",
    rule=SelfHealingRule(**_R),
    variants={"small_world": SelfHealingRule(**_R, topology="small_world"),
              "scale_free": SelfHealingRule(**_R, topology="scale_free")},
    substrates=("none",),
    params=(
        p("side", "L", "side of the square grid; the network has N = L^2 nodes", 100.0,
          "a hundred, for the 10^4 nodes of the source's Figs. 2-3", origin="source",
          lower=2.0, upper=1000.0),
        p("redundancy", "r", "share of the links outside the tree that are dormant backups",
          0.3, "0.3, the value of the source's Fig. 3", origin="source", upper=1.0),
        p("rewiring", "p", "chance that a grid link is rewired to a random node (small world "
          "only)", 0.2, "0.2, the value of the source's Figs. 2c and 3", origin="source",
          upper=1.0),
        p("attach", "m", "links each new node brings (Barabasi-Albert only)", 2.0,
          "two, which gives the mean degree four of the square grid; the source does not "
          "say", lower=1.0, upper=100.0),
        p("min_failures", "k_min", "smallest number of failed tree links", 10.0,
          "ten, the left edge of the source's Fig. 2", origin="source", upper=1e6),
        p("max_failures", "k_max", "largest number of failed tree links", 3000.0,
          "three thousand, past the point where a healed grid loses most of its service",
          lower=1.0, upper=1e6),
        p("steps", "steps", "number of failure counts, spaced evenly on a log scale", 25.0,
          "25, about ten points per decade", lower=1.0, upper=1000.0),
        p("trials", "trials", "random failure sets tried at each failure count", 20.0,
          "twenty; the source averages 100 failure sets over 100 networks", lower=1.0,
          upper=1e5),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1371/journal.pone.0087986",
        implemented_from="W. Quattrociocchi, G. Caldarelli and A. Scala, 'Self-healing "
                         "networks: redundancy and structure', PLoS ONE 9 (2014) e87986",
        url="https://doi.org/10.1371/journal.pone.0087986",
        read="full",
        locations="Introduction and Results for the model and the three topologies (Fig. 1, "
                  "Fig. 4), Materials and Methods for the formal definition, the healing "
                  "protocol (pseudocode) and the simulation protocol, Fig. 2a-c for the served "
                  "fraction against failures on grids, scale-free and small-world networks, "
                  "Fig. 3 for the comparison at r = 0.3",
        substitute=False,
        notes="Built as the source defines it: healing finds the maximal tree containing the "
              "source in (V, E_D + E_A - E_F), using the surviving links of cut-off subtrees, "
              "which the pseudocode turns dormant. Reproduced: the protocol reaches that "
              "maximal tree, a single failure always heals when every spare is a backup "
              "(Fig. 1), scale-free networks heal almost fully at r = 0.3 and 0.5 and less "
              "at 0.1 (Fig. 2b), the ordering scale-free > small world > grid at r = 0.3 "
              "(Fig. 3), and small worlds depend strongly on r (Fig. 2c). Gaps: the source's "
              "grid curves (Fig. 2a, Fig. 3 SQ), which it says do not depend on r, coincide "
              "with the served fraction before any healing (about half at k = 30, a few "
              "percent at k = 300, from a corner source); healed grids keep almost all their "
              "service to k of several hundred for every r here. The source's small-world "
              "curves also fall far earlier (half service near k = 800 at r = 0.3) than the "
              "healed small worlds here (near 4000), while scale-free ones agree roughly "
              "(half near 5000-6000). The source does not say where the grid's source sits "
              "(its Fig. 1 puts it in a corner, used here) or the Barabasi-Albert m.",
    ),
    analytic=("unhealed_service", "n_minus_k_cases", "healing_redundancy"),
    verification=(
        _T + "test_healing_reaches_the_maximal_tree",
        _T + "test_before_healing_service_follows_tree_depths",
        _T + "test_scale_free_networks_heal_almost_fully",
        _T + "test_long_range_links_help_a_grid",
    ),
)

SELF_HEALING_SPECS = (SELF_HEALING,)
