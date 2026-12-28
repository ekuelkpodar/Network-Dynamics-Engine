"""Specification of the LRU cache network and a-NET of batch B14 (PM-521, engine E11).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import CacheNetworkRule, ModelSpec, SourceRef
from ._b14 import p, wiring

_T = "tests/verification/test_b14_cache_network.py::"
_R = wiring("files", "cache_size", "zipf", "sources", "requests", "warmup", "tolerance")

CACHE_NETWORK = ModelSpec(
    id="PM-521", name="Cache network", engine="E11",
    summary="Every node of a network keeps a small store of recently used files. A request "
            "that finds its file nearby is served at once; otherwise it is passed hop by hop "
            "towards the server that holds the file, and the file is copied into every store "
            "on the way back, pushing out whatever was used longest ago. Each store's misses "
            "become the requests of the next store along, so what one cache forgets shapes "
            "what the next one sees. A quick approximation treats each store on its own, fed by "
            "its neighbours' misses, and is checked against a full simulation.",
    rule=CacheNetworkRule(**_R),
    variants={
        "sources_first": CacheNetworkRule(**_R, placement="first"),
        "exact_single_cache": CacheNetworkRule(**_R, sca="exact"),
    },
    substrates=("static",),
    params=(
        p("files", "N", "number of distinct files", 500.0, "500, as in Figures 1 and 10",
          origin="source", lower=1.0, upper=1e6),
        p("cache_size", "|v|", "files each cache holds", 50.0, "50, as in Figures 1 and 4",
          origin="source", lower=1.0, upper=1e6),
        p("zipf", "s", "Zipf exponent of file popularity", 1.0, "1.0, as in Figures 1-5",
          origin="source", upper=10.0),
        p("sources", "m", "content sources, each attached to one node", 4.0,
          "4, as in Figure 1", origin="source", lower=1.0, upper=1e6),
        p("requests", "R", "simulated requests after the warm-up (0: no simulation)", 200000.0,
          "two hundred thousand, enough for miss probabilities to about 1%", upper=1e9),
        p("warmup", "R0", "simulated requests discarded while the caches fill", 50000.0,
          "fifty thousand", upper=1e9),
        p("tolerance", "eps", "stop a-NET once the mean square change of the rates is below this",
          1e-14, "close to rounding", upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/infcom.2010.5461936",
        implemented_from="E. J. Rosensweig, J. Kurose and D. Towsley, 'Approximate models for "
                         "general cache networks', IEEE INFOCOM 2010, read as the submitted "
                         "text (UMass Amherst, 17 August 2009)",
        url="https://web.cs.umass.edu/publication/docs/2009/UM-CS-2009-037.pdf",
        read="full",
        locations="Section II (the cache network, Eqs. 1-6, a-NET, Figures 1-2), Section III "
                  "(error decomposition, SIM-IRM and APP-DRIVEN, cache chains and k-ary trees, "
                  "Figures 3-5), Section V (connectivity, Figure 10; source clustering, Figure "
                  "11; hops, Figures 12-13); the Markov chain of Section IV is not implemented",
        substitute=False,
        notes="Read from the authors' submitted text of August 2009, carrying the title and "
              "authors of the INFOCOM paper; the published text was not read (Ekue approved "
              "building from it, 2026-12-28). The single-cache approximation a-LRU comes from "
              "Dan and Towsley (SIGMETRICS 1990), a different text that was not read; the "
              "paper says a-NET works with any such approximation, and the characteristic-time "
              "approximation is used instead (REGISTRY_ISSUES 39.B), so the sizes of the errors "
              "in the figures are not expected to match exactly.",
    ),
    analytic=(),
    verification=(
        _T + "test_single_cache_approximation_matches_irm_simulation",
        _T + "test_anet_solves_equations_3_to_6",
        _T + "test_torus_anet_underestimates_misses",
        _T + "test_chain_error_grows_towards_the_source_and_vanishes_without_irm_violation",
        _T + "test_wider_trees_are_approximated_better",
        _T + "test_denser_random_graphs_are_approximated_better",
    ),
)

CACHE_NETWORK_SPECS = (CACHE_NETWORK,)
