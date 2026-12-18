"""Specification of Kleinberg's hubs and authorities of batch B05 (PM-526,
engine E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import HubsAuthoritiesRule, ModelSpec, SourceRef

_T = "tests/verification/test_b05_hits.py::"

HITS = ModelSpec(
    id="PM-526", name="Hubs and authorities (HITS)", engine="E3",
    summary="Pages on the web reinforce each other: a good authority is a page that many good hubs link "
            "to, and a good hub is a page that links to many good authorities. Repeating the two updates "
            "picks out a densely linked core of pages on one topic, rather than whichever pages simply "
            "have the most links.",
    rule=HubsAuthoritiesRule(),
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/324133.324140",
        implemented_from="J. M. Kleinberg, 'Authoritative sources in a hyperlinked environment', the "
                         "author's full version of the J. ACM article (34 pages, read in full; its title "
                         "note names the SODA 1998 and IBM RJ 10076 texts as preliminary versions)",
        url="https://www.di.ens.fr/~busic/mar/ref/auth.pdf",
        read="full",
        locations="Sec. 2 (base set, Fig. 2); Sec. 3 (I and O operations, Iterate and Filter, Theorems "
                  "3.1-3.2); Sec. 5 (non-principal eigenvectors)",
        notes="Read from a course copy of the author's full version; the registry cites the J. ACM "
              "article. The engine runs Iterate on the given network; building the base set from a "
              "search engine (Sec. 2) and the similar-page queries of Sec. 4 are outside the model.",
    ),
    analytic=("hits_iterate", "hits_principal", "hits_eigenvectors"),
    verification=(
        _T + "test_iterate_converges_to_principal_eigenvectors",
        _T + "test_engine_runs_iterate",
        _T + "test_dense_core_beats_large_in_degree",
        _T + "test_non_principal_eigenvector_finds_second_community",
    ),
)

HITS_SPECS = (HITS,)
