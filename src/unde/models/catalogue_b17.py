"""Reasons why two leftover models of batch B15 (engine E9) are blocked:
their sources could not be read on 2026-12-29 (fetched without sign-in).  The
package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md section
42.A.
"""

from __future__ import annotations

_TAIL = (" Later texts that restate the model are different texts and were not used. Nothing was "
         "implemented; see REGISTRY_ISSUES 42.A.")


def _closed(name: str, cite: str) -> str:
    return (f"{name}: the registry's source ({cite}) could not be read. The DOI gave no text of "
            "the paper to a request without sign-in, OpenAlex lists no open copy, and searches "
            "found no author's, course or repository copy of the same text." + _TAIL)


BLOCKED_B17: dict[str, str] = {
    "PM-486": _closed(
        "Branching annihilating random walk",
        "Takayasu, Tretyakov, 'Extinction, survival, and dynamical phase transition of "
        "branching annihilating random walk', Phys. Rev. Lett. 68 (1992), doi "
        "10.1103/PhysRevLett.68.3060"),
    "PM-532": _closed(
        "Fork-join queueing network",
        "Flatto, Hahn, 'Two parallel queues created by arrivals with two demands I', SIAM J. "
        "Appl. Math. 44 (1984), doi 10.1137/0144074"),
}
