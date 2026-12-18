"""Reason why one model of batch B06 (engine E5) is blocked: its source
could not be read on 2026-12-18 (fetched without sign-in).  The package
adds no model; the reason is added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 31.A.
"""

from __future__ import annotations

BLOCKED_B06: dict[str, str] = {
    "PM-467": (
        "Common-shock failure model: the registry's source (Marshall, Olkin, 'A multivariate exponential "
        "distribution', Journal of the American Statistical Association (1967), doi "
        "10.1080/01621459.1967.10482885) could not be read. The DOI gave no text of the paper to a request "
        "without sign-in and OpenAlex lists no open copy. A search lists a DTIC report that may be an "
        "earlier version, but the request answered 403, so its text was never seen. Other texts by the "
        "same or other authors are different texts and were not used. Nothing was implemented; see "
        "REGISTRY_ISSUES 31.A."
    ),
}
