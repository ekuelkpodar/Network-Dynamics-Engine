"""Reason why one model of batch B03 (engine E1) is blocked: its source
could not be read on 2026-12-17 (fetched without sign-in).  The package
adds no model; the reason is added to :data:`unde.models.catalogue.BLOCKED`.
See docs/REGISTRY_ISSUES.md section 28.A.
"""

from __future__ import annotations

BLOCKED_B03: dict[str, str] = {
    "PM-428": (
        "Selfish mining: the registry's source (Eyal, Sirer, 'Majority is not enough: Bitcoin "
        "mining is vulnerable', Communications of the ACM 61(7) (2018), doi 10.1145/3212998) "
        "could not be read. The ACM PDF answered 403 to a request without sign-in and no copy "
        "of the CACM text was found. The only readable text is the authors' earlier Financial "
        "Cryptography 2014 paper (arXiv 1311.0243), a different publication, which was not used "
        "without the registry owner's approval. Nothing was implemented; see REGISTRY_ISSUES 28.A."
    ),
}
