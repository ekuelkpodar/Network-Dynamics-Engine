"""Reasons why production and inventory avalanches (PM-224) and the
pair-formation epidemic (PM-308) are blocked.  The package adds no model; the
reasons are added to :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

BLOCKED_PARTNERS: dict[str, str] = {
    "PM-224": "Production and inventory avalanches: the registry's source (Bak, Chen, Scheinkman, "
              "Woodford, 'Aggregate fluctuations from independent sectoral shocks: self-organized "
              "criticality in a model of production and inventory dynamics', Ricerche Economiche "
              "47(1), 3-30 (1993), doi 10.1016/0035-5054(93)90023-V) could not be read. The "
              "publisher's page offers the text for purchase (HTTP 403 for the PDF). The authors' "
              "working paper of the same title (NBER Working Paper 4241, 1992) answered plain "
              "requests with HTTP 403 at nber.org and at SSRN. The same working paper is listed "
              "by the Santa Fe Institute (93-01-004), whose robots.txt disallows automated "
              "access to PDF files, so it was not fetched. A CiteSeerX record redirects to an "
              "archive snapshot that the session's network refused; it was not tried another "
              "way. OpenAlex and Semantic Scholar list no other copy. The copy in Columbia's "
              "repository under a search result for this title is a different paper (Scheinkman "
              "and Woodford, Am. Econ. Rev. 84(2), 417-421 (1994)) and was not used. Nothing was "
              "implemented; see REGISTRY_ISSUES 24.E.1.",
    "PM-308": "Pair-formation epidemic: the registry's source (Dietz, Hadeler, 'Epidemiological "
              "models for sexually transmitted diseases', J. Math. Biol. 26, 1-25 (1988), "
              "doi 10.1007/BF00280169) could not be read. The publisher's page gives the abstract "
              "and offers the article for purchase; its PDF address returns that page. OpenAlex, "
              "Unpaywall and Semantic Scholar list the article as closed with no repository "
              "copy, and two web searches found no copy on an author's or institution's page. "
              "Later texts that restate the model (a 2018 review of Hadeler's epidemic models, "
              "book chapters by the authors) are different texts and were not used. Nothing was "
              "implemented; see REGISTRY_ISSUES 24.E.2.",
}
