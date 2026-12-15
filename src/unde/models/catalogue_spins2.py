"""The reasons why the Potts model (PM-177), the Sherrington–Kirkpatrick spin
glass (PM-178) and the Fredrickson–Andersen kinetically constrained model
(PM-179) are blocked.  The package implements no model; the reasons are added
to :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import ModelSpec

SPINS2_SPECS: tuple[ModelSpec, ...] = ()

BLOCKED_SPINS2: dict[str, str] = {
    "PM-177": "Potts model: the source (F. Y. Wu, 'The Potts model', Rev. Mod. Phys. 54, 235-268 "
              "(1982)) could not be read. The publisher's copy refused a plain request (HTTP 403 "
              "at link.aps.org, for the article page and its PDF address); OpenAlex and Semantic "
              "Scholar list the article as closed, without a repository copy. Four web searches "
              "found no author's or repository copy. They found a full-text address on the "
              "publisher's text-mining server (harvest.aps.org) and two uploads on a document-"
              "sharing site (scribd.com): the session's permission system refused the requests "
              "to both, and they were not tried another way. Other texts that state the model "
              "are substitutes. Nothing was implemented; see REGISTRY_ISSUES 22.A.1.",
    "PM-178": "Sherrington–Kirkpatrick spin glass: the source (Sherrington and Kirkpatrick, "
              "'Solvable model of a spin-glass', Phys. Rev. Lett. 35, 1792-1796 (1975)) could "
              "not be read. The publisher's copy refused a plain request (HTTP 403 at "
              "journals.aps.org); OpenAlex and Semantic Scholar list the article as closed, "
              "without a repository copy; the record of the article in the first author's "
              "university repository (ora.ox.ac.uk) holds no file. Four web searches found no "
              "author's copy. They found listings on two sharing sites: academia.edu, whose "
              "robots.txt disallows automated access, so nothing was fetched from it, and "
              "researchgate.net, to which the session's permission system refused the request, "
              "as it did for the publisher's text-mining server (harvest.aps.org); neither was "
              "tried another way. The authors' review of 2025 (arXiv:2505.24432) is another "
              "paper and a substitute. Nothing was implemented; see REGISTRY_ISSUES 22.A.2.",
    "PM-179": "Fredrickson–Andersen kinetically constrained model: the source (Fredrickson and "
              "Andersen, 'Kinetic Ising model of the glass transition', Phys. Rev. Lett. 53, "
              "1244-1247 (1984)) could not be read. The publisher's copy refused a plain request "
              "(HTTP 403 at journals.aps.org); OpenAlex and Semantic Scholar list the article as "
              "closed, without a repository copy; four web searches found no author's, "
              "repository or third-party copy, only later papers and a course essay that "
              "restate the model. The session's permission system refused the request to the "
              "publisher's text-mining server (harvest.aps.org), which was not tried another "
              "way. Other texts that state the model are substitutes. Nothing was implemented; "
              "see REGISTRY_ISSUES 22.A.3.",
}
