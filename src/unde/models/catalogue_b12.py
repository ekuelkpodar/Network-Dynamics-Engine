"""Reasons why five models of batch B12 (engine E6) are blocked: no copy of
the registry's source could be read on 2026-12-26 (fetched without
sign-in).  The package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 37.A.
"""

from __future__ import annotations

_NONE = (" could not be read. The DOI gave no text of the paper to a request without sign-in, and no open "
         "copy of the same text was found. Other texts by the same or other authors are different texts and "
         "were not used. Nothing was implemented; see REGISTRY_ISSUES 37.A.")


def _unread(model: str, doi: str, publisher: str, extra: str = "") -> str:
    return f"{model}: the registry's source ({publisher}, doi {doi})" + _NONE.replace(
        " Other texts", extra + " Other texts")


BLOCKED_B12: dict[str, str] = {
    "PM-337": _unread("Contact-tracing epidemic", "10.1073/pnas.0307506101", "PNAS",
                      " Its PubMed Central and publisher pages answer only a browser check, and "
                      "PubMed Central gives out no full text of it."),
    "PM-361": _unread("Vacancy chain", "10.1146/annurev.so.17.080191.001025",
                      "Annual Reviews"),
    "PM-369": _unread("Random multiplicative cascade", "10.1017/s0022112074000711", "CUP",
                      " The author's collected-papers site that hosts a copy has an expired "
                      "security certificate, so it was not fetched."),
    "PM-463": _unread("Fragmentation process", "10.1103/physrevlett.58.892", "APS"),
    "PM-498": _unread("Saltation cascade", "10.1126/science.241.4867.820", "Science",
                      " The authors' institutional repository holds only its metadata."),
}
