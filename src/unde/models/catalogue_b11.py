"""Reasons why five models of batch B11 (engines E10 and E7) are blocked: no
copy of the registry's source could be read on 2026-12-20 (fetched without
sign-in).  The package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 36.A.
"""

from __future__ import annotations

_NONE = (" could not be read. The DOI gave no text of the paper to a request without sign-in, and no open "
         "copy of the same text was found. Other texts by the same or other authors are different texts and "
         "were not used. Nothing was implemented; see REGISTRY_ISSUES 36.A.")


def _unread(model: str, doi: str, publisher: str, extra: str = "") -> str:
    return f"{model}: the registry's source ({publisher}, doi {doi})" + _NONE.replace(
        " Other texts", extra + " Other texts")


BLOCKED_B11: dict[str, str] = {
    "PM-336": _unread("Percolation model of innovation", "10.1016/j.jedc.2003.05.005",
                      "Elsevier",
                      " The repository copy listed for it sits behind a browser check that cannot be "
                      "passed from here, and a working-paper copy exists only in a web archive this "
                      "environment cannot reach."),
    "PM-383": _unread("Rigidity percolation", "10.1103/physrevlett.75.4051", "APS"),
    "PM-469": _unread("Continuum percolation", "10.1137/0109045", "SIAM"),
    "PM-560": _unread("Top trading cycles", "10.1016/0304-4068(74)90033-0", "Elsevier",
                      " A RAND report by the same authors is an earlier text, and its download "
                      "was refused here."),
    "PM-576": _unread("Gravity model of flows", "10.2307/2087063", "JSTOR"),
}
