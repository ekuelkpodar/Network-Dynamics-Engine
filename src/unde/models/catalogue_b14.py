"""Reasons why models of batch B14 (engines E8 and E11) are blocked: no copy
of the registry's source could be read on 2026-12-28 (fetched without
sign-in).  The package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 39.A.
"""

from __future__ import annotations

_NONE = (" could not be read. The DOI gave no text of the paper to a request without sign-in, and no open "
         "copy of the same text was found. Other texts by the same or other authors are different texts and "
         "were not used. Nothing was implemented; see REGISTRY_ISSUES 39.A.")


def _unread(model: str, doi: str, publisher: str, extra: str = "") -> str:
    return f"{model}: the registry's source ({publisher}, doi {doi})" + _NONE.replace(
        " Other texts", extra + " Other texts")


BLOCKED_B14: dict[str, str] = {
    "PM-325": _unread("Dynamic traffic assignment", "10.1287/trsc.12.3.183", "INFORMS",
                      " Index pages (RePEc, the publisher's table of contents) list it without a "
                      "file."),
    "PM-519": _unread("Bottleneck model", "10.1016/0094-1190(90)90028-l", "Elsevier",
                      " Open texts found are later reviews of the bottleneck model and the "
                      "authors' working papers on other questions."),
    "PM-573": _unread("Strategic adoption timing", "10.2307/2297153", "JSTOR",
                      " The author's university library record is metadata only, with no "
                      "file."),
}
