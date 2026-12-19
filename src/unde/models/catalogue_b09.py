"""Reasons why two models of batch B09 (engine E4) are blocked: no copy of
the registry's source could be read on 2026-12-19 (fetched without
sign-in).  The package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 34.A.
"""

from __future__ import annotations

_NONE = (" could not be read. The DOI gave no text of the paper to a request without sign-in, and no open "
         "copy of the same text was found. Other texts by the same or other authors are different texts and "
         "were not used. Nothing was implemented; see REGISTRY_ISSUES 34.A.")


def _unread(model: str, doi: str, publisher: str, extra: str = "") -> str:
    return f"{model}: the registry's source ({publisher}, doi {doi})" + _NONE.replace(
        " Other texts", extra + " Other texts")


BLOCKED_B09: dict[str, str] = {
    "PM-329": _unread("Half-centre oscillator (Matsuoka)", "10.1007/bf00449593", "Springer"),
    "PM-511": _unread("Clock and wavefront", "10.1016/s0022-5193(76)80131-2", "Elsevier"),
}
