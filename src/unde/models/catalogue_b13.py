"""Reasons why models of batch B13 (engine E13) are blocked: no copy of the
registry's source could be read on 2026-12-27 (fetched without sign-in).
The package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 38.A.
"""

from __future__ import annotations

_NONE = (" could not be read. The DOI gave no text of the paper to a request without sign-in, and no open "
         "copy of the same text was found. Other texts by the same or other authors are different texts and "
         "were not used. Nothing was implemented; see REGISTRY_ISSUES 38.A.")


def _unread(model: str, doi: str, publisher: str, extra: str = "") -> str:
    return f"{model}: the registry's source ({publisher}, doi {doi})" + _NONE.replace(
        " Other texts", extra + " Other texts")


BLOCKED_B13: dict[str, str] = {
    "PM-349": _unread("Microvascular network flow", "10.1161/01.res.67.4.826",
                      "American Heart Association (Circulation Research)",
                      " The publisher's page answers with a bot check. The authors' laboratory "
                      "page offers network simulation code and later handbook equations, not the "
                      "paper."),
    "PM-472": _unread("Open-channel flow on networks", "10.1137/s0363012900375664", "SIAM",
                      " The authors' university research record lists it without a file."),
    "PM-522": _unread("Phloem pressure flow", "10.1006/jtbi.2003.3115",
                      "Elsevier (Academic Press)",
                      " The authors' group page answers only with an access refusal."),
    "PM-554": _unread("Transient gas network flow", "10.1002/fld.1650040103", "Wiley"),
}
