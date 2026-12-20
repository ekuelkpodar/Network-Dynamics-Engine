"""Reasons why twelve models of batch B10 (engine E4) are blocked: no copy
of the registry's source could be read on 2026-12-20 (fetched without
sign-in).  The package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 35.A.
"""

from __future__ import annotations

_NONE = (" could not be read. The DOI gave no text of the paper to a request without sign-in, and no open "
         "copy of the same text was found. Other texts by the same or other authors are different texts and "
         "were not used. Nothing was implemented; see REGISTRY_ISSUES 35.A.")


def _unread(model: str, doi: str, publisher: str, extra: str = "") -> str:
    return f"{model}: the registry's source ({publisher}, doi {doi})" + _NONE.replace(
        " Other texts", extra + " Other texts")


BLOCKED_B10: dict[str, str] = {
    "PM-340": _unread("Elastic interface depinning", "10.1103/physrevb.48.7030", "APS"),
    "PM-362": _unread("Collisional debris cascade (Kessler)", "10.1029/ja083ia06p02637",
                      "AGU"),
    "PM-363": _unread("Thermal runaway propagation", "10.1016/j.apenergy.2015.04.118",
                      "Elsevier"),
    "PM-395": _unread("Adaptive-foraging food web", "10.1126/science.1079154", "Science"),
    "PM-396": _unread("Competition-colonization patch model", "10.1038/371065a0", "Nature"),
    "PM-402": _unread("On-off intermittency", "10.1103/physrevlett.70.279", "APS"),
    "PM-413": _unread("Hypercycle", "10.1007/bf00450633", "Springer"),
    "PM-421": _unread("ARCH and GARCH volatility", "10.2307/1912773", "JSTOR"),
    "PM-483": _unread("Day-to-day traffic dynamics", "10.1287/trsc.18.3.245", "INFORMS"),
    "PM-497": _unread("Injection-induced seismicity front",
                      "10.1111/j.1365-246x.1997.tb01215.x", "Wiley"),
    "PM-503": _unread("Nutrient spiralling", "10.1139/f81-114", "Canadian Science "
                      "Publishing"),
    "PM-550": _unread("Walrasian tatonnement", "10.2307/1907779", "JSTOR"),
}
