"""Reasons why models of batch B16 (engine E12) are blocked: no copy of the
registry's source could be read on 2026-12-29 (fetched without sign-in).  The
package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md section 41.A.
"""

from __future__ import annotations

_NONE = (" could not be read. The DOI gave no text of the paper to a request without sign-in, and no open "
         "copy of the same text was found. Other texts by the same or other authors are different texts and "
         "were not used. Nothing was implemented; see REGISTRY_ISSUES 41.A.")


def _unread(model: str, doi: str, publisher: str, extra: str = "") -> str:
    return f"{model}: the registry's source ({publisher}, doi {doi})" + _NONE.replace(
        " Other texts", extra + " Other texts")


BLOCKED_B16: dict[str, str] = {
    "PM-333": _unread("Iterated learning", "10.1109/4235.918430", "IEEE"),
    "PM-410": _unread("Spiral of silence", "10.1080/0960085x.2018.1560920", "Taylor & Francis"),
    "PM-432": _unread("Collision-based aggregation (BEECLUST)", "10.1007/s10458-008-9058-5",
                      "Springer"),
    "PM-445": _unread("Epochal antigenic evolution", "10.1126/science.1132745", "Science"),
    "PM-465": _unread("Communicating walkers", "10.1038/368046a0", "Nature",
                      " The publisher's page answered 503."),
    "PM-487": _unread("Information foraging", "10.1037/0033-295x.106.4.643",
                      "American Psychological Association"),
    "PM-512": _unread("Angiogenic sprout growth", "10.1006/bulm.1998.0042",
                      "Elsevier (Academic Press)"),
}
