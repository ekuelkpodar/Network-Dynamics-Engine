"""Reasons why ten models of batch B08 (engine E4) are blocked: no copy of
the registry's source could be read on 2026-12-19 (fetched without
sign-in).  The package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 33.A.
"""

from __future__ import annotations

_NONE = (" could not be read. The DOI gave no text of the paper to a request without sign-in, and no open "
         "copy of the same text was found. Other texts by the same or other authors are different texts and "
         "were not used. Nothing was implemented; see REGISTRY_ISSUES 33.A.")


def _unread(model: str, doi: str, publisher: str, extra: str = "") -> str:
    return f"{model}: the registry's source ({publisher}, doi {doi})" + _NONE.replace(
        " Other texts", extra + " Other texts")


BLOCKED_B08: dict[str, str] = {
    "PM-409": _unread("DeGroot-Friedkin social power", "10.1137/130913250", "SIAM",
                      " The eScholarship record held no file, a university copy answered 403 and the "
                      "repository copy was unreachable."),
    "PM-411": _unread("Thermostatic load synchronization", "10.1016/j.enconman.2008.12.012", "Elsevier"),
    "PM-418": _unread("Status hierarchy formation", "10.1086/341744", "University of Chicago Press",
                      " The journal's own copy is behind JSTOR's sign-in."),
    "PM-476": _unread("Information percolation", "10.1257/aer.97.2.203", "American Economic Association"),
    "PM-490": _unread("Fermi-Pasta-Ulam-Tsingou chain", "10.1103/physrevlett.15.240",
                      "American Physical Society"),
    "PM-491": _unread("Granular chain", "10.1007/bf00905892", "Springer"),
    "PM-513": _unread("Moran effect (common-noise synchrony)", "10.1071/zo9530291", "CSIRO Publishing"),
    "PM-515": _unread("Gene drive spread", "10.1534/genetics.108.089037", "Genetics Society of America",
                      " The PubMed Central page answered with a CAPTCHA, the PubMed connector returned "
                      "no full text, and the institutional copy served a landing page only."),
    "PM-537": _unread("Kuramoto-Sivashinsky front dynamics", "10.1016/0094-5765(77)90096-0", "Elsevier"),
    "PM-539": _unread("Knowledge growth by meetings (idea flows)", "10.1086/674363",
                      "University of Chicago Press",
                      " The authors' university and working-paper copies were all unreachable."),
}
