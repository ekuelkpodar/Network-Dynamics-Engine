"""Reasons why nine models of batch B07 (engine E4) are blocked: eight
sources could not be read on 2026-12-18 (fetched without sign-in), and one
source that was read does not contain the registry's mechanism.  The
package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 32.A.
"""

from __future__ import annotations

_NONE = (" could not be read. The DOI gave no text of the paper to a request without sign-in, and no open "
         "copy of the same text was found. Other texts by the same or other authors are different texts and "
         "were not used. Nothing was implemented; see REGISTRY_ISSUES 32.A.")


def _unread(model: str, doi: str, publisher: str, extra: str = "") -> str:
    return f"{model}: the registry's source ({publisher}, doi {doi})" + _NONE.replace(
        " Other texts", extra + " Other texts")


BLOCKED_B07: dict[str, str] = {
    "PM-354": _unread("Superinfection", "10.1098/rspb.1994.0012", "Royal Society"),
    "PM-355": _unread("Antibody-dependent enhancement", "10.1073/pnas.96.2.790", "PNAS",
                      " The PubMed Central page answered with a CAPTCHA, Europe PMC answered 403 and 500, and "
                      "the PubMed connector returned no full text."),
    "PM-366": _unread("Ostwald ripening", "10.1016/0022-3697(61)90054-3", "Elsevier",
                      " The one copy a search offered was a 1985 paper by another author, a different "
                      "text."),
    "PM-367": (
        "Cahn-Hilliard phase separation: the registry's source (J. W. Cahn and J. E. Hilliard, 'Free energy "
        "of a nonuniform system. I. Interfacial free energy', J. Chem. Phys. 28 (1958), doi 10.1063/1.1744102) "
        "was read in full. It derives the free energy of a static nonuniform system and the energy of a flat "
        "interface; it has no time evolution, so it does not give the registry's mechanism (a conserved "
        "mixture separating into domains as diffusion lowers the free energy). The dynamics are in later "
        "papers, which are different texts and were not used. Nothing was implemented; see REGISTRY_ISSUES "
        "32.A."
    ),
    "PM-414": _unread("Norton-Bass successive generations", "10.1287/mnsc.33.9.1069", "INFORMS"),
    "PM-444": _unread("Epidemic with limited treatment capacity", "10.1016/j.mbs.2005.12.022", "Elsevier"),
    "PM-474": _unread("Nested within-host and between-host model", "10.1006/jtbi.2002.3076",
                      "Elsevier (Academic Press)"),
    "PM-481": _unread("Vidale-Wolfe sales response", "10.1287/opre.5.3.370", "INFORMS"),
    "PM-505": _unread("Plasmid conjugation", "10.1016/0147-619x(79)90043-x", "Elsevier"),
}
