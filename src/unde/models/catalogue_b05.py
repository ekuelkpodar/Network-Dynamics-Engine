"""Reasons why nine models of batch B05 (engine E3) are blocked: their
sources could not be read on 2026-12-18 (fetched without sign-in).  The
package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 30.A.
"""

from __future__ import annotations

_TAIL = (" Other texts by the same or other authors are different texts and were not used. Nothing "
         "was implemented; see REGISTRY_ISSUES 30.A.")


def _closed(name: str, cite: str, found: str = "") -> str:
    extra = f" {found}" if found else ""
    return (f"{name}: the registry's source ({cite}) could not be read. The DOI gave no text of the "
            f"paper to a request without sign-in and OpenAlex lists no open copy.{extra}" + _TAIL)


def _refused(name: str, cite: str, where: str) -> str:
    return (f"{name}: the registry's source ({cite}) could not be read. OpenAlex or a search lists an "
            f"open copy, but {where}." + _TAIL)


BLOCKED_B05: dict[str, str] = {
    "PM-392": _refused(
        "Gradient network flow",
        "Toroczkai, Bassler, 'Jamming is limited in scale-free systems', Nature (2004), doi "
        "10.1038/428716a",
        "the Los Alamos copy answered 404"),
    "PM-397": _closed(
        "Leslie matrix population model",
        "Leslie, 'On the use of matrices in certain population mathematics', Biometrika (1945), doi "
        "10.1093/biomet/33.3.183"),
    "PM-423": _closed(
        "Ghosh supply-driven model",
        "Ghosh, 'Input-output approach in an allocation system', Economica (1958), doi 10.2307/2550694"),
    "PM-440": _refused(
        "Engineering change propagation",
        "Clarkson, Simons, Eckert, 'Predicting change propagation in complex design', J. Mech. Des. "
        "(2004), doi 10.1115/1.1765117",
        "the Open University repository and CORE copies answered 403"),
    "PM-449": _refused(
        "Belief-system dynamics",
        "Friedkin, Proskurnikov, Tempo, Parsegov, 'Network science on belief system dynamics under logic "
        "constraints', Science (2016), doi 10.1126/science.aag2624",
        "the eScholarship and University of Groningen copies answered 403 (arXiv 1810.02456 is a "
        "different paper)"),
    "PM-460": _closed(
        "Food-chain bioaccumulation",
        "Thomann, 'Bioaccumulation model of organic chemical distribution in aquatic food chains', "
        "Environ. Sci. Technol. (1989), doi 10.1021/es00064a008"),
    "PM-468": _closed(
        "Linear compartmental system",
        "Jacquez, Simon, 'Qualitative theory of compartmental systems', SIAM Review (1993), doi "
        "10.1137/1035003"),
    "PM-556": _refused(
        "Network coding",
        "Ahlswede, Cai, Li, Yeung, 'Network information flow', IEEE Trans. Inf. Theory (2000), doi "
        "10.1109/18.850663",
        "the Stanford copy answered 403 and another copy's site certificate had expired, so it was "
        "not fetched"),
    "PM-564": _refused(
        "Markov clustering (expansion and inflation)",
        "Enright, Van Dongen, Ouzounis, 'An efficient algorithm for large-scale detection of protein "
        "families', Nucleic Acids Res. (2002), doi 10.1093/nar/30.7.1575",
        "the publisher, PubMed Central and Europe PMC copies answered 403"),
}
