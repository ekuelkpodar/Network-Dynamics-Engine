"""Reasons why eleven models of batch B04 (engine E2) are blocked: their
sources could not be read on 2026-12-18 (fetched without sign-in).  The
package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 29.A.
"""

from __future__ import annotations

_TAIL = (" Other texts by the same or other authors are different texts and were not used. Nothing "
         "was implemented; see REGISTRY_ISSUES 29.A.")


def _closed(name: str, cite: str, found: str = "") -> str:
    extra = f" {found}" if found else ""
    return (f"{name}: the registry's source ({cite}) could not be read. The DOI gave no text of the "
            f"paper to a request without sign-in and OpenAlex lists no open copy.{extra}" + _TAIL)


def _wall(name: str, cite: str, found: str = "") -> str:
    extra = f" {found}" if found else ""
    return (f"{name}: the registry's source ({cite}) could not be read. OpenAlex marks it open at "
            "ScienceDirect, but the request answered with a browser-check page, not the paper."
            f"{extra}" + _TAIL)


BLOCKED_B04: dict[str, str] = {
    "PM-350": _closed(
        "Airway opening avalanches",
        "Suki, Barabasi, Hantos, Petak, Stanley, 'Avalanches and power-law behaviour in lung "
        "inflation', Nature (1994), doi 10.1038/368615a0",
        "The only readable text found was a later Phys. Rev. Lett. paper on the same topic."),
    "PM-437": _closed(
        "Interdependent security",
        "Kunreuther, Heal, 'Interdependent security', J. Risk Uncertainty (2003), doi "
        "10.1023/A:1024119208153",
        "The only readable text found was the authors' different paper 'You only die once'."),
    "PM-453": _closed(
        "Rollback propagation (domino effect)",
        "Randell, 'System structure for software fault tolerance', IEEE Trans. Softw. Eng. (1975), doi 10.1109/TSE.1975.6312842",
        "The only readable text found was a NASA report, not this paper."),
    "PM-454": _wall(
        "Byzantine reliable broadcast",
        "Bracha, 'Asynchronous Byzantine agreement protocols', Information and Computation "
        "(1987), doi 10.1016/0890-5401(87)90054-X"),
    "PM-455": _closed(
        "Truth maintenance",
        "Doyle, 'A truth maintenance system', Artificial Intelligence (1979), doi "
        "10.1016/0004-3702(79)90008-0",
        "The MIT DSpace copy of the AI memo asked for human verification and the DTIC copy was "
        "down for maintenance."),
    "PM-466": _closed(
        "Signed-digraph fault propagation",
        "Iri, Aoki, O'Shima, Matsuyama, 'An algorithm for diagnosis of system failures in the "
        "chemical process', Computers & Chemical Engineering (1979), doi "
        "10.1016/0098-1354(79)80079-4",
        "No other copy was found."),
    "PM-500": _wall(
        "Zero forcing",
        "AIM Minimum Rank - Special Graphs Work Group, 'Zero forcing sets and the minimum rank of "
        "graphs', Linear Algebra Appl. (2008), doi 10.1016/j.laa.2007.10.009",
        "A repository copy answered HTTP 403."),
    "PM-501": _wall(
        "Firefighter process",
        "Finbow, King, MacGillivray, Rizzi, 'The firefighter problem for graphs of maximum degree "
        "three', Discrete Math. (2007), doi 10.1016/j.disc.2005.12.053",
        "The University of Victoria copy found is a thesis, a different text."),
    "PM-533": _closed(
        "Dataflow analysis",
        "Kildall, 'A unified approach to global program optimization', Proc. 1st ACM POPL "
        "(1973), doi 10.1145/512927.512945",
        "One university copy needs a login; the other copies found are lecture notes."),
    "PM-535": _wall(
        "Graph searching with recontamination",
        "Kirousis, Papadimitriou, 'Searching and pebbling', Theoret. Comput. Sci. "
        "(1986), doi 10.1016/0304-3975(86)90146-5"),
    "PM-572": _closed(
        "Probit (moving-threshold) diffusion",
        "Geroski, 'Models of technology diffusion', Research Policy (2000), doi "
        "10.1016/S0048-7333(99)00092-X",
        "No other copy was found."),
}
