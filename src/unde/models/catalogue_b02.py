"""Reasons why fifteen models of batch B02 (engine E1) are blocked: their
sources could not be read on 2026-12-17 (fetched without sign-in).  The
package adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.  See docs/REGISTRY_ISSUES.md
section 27.A.
"""

from __future__ import annotations

_TAIL = (" Later texts that restate the model are different texts and were not used. Nothing was "
         "implemented; see REGISTRY_ISSUES 27.A.")


def _closed(name: str, cite: str) -> str:
    return (f"{name}: the registry's source ({cite}) could not be read. The DOI gave no text of the "
            "paper to a request without sign-in. OpenAlex lists no open copy." + _TAIL)


def _wall(name: str, cite: str, page: str) -> str:
    return (f"{name}: the registry's source ({cite}) could not be read. OpenAlex marks it open at "
            f"the publisher, but the request answered with {page}, not the paper." + _TAIL)


_CHECK = "a browser-check page"

BLOCKED_B02: dict[str, str] = {
    "PM-341": _closed(
        "Driven lattice gas (Katz-Lebowitz-Spohn)",
        "Katz, Lebowitz, Spohn, 'Nonequilibrium steady states of stochastic lattice gas "
        "models of fast ionic conductors', J. Stat. Phys. (1984), doi 10.1007/BF01018556"),
    "PM-345": _closed(
        "Life-like cellular automata",
        "Gardner, 'Mathematical Games', Scientific American (1970), doi "
        "10.1038/scientificamerican1070-120"),
    "PM-360": _closed(
        "Infectious defaults",
        "Davis, Lo, 'Infectious defaults', Quantitative Finance (2001), doi 10.1080/713665832"),
    "PM-381": _closed(
        "Hierarchical gravity diffusion",
        "Trudgill, 'Linguistic change and diffusion: description and explanation in "
        "sociolinguistic dialect geography', Language in Society (1974), doi "
        "10.1017/S0047404500004358"),
    "PM-408": _wall(
        "Probabilistic Boolean network",
        "Shmulevich, Dougherty, Kim, Zhang, 'Probabilistic Boolean networks: a rule-based "
        "uncertainty model for gene regulatory networks', Bioinformatics (2002), doi "
        "10.1093/bioinformatics/18.2.261",
        _CHECK),
    "PM-412": _closed(
        "Cellular Potts model",
        "Graner, Glazier, 'Simulation of biological cell sorting using a two-dimensional "
        "extended Potts model', Phys. Rev. Lett. (1992), doi 10.1103/PhysRevLett.69.2013"),
    "PM-424": _closed(
        "Search model of money",
        "Kiyotaki, Wright, 'On Money as a Medium of Exchange', J. Political Economy (1989), "
        "doi 10.1086/261634"),
    "PM-439": _closed(
        "Incidence function metapopulation",
        "Hanski, 'A Practical Model of Metapopulation Dynamics', J. Animal Ecology (1994), "
        "doi 10.2307/5591"),
    "PM-443": _wall(
        "Firing squad synchronization",
        "Mazoyer, 'A six-state minimal time solution to the firing squad synchronization "
        "problem', Theoretical Computer Science (1987), doi 10.1016/0304-3975(87)90124-1",
        "a ScienceDirect HTML page"),
    "PM-458": _wall(
        "Nucleosome modification spreading",
        "Dodd, Micheelsen, Sneppen, Thon, 'Theoretical Analysis of Epigenetic Cell Memory by "
        "Nucleosome Modification', Cell (2007), doi 10.1016/j.cell.2007.02.053",
        _CHECK),
    "PM-470": _closed(
        "Three-phase traffic model",
        "Kerner, Klenov, 'A microscopic model for phase transitions in traffic flow', J. "
        "Phys. A (2002), doi 10.1088/0305-4470/35/3/102"),
    "PM-488": _wall(
        "Lattice-gas automaton",
        "Frisch, Hasslacher, Pomeau, 'Lattice-Gas Automata for the Navier-Stokes Equation', "
        "Phys. Rev. Lett. (1986), doi 10.1103/PhysRevLett.56.1505",
        _CHECK),
    "PM-553": _closed(
        "Edgeworth price cycle",
        "Maskin, Tirole, 'A Theory of Dynamic Oligopoly, II: Price Competition, Kinked Demand"
        " Curves, and Edgeworth Cycles', Econometrica (1988), doi 10.2307/1911701"),
    "PM-570": _closed(
        "Sole-Manrubia extinction model",
        "Solé, Manrubia, 'Extinction and self-organized criticality in a model of large-scale"
        " evolution', Phys. Rev. E (1996), doi 10.1103/PhysRevE.54.R42"),
    "PM-578": _closed(
        "Lottery model (storage effect)",
        "Chesson, Warner, 'Environmental Variability Promotes Coexistence in Lottery "
        "Competitive Systems', American Naturalist (1981), doi 10.1086/283778"),
}
