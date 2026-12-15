"""The reasons why nonlinear diffusion (PM-035), the Burridge–Knopoff
spring-block model (PM-133) and the XY model (PM-231) are blocked.  The
package implements no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import ModelSpec

MECHANICS_SPECS: tuple[ModelSpec, ...] = ()

BLOCKED_MECHANICS: dict[str, str] = {
    "PM-035": "Nonlinear diffusion: the registry row cites no source at all (its source cell is "
              "empty and its description check reads 'No source DOI'), so there is no text to "
              "implement from. The row gives only 'state-dependent diffusivity D(x)': the form of "
              "D, the equation on a network and every default would have to be invented or taken "
              "from a text the registry does not name, which is a substitute. No source was "
              "looked for in its place. Nothing was implemented; see REGISTRY_ISSUES 24.C.1.",
    "PM-133": "Burridge–Knopoff spring-block: the source (Burridge and Knopoff, 'Model and "
              "theoretical seismicity', Bull. Seismol. Soc. Am. 57(3), 341-371 (1967)) could not "
              "be read. The publisher's copy answered plain requests with an automated-access "
              "check (HTTP 403 at pubs.geoscienceworld.org, for the article page and for the PDF "
              "address Crossref lists); OpenAlex and Unpaywall list the article as closed, "
              "without a repository copy, and Semantic Scholar's API has no record under the "
              "DOI. Three web searches found no author's or repository copy, only later papers "
              "and reviews that restate the model; those are substitutes. Only the "
              "bibliographic record was obtained. Nothing was implemented; see REGISTRY_ISSUES "
              "24.C.2.",
    "PM-231": "XY model: the source was read and states no process that can be run. The "
              "registry cites a book chapter (doi 10.4324/9780429494116-24), which by its "
              "Crossref record is the reprint of Kosterlitz and Thouless, 'Ordering, "
              "metastability and phase transitions in two-dimensional systems', J. Phys. C 6, "
              "1181-1203 (1973); the chapter is closed, and the journal article was read from a "
              "scan on a University of California, Irvine page. It defines the model by its "
              "Hamiltonian alone, H = -J sum over nearest neighbours of cos(phi_i - phi_j) on a "
              "square lattice (Eq. 42), and treats it by an approximate equilibrium theory "
              "(spin waves plus a dilute gas of vortices with an iterated mean field). It gives "
              "no dynamics, no sampling rule and no simulation. The row asks for a stochastic "
              "process in continuous time: the update rule (Metropolis, heat bath, Langevin, "
              "its proposal and its clock) would be entirely the implementer's, taken from no "
              "source. Nothing was implemented; see REGISTRY_ISSUES 24.C.3.",
}
