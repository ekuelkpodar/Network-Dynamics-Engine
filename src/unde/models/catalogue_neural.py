"""Reasons why three models of nerve-tissue activity are blocked: the neural
field (PM-123), the random recurrent rate network (PM-218) and the Jansen-Rit
neural mass (PM-220).  The source of none of them could be read, so the
package adds no specification; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import ModelSpec

NEURAL_SPECS: tuple[ModelSpec, ...] = ()

BLOCKED_NEURAL: dict[str, str] = {
    "PM-123": "Neural field: the registry's source (S. Amari, 'Dynamics of pattern formation in "
              "lateral-inhibition type neural fields', Biological Cybernetics 27, 77-87, 1977, doi "
              "10.1007/BF00337259) could not be read. The publisher answered plain requests for "
              "the article and for its PDF with a page that carries no full text; OpenAlex, "
              "Unpaywall, Semantic Scholar and CORE list the paper as closed with no repository "
              "copy. The one copy a search found, a scan in a database of the author's institute "
              "(bsi-ni.brain.riken.jp), could not be fetched: the host reset every connection "
              "during the TLS handshake, in five attempts. Later papers and lecture notes that "
              "restate the field equation are different texts. No substitute was used. Nothing "
              "was implemented; see REGISTRY_ISSUES 22.D.1.",
    "PM-218": "Random recurrent rate network: the registry's source (H. Sompolinsky, A. Crisanti, "
              "H. J. Sommers, 'Chaos in random neural networks', Physical Review Letters 61, "
              "259-262, 1988, doi 10.1103/PhysRevLett.61.259) could not be read. The publisher "
              "answered a plain request with HTTP 403; OpenAlex, Unpaywall and Semantic Scholar "
              "list the paper as closed with no repository copy; the records of the authors' "
              "universities (Jerusalem, Rome) have no file, and a page of the first author's "
              "group said to attach the article could not be reached. Lecture notes by the "
              "second author on the same calculation and later papers are different texts. No "
              "substitute was used. Nothing was implemented; see REGISTRY_ISSUES 22.D.2.",
    "PM-220": "Jansen-Rit neural mass: the registry's source (B. H. Jansen, V. G. Rit, "
              "'Electroencephalogram and visual evoked potential generation in a mathematical "
              "model of coupled cortical columns', Biological Cybernetics 73, 357-366, 1995, doi "
              "10.1007/BF00199471) could not be read. The publisher answered plain requests for "
              "the article and for its PDF with a page that carries no full text; OpenAlex, "
              "Unpaywall, Semantic Scholar and CORE list the paper as closed with no repository "
              "copy; four searches found no author's or institutional copy. Later analyses of "
              "the model, software documentation and reviews are different texts. No substitute "
              "was used. Nothing was implemented; see REGISTRY_ISSUES 22.D.3.",
}
