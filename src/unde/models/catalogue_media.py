"""The media package of batch 19: PM-044, PM-067 and PM-284.

None of the three sources could be read (each is a paper from before preprint
servers whose only copy found is the publisher's, which is closed), so the
package holds no specs, only the reasons. They are added to
:data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

BLOCKED_MEDIA: dict[str, str] = {
    "PM-044": "Excitable-media cellular automaton: the source (Greenberg, Hastings, 'Spatial patterns "
              "for discrete models of diffusion in excitable media', SIAM J. Appl. Math. 34, 515-523 "
              "(1978)) could not be read. The publisher's copy refused a plain request (HTTP 403 at "
              "epubs.siam.org, page and PDF); the JSTOR copy returned an automated-access check; "
              "OpenAlex, Unpaywall and Semantic Scholar list no open copy; the paper predates arXiv "
              "and four web searches found no copy kept by the authors or an institution. The open "
              "texts that state the automaton (the 1978 Bulletin of the AMS paper by Greenberg, "
              "Hassard and Hastings, later papers and encyclopaedia pages) are different texts, so "
              "substitutes. Nothing was implemented; see REGISTRY_ISSUES 22.B.1.",
    "PM-067": "Boolean regulatory network: the source (Kauffman, 'Metabolic stability and epigenesis "
              "in randomly constructed genetic nets', J. Theor. Biol. 22, 437-467 (1969)) could not "
              "be read. The publisher's copy is closed (the DOI leads to an Elsevier linking page "
              "without the text; HTTP 403 for the PDF at sciencedirect.com); OpenAlex, Unpaywall and "
              "Semantic Scholar list no open copy; the paper predates arXiv and four web searches "
              "found no copy kept by the author or an institution. The author's 1969 letter in "
              "Nature and the later reviews of random Boolean networks are different texts, so "
              "substitutes. Nothing was implemented; see REGISTRY_ISSUES 22.B.2.",
    "PM-284": "ZGB surface reaction: the source (Ziff, Gulari, Barshad, 'Kinetic phase transitions in "
              "an irreversible surface-reaction model', Phys. Rev. Lett. 56, 2553-2556 (1986)) could "
              "not be read. The publisher's copy refused a plain request (HTTP 403 at link.aps.org "
              "and journals.aps.org); OpenAlex, Unpaywall and Semantic Scholar list no open copy; "
              "the first author's pages at the University of Michigan and that university's "
              "repository search refused a plain request (HTTP 403), as did the ResearchGate page "
              "of the paper; the paper predates arXiv. Later papers on arXiv that restate the model "
              "are different texts, so substitutes. Nothing was implemented; see REGISTRY_ISSUES "
              "22.B.3.",
}
