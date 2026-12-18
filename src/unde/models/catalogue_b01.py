"""Reasons why eleven models of batch B01 (engine E1) are blocked: their
sources could not be read on 2026-12-17 (fetched with curl, no sign-in).  The package adds
no model; the reasons are added to :data:`unde.models.catalogue.BLOCKED`.
See docs/REGISTRY_ISSUES.md section 26.
"""

from __future__ import annotations

_NO_OA = "OpenAlex lists no open copy."
_TAIL = " Later texts that restate the model are different texts and were not used. Nothing was implemented; see REGISTRY_ISSUES 26.A."

BLOCKED_B01: dict[str, str] = {
    "PM-338": "Spatial kernel epidemic: the registry's source (Keeling et al., 'Dynamics of the "
              "2001 UK Foot and Mouth Epidemic: Stochastic Dispersal in a Heterogeneous "
              "Landscape', Science (2001), doi 10.1126/science.1065973) could not be "
              "read. The DOI answered a direct request with HTTP 403. " + _NO_OA + _TAIL,
    "PM-353": "Norms game: the registry's source (Axelrod, 'An Evolutionary Approach to Norms', "
              "American Political Science Review (1986), doi 10.2307/1960858) "
              "could not be read. The DOI leads to the JSTOR landing page, which gives no text "
              "to a direct request. " + _NO_OA + _TAIL,
    "PM-357": "Paradigm succession model: the registry's source (Bornholdt, Jensen, Sneppen, "
              "'Emergence and Decline of Scientific Paradigms', Phys. Rev. Lett. "
              "(2011), doi 10.1103/PhysRevLett.106.058701) could not be read. The DOI answered a "
              "plain request with HTTP 403. " + _NO_OA + " A web search found no preprint." + _TAIL,
    "PM-365": "Nucleation and growth (KJMA): the registry's source (Avrami, 'Kinetics of Phase "
              "Change. I', J. Chem. Phys. (1939), doi 10.1063/1.1750380) could not "
              "be read. The DOI answered a direct request with HTTP 403. " + _NO_OA + _TAIL,
    "PM-385": "Hoax and fact-check model: the registry's source (Tambuscio et al., "
              "'Fact-checking Effect on Viral Hoaxes: A Model of Misinformation Spread in Social "
              "Networks', WWW '15 Companion (2015), doi 10.1145/2740908.2742572) could "
              "not be read. The DOI answered a direct request with HTTP 403. OpenAlex lists a copy "
              "in the University of Turin repository; its landing page names a PDF, but the PDF "
              "address answered with an HTML page, not the paper." + _TAIL,
    "PM-387": "Information-then-adoption diffusion: the registry's source (Banerjee, Chandrasekhar, "
              "Duflo, Jackson, 'The Diffusion of Microfinance', Science (2013), doi "
              "10.1126/science.1236498) could not be read. The DOI answered a direct request with "
              "HTTP 403. OpenAlex lists the NBER working paper w17743 as the open copy; the NBER "
              "PDF address also answered HTTP 403. The working paper is in any case an earlier "
              "text, not the published article." + _TAIL,
    "PM-403": "Anti-coordination game: the registry's source (Bramoulle, 'Anti-coordination and "
              "social interactions', Games and Economic Behavior (2007), doi "
              "10.1016/j.geb.2005.12.006) could not be read. The DOI leads to the publisher's "
              "landing page, which gives no text to a direct request. " + _NO_OA + " A web search "
              "found only other papers (a 2004 paper of the same author with coauthors on network "
              "formation, a 2012 note by other authors)." + _TAIL,
    "PM-450": "Hierarchical majority voting: the registry's source (Galam, 'Majority rule, "
              "hierarchical structures, and democratic totalitarianism: A statistical approach', "
              "J. Math. Psychology (1986), doi 10.1016/0022-2496(86)90019-2) could "
              "not be read. OpenAlex marks it open at the publisher, but the DOI and the "
              "publisher's PDF address answered a direct request with an HTML page, not the "
              "paper." + _TAIL,
    "PM-477": "Upstream reciprocity: the registry's source (Nowak, Roch, 'Upstream reciprocity and "
              "the evolution of gratitude', Proc. R. Soc. B (2007), doi "
              "10.1098/rspb.2006.0125) could not be read. The DOI answered a direct request with "
              "HTTP 403. OpenAlex lists a PubMed Central copy (PMC2197219); PubMed Central "
              "answered HTTP 403 and the Europe PMC full-text service answered HTTP 503 and 504 "
              "on two tries." + _TAIL,
    "PM-541": "Bayesian dialogue (agreeing to disagree): the registry's source (Geanakoplos, "
              "Polemarchakis, 'We can't disagree forever', J. Economic Theory "
              "(1982), doi 10.1016/0022-0531(82)90099-0) could not be read. The DOI leads to the "
              "publisher's landing page, which gives no text to a direct request. " + _NO_OA +
              " The Cowles Foundation discussion paper 639 of the same title is listed by Yale's "
              "repository, but its download address answered with an HTML page, and it is an "
              "earlier text, not the published article." + _TAIL,
    "PM-543": "Win-stay, lose-shift dynamics: the registry's source (Nowak, Sigmund, 'A strategy "
              "of win-stay, lose-shift that outperforms tit-for-tat in the Prisoner's Dilemma "
              "game', Nature (1993), doi 10.1038/364056a0) could not be read. The "
              "DOI leads to the publisher's landing page; the PDF address answered with a script "
              "page, not the paper. " + _NO_OA + _TAIL,
}
