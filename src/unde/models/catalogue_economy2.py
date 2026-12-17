"""Reasons why the three input-output models of batch 19 are blocked: the
Leontief input-output model (PM-092), the inoperability input-output model
(PM-139) and the adaptive regional input-output model, ARIO (PM-093).  The
source of none of them could be read, so nothing was built.  The reasons are
added to :data:`unde.models.catalogue.BLOCKED`.

(The module is named ``economy2`` because ``catalogue_economy`` already holds
the production-network package of batch 14.)
"""

from __future__ import annotations

BLOCKED_ECONOMY2: dict[str, str] = {
    "PM-092": "Leontief input-output: the source (Leontief, 'Quantitative Input and Output "
              "Relations in the Economic System of the United States', Review of Economics and "
              "Statistics 18, 105-125 (1936)) could not be read. The publisher's archive serves "
              "it only to subscribers and no index lists an open copy. A copy once held on a "
              "university course site is no longer there. The other texts found (a 1951 magazine "
              "article by the same author, a historical study by another author) are different "
              "texts, which are substitutes. Nothing was built; see REGISTRY_ISSUES 22.F.1.",
    "PM-139": "Inoperability input-output model: the source (Haimes and Jiang, 'Leontief-Based "
              "Model of Risk in Complex Interconnected Infrastructures', Journal of Infrastructure "
              "Systems 7, 1-12 (2001)) could not be read. The publisher refused the request and no "
              "index lists an open copy or a preprint. The other texts found (the second author's "
              "2003 dissertation, later articles and a book chapter by the same group) are "
              "different texts, which are substitutes. Nothing was built; see REGISTRY_ISSUES "
              "22.F.2.",
    "PM-093": "ARIO: the source (Hallegatte, 'An Adaptive Regional Input-Output Model and its "
              "Application to the Assessment of the Economic Cost of Katrina', Risk Analysis 28, "
              "779-799 (2008)) could not be read. The publisher refused the request; the author's "
              "repository record holds no file, the conference record holds the abstract only, and "
              "the author's own site did not answer. The open texts by the same author (a 2012 "
              "working paper and a 2014 article) describe a later, changed version of the model "
              "under other titles, which are substitutes. Nothing was built; see REGISTRY_ISSUES "
              "22.F.3.",
}
