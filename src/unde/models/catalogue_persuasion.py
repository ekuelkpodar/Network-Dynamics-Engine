"""Reasons why the Maki-Thompson rumor (PM-008), the stochastic threshold
model (PM-022) and the social impact model (PM-172) are blocked.  The package
adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

BLOCKED_PERSUASION: dict[str, str] = {
    "PM-008": "Maki-Thompson rumor: the registry names only a book (Maki, Thompson, 'Mathematical "
              "Models and Applications, with Emphasis on the Social, Life, and Management "
              "Sciences', Prentice-Hall, 1973; no DOI), and the book could not be read. The only "
              "copy found online is a scan in a lending library that is marked access-restricted "
              "(it is lent to signed-in members, not served to a plain request); no open copy was "
              "found by a web search. The later papers that restate the model are different "
              "texts and were not used. Nothing was implemented; see REGISTRY_ISSUES 24.A.1.",
    "PM-022": "Stochastic Threshold: the registry row cites no source at all (the source cell is "
              "empty; the row's own check says 'No source DOI'), so there is no text to read. The "
              "mechanism line ('adoption probability rises smoothly around a threshold') names "
              "neither the function nor the update, and choosing a paper for it would be a "
              "substitute. Nothing was implemented; see REGISTRY_ISSUES 24.A.2.",
    "PM-172": "Social impact model: the registry's source (Nowak, Szamrej, Latane, 'From private "
              "attitude to public opinion: a dynamic theory of social impact', Psychological "
              "Review 97, 362-376 (1990), doi 10.1037/0033-295x.97.3.362) could not be read. The "
              "publisher answered a plain request with HTTP 403 (an automated-access check); "
              "OpenAlex, Unpaywall and Semantic Scholar list no open copy; two web searches found "
              "no copy kept by an author or an institution. Later papers and reviews that restate "
              "the model are different texts and were not used. Nothing was implemented; see "
              "REGISTRY_ISSUES 24.A.3.",
}
