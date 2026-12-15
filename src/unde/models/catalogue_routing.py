"""Reasons why dynamic network flow (PM-036), Wardrop traffic assignment
(PM-197) and Muskingum flood routing (PM-319) are blocked.  The package adds
no model; the reasons are added to :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

BLOCKED_ROUTING: dict[str, str] = {
    "PM-036": "Dynamic network flow: the registry's source (Ford, Fulkerson, 'Constructing "
              "Maximal Dynamic Flows from Static Flows', Operations Research 6(3), 419-433 "
              "(1958), doi 10.1287/opre.6.3.419) could not be read. The DOI and the publisher's "
              "PDF address answered plain requests with HTTP 403; OpenAlex lists no open copy. "
              "The authors' RAND memorandum of the same title (RM-1981, 1957) and the RAND page "
              "of their paper P-1079 answered HTTP 403, as did the robots.txt of rand.org and of "
              "the report server that lists a scan of P-1079, so nothing was fetched from either. "
              "Three web searches found no other copy. The authors' book and later texts that "
              "restate the method are different texts and were not used. Nothing was "
              "implemented; see REGISTRY_ISSUES 24.B.1.",
    "PM-197": "Wardrop traffic assignment: the registry's source (Wardrop, 'Some Theoretical "
              "Aspects of Road Traffic Research', Proc. Institution of Civil Engineers 1(3), "
              "325-362 (1952), doi 10.1680/ipeds.1952.11259) could not be read. The DOI, the "
              "publisher's PDF address and its PDF viewer answered plain requests with HTTP 403; "
              "OpenAlex lists no open copy. A scan is listed on a personal page of a research "
              "institute whose robots.txt disallows automated agents, so it was not fetched; a "
              "copy once listed on a university page is gone (HTTP 404). Three web searches "
              "found no other copy. Later texts that restate the two principles are different "
              "texts and were not used. Nothing was implemented; see REGISTRY_ISSUES 24.B.2.",
    "PM-319": "Muskingum flood routing: the registry's source (Cunge, 'On the Subject of a "
              "Flood Propagation Computation Method (Muskingum Method)', Journal of Hydraulic "
              "Research 7(2), 205-230 (1969), doi 10.1080/00221686909500264) could not be read. "
              "The DOI and the publisher's PDF address answered plain requests with HTTP 403; "
              "OpenAlex lists no open copy. The library of the journal's association lists the "
              "paper, but its robots.txt disallows the download address, so it was not fetched. "
              "Three web searches found only later texts by other authors that explain the "
              "method; they are different texts and were not used. Nothing was implemented; see "
              "REGISTRY_ISSUES 24.B.3.",
}
