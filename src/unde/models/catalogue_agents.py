"""Reasons why the marked Hawkes process (PM-095), spreading activation
(PM-276) and the contract net protocol (PM-287) are blocked.  The package
adds no model; the reasons are added to
:data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

BLOCKED_AGENTS: dict[str, str] = {
    "PM-095": "Marked Hawkes: the registry row cites no source at all (the source cell is empty "
              "and the row's own check reads 'No source DOI'), so there is no text to implement "
              "from. The row names 'baseline, kernel, mark distribution and impact' without a "
              "form or a value for any of them. The existing rule kind 'marked-hawkes' was built "
              "for PM-098 from the paper that row cites (Ogata 1988), with that paper's kernel, "
              "impact function and estimates; using it here would put another row's source in "
              "the place of a missing one. Nothing was implemented; see REGISTRY_ISSUES 24.D.1.",
    "PM-276": "Spreading activation: the source (Collins, Loftus, 'A spreading-activation theory "
              "of semantic processing', Psychological Review 82(6), 407-428 (1975), the published "
              "article, read in full from the second author's university page) states the theory "
              "in words only. Its four processing assumptions give no equation: activation "
              "spreads 'in a decreasing gradient' whose decrease is 'inversely proportional to "
              "the accessibility or strength of the links', it is released 'at a fixed rate', it "
              "decreases 'over time and/or intervening activity' (called 'a noncommittal "
              "assumption' by the authors) and it sums to 'a threshold for firing'. No update "
              "rule, no decay law, no threshold and no link strength is given a form or a value; "
              "the only network is the sketch of Fig. 1, without numbers; the paper has no "
              "simulation, and its results are qualitative accounts of other authors' reaction "
              "times. The registry's 'decay per step' and 'firing threshold' as numbers belong "
              "to later texts. Any simulator would be the implementer's own model. Nothing was "
              "implemented; see REGISTRY_ISSUES 24.D.2.",
    "PM-287": "Contract net protocol: the source (Smith, 'The Contract Net Protocol: High-Level "
              "Communication and Control in a Distributed Problem Solver', IEEE Trans. Computers "
              "C-29(12), 1104-1113 (1980), the published article, read in full from a university "
              "course page) specifies the messages of the protocol and their slots, and leaves "
              "the decisions to the application: how a node ranks announcements, whether and "
              "when it bids, what makes a bid 'satisfactory', and what a manager does at the "
              "expiration time are each called 'task-specific', and for the decision to bid the "
              "paper's own defaults (Appendix E) say 'No default action is taken', so with the "
              "defaults alone no node ever bids. The paper gives no tasks, no durations, no "
              "message delays and no load, and reports no measured result of its simulator "
              "(CNET): its one example is the wording of three messages. A run would need a "
              "workload and bidding rules made up by the implementer, with nothing published to "
              "check it against. Nothing was implemented; see REGISTRY_ISSUES 24.D.3.",
}
