"""Specification of the word-of-mouth election model of batch B12 (PM-447, engine E6).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, SourceRef, WordOfMouthElectionRule
from ._b12 import p, wiring

_T = "tests/verification/test_b12_election.py::"
_R = wiring("alpha", "kmin", "persuasion", "candidates", "electorate", "lists")

ELECTION = ModelSpec(
    id="PM-447", name="Word-of-mouth election model", engine="E6",
    summary="In a proportional election with open lists, voters who back a party still "
            "pick one of its candidates. Each candidate persuades some acquaintances, who "
            "become activists and persuade their own acquaintances, so each candidate's "
            "support grows as a branching tree until the party's electorate is used up. "
            "Rescaled by the list average, the votes per candidate follow one curve, close "
            "to the lognormal found in Italian, Polish and Finnish elections.",
    rule=WordOfMouthElectionRule(**_R),
    variants={"all_contacts_new": WordOfMouthElectionRule(**_R, parent_counts=False)},
    substrates=("none",),
    params=(
        p("alpha", "alpha", "exponent of the distribution of acquaintances p(k) ~ k^-alpha",
          2.45, "2.45, the source's fit (Fig. 2)", origin="source", lower=1.0 + 1e-9,
          upper=10.0),
        p("kmin", "k_min", "fewest acquaintances a voter has", 10.0,
          "ten, the source's fit (Fig. 2)", origin="source", lower=1.0, upper=1e5),
        p("persuasion", "r", "chance that one attempt persuades an undecided acquaintance",
          0.25, "0.25, the source's fit (Fig. 2)", origin="source", lower=0.0, upper=1.0),
        p("candidates", "Q", "candidates on the list", 15.0,
          "fifteen, in the 10-30 range the source gives for a district", lower=1.0,
          upper=1e4),
        p("electorate", "N", "voters of the party in the district (candidates included)",
          15000.0, "fifteen thousand, so the list average v0 = N/Q is a thousand, one of the "
                   "source's windows (Fig. 1)", lower=1.0, upper=1e8),
        p("lists", "lists", "number of lists simulated", 200.0, "two hundred", lower=1.0,
          upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.99.138701",
        implemented_from="S. Fortunato and C. Castellano, 'Scaling and universality in "
                         "proportional elections', Phys. Rev. Lett. 99 (2007) 138701",
        url="https://arxiv.org/abs/physics/0612140v2",
        read="full",
        locations="Eqs. 1-2 and Fig. 2 for the universal curve and its lognormal fit, Fig. 3 "
                  "and the text after it for the model and the fitted parameters",
        substitute=False,
        notes="Read from arXiv physics/0612140v2, the authors' final version marked 'to "
              "appear on Physical Review Letters'. The source does not say whether the voter "
              "who persuaded someone is one of that person's k acquaintances; here it is (k - "
              "1 undecided acquaintances below each voter), and the variant all_contacts_new "
              "gives every voter k new ones. The source's model curve is convolved over the "
              "empirical (Q, N) pairs, which are not printed; here one (Q, N) is run. "
              "Reproduced: scaling with vQ/N alone, mean of vQ/N exactly 1, and the "
              "decreasing part (vQ/N >= 1) of the lognormal of Eq. 2. Not reproduced: the "
              "rising part; the model gives more candidates far below the average (24-33% "
              "below 0.3 against 26% for the lognormal, 8-9% below 0.1 against 4.5%).",
    ),
    analytic=("election_lognormal_sf",),
    verification=(
        _T + "test_votes_add_up_and_average_one",
        _T + "test_distribution_depends_on_vq_over_n_only",
        _T + "test_decreasing_part_follows_the_lognormal",
    ),
)

ELECTION_SPECS = (ELECTION,)
