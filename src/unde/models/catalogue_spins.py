"""Specification of the majority-vote model with noise (PM-108, engine E1) and
the reasons why Glauber dynamics of the Ising model (PM-051) and Kawasaki spin
exchange (PM-233) are blocked.  They are added to
:data:`unde.models.catalogue.SPECS` and :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import ImitationRule, ModelSpec, ParamSpec, SourceRef

_TS = "tests/verification/test_batch18_majority_vote.py::"

MAJORITY_VOTE = ModelSpec(
    id="PM-108", name="Majority-vote with noise", engine="E1",
    summary="Everyone holds one of two opinions. One person at a time looks at their neighbours "
            "and takes the opinion of the majority, except that with a small probability, the "
            "noise, they take the opposite one. With little noise one opinion dominates; above a "
            "critical noise the two stay balanced.",
    rule=ImitationRule(states=("-1", "+1"), clock="random-sequential", majority_noise="q"),
    params=(
        ParamSpec(name="q", symbol="q", lower=0.0, upper=1.0, source_symbol="q",
                  meaning="noise: probability that an updated node takes the opinion of the "
                          "minority of its neighbours instead of the majority"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/bf01060069",
        implemented_from="M. J. de Oliveira, 'Isotropic majority-vote model on a square lattice', "
                         "J. Stat. Phys. 66, 273-281 (1992); read as a copy of the printed article "
                         "(9 pages, with the journal's page numbers) hosted by a third-party "
                         "paper index (scispace.com)",
        url="https://scispace.com/pdf/isotropic-majority-vote-model-on-a-square-lattice-3nm1lfv2y7.pdf",
        read="full",
        locations="Sec. 1 (definition of the model, Eq. 1 for the flip probability, the tie rule, "
                  "the range of q, the factor (1 − q)/q between a closed path and its reverse, the "
                  "bounds on the critical noise); Sec. 2 (Eqs. 3-5: magnetization, susceptibility, "
                  "fourth-order cumulant; Eqs. 6-9: finite-size scaling); Sec. 3 (the simulation "
                  "procedure, 9 × 10^4 Monte Carlo steps, L = 5 to 80; Figs. 1-8 and the fitted "
                  "values); Sec. 4",
        notes="The registry row gives time as discrete and the noise q as the only parameter, as "
              "the paper does. The paper defines the model on 'a regular lattice' for any choice "
              "of neighbourhood and studies the square lattice with the four nearest neighbours "
              "and periodic boundaries; Eq. 1 is applied here to the neighbours of a node on any "
              "undirected network without link weights, which is the registry's static graph. "
              "On a network a node may have no neighbours: Eq. 1 then gives a tie (S(0) = 0), so "
              "such a node changes with probability 1/2. The paper gives no single value of q "
              "(it scans 0.03 to 0.12 and reports the critical value 0.075 ± 0.001), so q has no "
              "default. The paper restricts q to [0, 1/2]; values up to 1 are accepted here "
              "because Eq. 1 is defined for them (the paper maps q > 1/2 to 1 − q by reversing "
              "one sublattice of the square lattice). The paper starts its runs from a random "
              "configuration: start with half of the nodes chosen at random. Published values "
              "compared in the tests: the cumulant at q = 0.075 (U* = 0.61 ± 0.01) and the "
              "magnetization at q = 0.075 (0.94 L^(−1/8)); see REGISTRY_ISSUES 21.A.1 for the "
              "measured numbers. Not reproduced: the fitted exponents and the amplitudes of the "
              "susceptibility, which need lattices up to L = 80 and runs longer than a test "
              "allows; the pair-approximation value 5/37, which comes from another paper.",
    ),
    analytic=("majority_vote_flip_probability", "majority_vote_stationary_distribution",
              "majority_vote_moments", "majority_vote_square_lattice_estimates"),
    verification=(
        _TS + "test_flip_probability_is_eq_1",
        _TS + "test_closed_path_and_its_reverse_differ_by_the_factor_of_the_paper",
        _TS + "test_small_network_matches_exact_markov_chain",
        _TS + "test_stationary_moments_on_a_small_lattice_match_the_exact_chain",
        _TS + "test_noise_one_half_makes_the_spins_independent",
        _TS + "test_sublattice_reversal_maps_q_to_one_minus_q",
        _TS + "test_cumulant_and_magnetization_at_the_published_critical_noise",
        _TS + "test_order_below_and_disorder_above_the_critical_noise",
    ),
    notes="One step of a run is as many updates as there are nodes (one Monte Carlo step of the "
          "source); the time axis counts these steps. With noise above 0 there is no end state: "
          "a run needs a time limit. Without noise a run ends when every node agrees with more "
          "than half of its neighbours, which a node without neighbours never does. The network must be undirected and without link weights. "
          "The magnetization reported is (number at +1 − number at −1)/N.",
)

SPINS_SPECS = (MAJORITY_VOTE,)

BLOCKED_SPINS: dict[str, str] = {
    "PM-051": "Ising / Glauber dynamics: the source (Glauber, 'Time-dependent statistics of the "
              "Ising model', J. Math. Phys. 4, 294-307 (1963)) could not be read. The publisher's "
              "copy refused a plain request (HTTP 403 at pubs.aip.org); OpenAlex, Unpaywall and "
              "Semantic Scholar list no open copy, and the OSTI record has no full text. The one "
              "third-party copy found by web searches (a file on a personal page at "
              "home.ustc.edu.cn) answers 'not found'; an archive snapshot of that file is listed, "
              "but the archive host is not reachable from the session (connection reset) and was "
              "not tried another way. Other texts that state the model are substitutes. Nothing "
              "was built; see REGISTRY_ISSUES 21.A.2.",
    "PM-233": "Kawasaki spin exchange: the source (Kawasaki, 'Diffusion constants near the "
              "critical point for time-dependent Ising models. I', Phys. Rev. 145, 224-230 "
              "(1966)) could not be read. The publisher's copy refused a plain request (HTTP 403 "
              "at link.aps.org and journals.aps.org); OpenAlex, Unpaywall and Semantic Scholar "
              "list no open copy; five web searches found no author's, repository or third-party "
              "copy. Other texts that state the model are substitutes. Nothing was built; see "
              "REGISTRY_ISSUES 21.A.3.",
}
