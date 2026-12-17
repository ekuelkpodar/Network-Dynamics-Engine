"""Specification of two competing SIS contagions (PM-011, engine E1) and the
reasons why optimal-velocity car following (PM-198) and max-plus timetable
delay propagation (PM-248) are blocked.  They are added to
:data:`unde.models.catalogue.SPECS` and :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import CompartmentalRule, Contact, ModelSpec, ParamSpec, SourceRef, Spontaneous

_TS = "tests/verification/test_batch17_competing_sis.py::"

COMPETITIVE_SIS = ModelSpec(
    id="PM-011", name="Competitive SIS", engine="E1",
    summary="Two contagions spread over the same network. A node carries at most one of them at a "
            "time and is susceptible to both again once it recovers. The contagion with the larger "
            "ratio of infection rate to recovery rate drives the other one out completely, if it "
            "can persist on the network at all.",
    rule=CompartmentalRule(
        states=("S", "I1", "I2"),
        transitions=(
            Contact(src="S", dst="I1", by="I1", rate="beta1"),
            Contact(src="S", dst="I2", by="I2", rate="beta2"),
            Spontaneous(src="I1", dst="S", rate="mu1"),
            Spontaneous(src="I2", dst="S", rate="mu2"),
        ),
        seed_state="I1", seed_states=("I1", "I2"), activation_state="I1",
    ),
    params=(
        ParamSpec(name="beta1", symbol="β1", unit="1/time", lower=0.0, source_symbol="β1",
                  meaning="rate at which a node carrying contagion 1 passes it to each susceptible "
                          "neighbour"),
        ParamSpec(name="beta2", symbol="β2", unit="1/time", lower=0.0, source_symbol="β2",
                  meaning="rate at which a node carrying contagion 2 passes it to each susceptible "
                          "neighbour"),
        ParamSpec(name="mu1", symbol="μ1", unit="1/time", lower=0.0, source_symbol="δ1",
                  meaning="rate at which a node carrying contagion 1 recovers and is susceptible again"),
        ParamSpec(name="mu2", symbol="μ2", unit="1/time", lower=0.0, source_symbol="δ2",
                  meaning="rate at which a node carrying contagion 2 recovers and is susceptible again"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/2187836.2187975",
        implemented_from="Prakash, Beutel, Rosenfeld, Faloutsos, 'Winner takes all: competing viruses "
                         "or ideas on fair-play networks', Proc. WWW 2012, 1037-1046; read as the "
                         "authors' copy of the same paper (10 pages, file dated November 2011) on "
                         "an author's page at Carnegie Mellon University",
        url="https://www.cs.cmu.edu/~roni/papers/WinnerTakesAll-WWW2012.pdf", read="full",
        locations="Sec. 3.1 and Fig. 2 (the three states; healing at rate δ, transmission to each "
                  "neighbour at rate β, full mutual immunity, the same rates at every node); "
                  "Sec. 4.2 (clique equations, fixed points N − δ/β, Eq. 2); Sec. 4.4 Eqs. (3)-(8), "
                  "Theorems 1-3; Sec. 5.1 (the three scenarios, 30 initial nodes per virus)",
        notes="The registry's μ1, μ2 are the paper's cure rates δ1, δ2. The paper gives no values of "
              "the four rates, only the strengths σ = λβ/δ of its three scenarios (0.6 and 0.2; 6 "
              "and 0.2; 6 and 4), so no parameter has a default. The paper's proofs are for the "
              "mean-field equations (its Eqs. 3-4), obtained by replacing a neighbour's state by its "
              "probability; what is run here is the stochastic process of its Sec. 3.1, which the "
              "paper also simulates. In the stochastic process on a finite network every contagion "
              "dies out eventually; 'persists' means for a time that grows very fast with the size "
              "of the network. Misprint in the paper: condition 1 of Lemma 9 reads 'σ1 < 1 and "
              "σ1 < 1'; Theorem 3 and the proof give σ1 < 1 and σ2 < 1. The clique scenarios are "
              "stated with βN/δ, where the largest eigenvalue of a clique is N − 1. Not "
              "reproduced: the runs on the AS-OREGON and PORTLAND networks (Figs. 1, 4, 5a; the "
              "data are not part of this package) and the barbell graph with weak links; the paper's "
              "simulation figures give no rates, so only their end states can be compared.",
    ),
    analytic=("competing_sis_strengths", "competing_sis_outcome", "competing_sis_clique_level"),
    verification=(
        _TS + "test_matches_exact_markov_chain",
        _TS + "test_clique_scenarios_end_as_in_the_paper[BELOW]",
        _TS + "test_clique_scenarios_end_as_in_the_paper[MIXED]",
        _TS + "test_clique_scenarios_end_as_in_the_paper[ABOVE]",
        _TS + "test_winner_reaches_its_level_without_a_competitor",
        _TS + "test_mean_field_equations_have_the_fixed_points_of_theorem_3",
    ),
    notes="The initial nodes carry contagion 1 and contagion 2 in turn (first 1, second 2, third "
          "1, ...): start with at least two nodes, or only contagion 1 is present and the model is "
          "the SIS model. Simulated as an exact continuous-time Markov process; on a weighted "
          "network the link weight multiplies both infection rates. A run above the threshold does "
          "not end by itself in any reasonable time: give a time limit. 'Cascade size' counts the "
          "nodes that ever carried contagion 1.",
)

STREAMS_SPECS = (COMPETITIVE_SIS,)

BLOCKED_STREAMS: dict[str, str] = {
    "PM-198": "Optimal velocity car-following: the source (Bando, Hasebe, Nakayama, Shibata, Sugiyama, "
              "'Dynamical model of traffic congestion and numerical simulation', Phys. Rev. E 51, "
              "1035-1042 (1995)) could not be read. The publisher's copy refused a plain request "
              "(HTTP 403 at journals.aps.org and link.aps.org); OpenAlex, Unpaywall and Semantic "
              "Scholar list no open copy; the paper is not on arXiv, and the authors' preprint listed "
              "by INSPIRE is a different, later paper ('Phenomenological study of dynamical model of "
              "traffic flow'). Other texts that state the model are substitutes. Nothing was built; "
              "see REGISTRY_ISSUES 20.F.2.",
    "PM-248": "Max-plus timetable delay propagation: the source (Goverde, 'A delay propagation "
              "algorithm for large-scale railway traffic networks', Transportation Research Part C "
              "18, 269-287 (2010)) could not be read. The publisher's copy is closed (HTTP 403 at "
              "sciencedirect.com); OpenAlex, Unpaywall and Semantic Scholar list no open copy; the "
              "repository copies found by a web search were not served (an automated-access check "
              "at core.ac.uk, 'File not found' at repository.tudelft.nl, HTTP 403 at "
              "research.tudelft.nl). The author's 2006 conference paper with a similar title is a "
              "different text. Nothing was built; see REGISTRY_ISSUES 20.F.3.",
}
