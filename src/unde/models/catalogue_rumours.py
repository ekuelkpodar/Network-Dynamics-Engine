"""The rumours package of batch 20: the two-factor worm model (PM-100, engine
E4) and the reasons why the Daley-Kendall rumour (PM-007) and the SIHR rumour
(PM-009) are blocked.  Listed in :data:`unde.models.catalogue.SPECS` and
:data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_T = "tests/verification/test_batch20_worm.py::"
_SEC6 = "Section 6, the values given for Fig. 7"

TWO_FACTOR_WORM = ModelSpec(
    id="PM-100", name="Two-factor worm model", engine="E4",
    summary="The spread of an Internet worm that scans addresses at random, so that every "
            "infected computer can reach every other one. Two things hold the worm back, and "
            "both grow with the outbreak: people clean infected computers and patch computers "
            "that are still vulnerable, and the worm's own traffic congests the network and "
            "slows its scanning. The number of infected computers therefore levels off well "
            "below the whole population, and the number still spreading the worm rises to a "
            "peak and then falls.",
    rule=OdeRule(system="two-factor-worm", variables=("S", "I", "R", "Q")),
    params=(
        ParamSpec(name="hosts", symbol="N", meaning="number of hosts under consideration: all the "
                  "computers the worm could infect at the start", unit="hosts", lower=0.0,
                  default=1_000_000.0, default_origin="source",
                  default_reason=_SEC6 + ": N = 1,000,000"),
        ParamSpec(name="infectious_0", symbol="I₀", source_symbol="I0", meaning="number of infectious "
                  "hosts at the start; all the others are susceptible", unit="hosts", lower=0.0,
                  default=1.0, default_origin="source", default_reason=_SEC6 + ": I0 = 1"),
        ParamSpec(name="infection_rate", symbol="β₀N", source_symbol="β0 (the source gives β0 = 0.8/N)",
                  meaning="initial infection rate times the number of hosts: the rate at which one "
                          "infectious host infects others while nearly all hosts are susceptible and "
                          "the network is not yet congested", unit="1/time", lower=0.0, default=0.8,
                  default_origin="source", default_reason=_SEC6 + ": β0 = 0.8/N"),
        ParamSpec(name="sensitivity", symbol="η", meaning="how strongly the infection rate falls as "
                  "the infectious hosts grow: the rate is β₀(1 − I/N)^η. 0 gives a constant rate",
                  lower=0.0, default=3.0, default_origin="source", default_reason=_SEC6 + ": η = 3"),
        ParamSpec(name="removal_rate", symbol="γ", meaning="rate at which an infectious host is removed "
                  "from circulation (cleaned, patched, filtered or disconnected)", unit="1/time",
                  lower=0.0, default=0.05, default_origin="source", default_reason=_SEC6 + ": γ = 0.05"),
        ParamSpec(name="immunisation_rate", symbol="μN", source_symbol="µ (the source gives µ = 0.06/N)",
                  meaning="rate of removal of susceptible hosts times the number of hosts: the rate at "
                          "which a susceptible host is patched or filtered once every other host has "
                          "been infected", unit="1/time", lower=0.0, default=0.06,
                  default_origin="source", default_reason=_SEC6 + ": µ = 0.06/N"),
        ParamSpec(name="immunisation_driver", symbol="driver", kind="choice",
                  choices=("infected", "infectious"),
                  meaning="what the removal of susceptible hosts is proportional to: 'infected' is "
                          "the number of hosts infected so far, J = I + R, as the source's equations "
                          "are printed; 'infectious' is the number of hosts infectious now, I, which "
                          "is not in the source's text but is what its Fig. 7 shows",
                  default="infected", default_origin="source",
                  default_reason="Eqs. (15) and (17): dQ/dt = µ S(t) J(t). The other value is the "
                                 "implementers' reading of Fig. 7 (REGISTRY_ISSUES 23.A.3)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/586110.586130",
        implemented_from="C. C. Zou, W. Gong, D. Towsley, 'Code Red worm propagation modeling and "
                         "analysis', Proc. 9th ACM Conference on Computer and Communications Security "
                         "(CCS'02), Washington DC, 2002, pp. 138-147; the ten pages of the conference "
                         "paper (with the ACM copyright notice of CCS'02) as the copy on the first "
                         "author's page at the University of Central Florida",
        url="https://www.cs.ucf.edu/~czou/research/codered.pdf",
        read="full",
        locations="Section 3 (the simple epidemic model, Eqs. 1-3, and the Kermack-McKendrick model, "
                  "Eqs. 4-6); Section 4 (Table 1 and Eqs. 7-9); Section 6 (Eqs. 14-18, the parameter "
                  "values and Fig. 7; 'I(t) reaches its maximum value at t = 29'); Section 5 was "
                  "read and is not implemented",
        notes="The whole paper was read (Sections 1-7; the reference list was not used). "
              "Implemented: the differential equations of Section 6, Eq. (17), with the values the "
              "source gives for its Fig. 7 as defaults. The source defines the model for one "
              "well-mixed population, without a network, and says so ('worms without topology "
              "constraint'); the registry claims no substrate. Not implemented: the discrete-time "
              "simulation of Section 5 (each worm copy tries a random host after a random delay; "
              "hosts are immunised so that C(t) = a J(t)), which is a different, stochastic "
              "procedure whose details are only partly given. The source does not state the unit "
              "of t in Fig. 7, nor how t is mapped to the hours of its Fig. 9. Found while "
              "verifying (REGISTRY_ISSUES 23.A.3): with the printed equations and values the "
              "curves differ from the source's Fig. 7 (J at t = 80: 7.63e5 here, about 8.2e5 in "
              "the figure; Q: 2.36e5 against about 1.8e5). With dQ/dt = µ S I in place of the "
              "printed µ S J the figure is matched to the precision of reading it (8.18e5 and "
              "1.79e5), so the figure seems to have been computed with I. The printed equation is "
              "the default; the other is offered as immunisation_driver = 'infectious' and is "
              "labelled as our reading. The time axis of Fig. 7 also seems to be shifted by one "
              "unit (its simple-epidemic curve passes N/2 at about 18.3; the solution of Eq. 1 "
              "does so at 17.27), which accounts for the stated peak at t = 29: the peak is at "
              "27.5 (printed equation) or 27.9 (Fig. 7 reading).",
    ),
    analytic=("worm_simple_epidemic", "worm_no_removal_infected", "worm_infection_rate",
              "worm_peak_susceptible", "worm_susceptible_given_removed"),
    verification=(
        _T + "test_simple_epidemic_limit_is_the_logistic_curve",
        _T + "test_no_removal_closed_form_with_immunisation[infected]",
        _T + "test_no_removal_closed_form_with_immunisation[infectious]",
        _T + "test_kermack_mckendrick_limit_and_threshold_of_eq_6",
        _T + "test_infectious_driver_closed_form",
        _T + "test_peak_condition_of_eq_18[infected]",
        _T + "test_peak_condition_of_eq_18[infectious]",
        _T + "test_full_model_against_an_independent_integration[infected]",
        _T + "test_full_model_against_an_independent_integration[infectious]",
        _T + "test_figure_7_values_are_matched_by_the_infectious_driver",
    ),
    notes="Runs without a network and without randomness: every realisation is the same. A run "
          "needs a time limit; the source's Fig. 7 runs to t = 80 (it does not name the unit). "
          "Numbers of hosts are real numbers, as in the source's equations, not whole hosts.",
)

RUMOURS_SPECS = (TWO_FACTOR_WORM,)

BLOCKED_RUMOURS: dict[str, str] = {
    "PM-007": "Daley-Kendall rumor: the source (Daley, Kendall, 'Epidemics and rumours', Nature 204, "
              "1118 (1964)) could not be read. The publisher's page shows the abstract only and "
              "its PDF address returns the same subscription page; OpenAlex and Semantic Scholar "
              "list the letter as closed and Europe PMC points back to the publisher's closed "
              "PDF; the letter predates preprint servers and the searches found no copy kept by "
              "an author or an institution (a Harvard repository entry holds the abstract only). "
              "The texts that state the model (Daley and Kendall, 'Stochastic rumours', 1965, "
              "and later books and reviews) are different texts, so substitutes. Nothing was "
              "implemented; see REGISTRY_ISSUES 23.A.1.",
    "PM-009": "SIHR rumor (forgetting-remembering): the source (Zhao, Wang, Chen, Wang, Cheng, Cui, "
              "'SIHR rumor spreading model in social networks', Physica A 391, 2444-2453 (2012)) "
              "could not be read. The DOI leads to an Elsevier linking page without the text and "
              "the article page refused a plain request (HTTP 403 at sciencedirect.com); OpenAlex "
              "and Semantic Scholar list the article as closed, arXiv has no version of it, and "
              "two web searches found only bibliographic records. Later papers that restate or "
              "extend the SIHR model are different texts, so substitutes. Nothing was "
              "implemented; see REGISTRY_ISSUES 23.A.2.",
}
