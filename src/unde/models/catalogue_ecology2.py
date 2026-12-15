"""Specs of the patch occupancy model of Levins (PM-160) and of the
host-parasite models of Anderson and May (PM-309), both systems of
differential equations run by engine E4, and the reason why the
consumer-resource model of MacArthur (PM-251) is blocked.

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.  (The module is named ``ecology2`` because ``catalogue_ecology``
already holds the ecology package of batch 16.)
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_PATCH = "tests/verification/test_e4_patch_occupancy.py::"
_PARA = "tests/verification/test_e4_macroparasite.py::"
_FIG4 = "caption of Fig. 4 (model A); the same value in the captions of Figs. 2, 5, 7, 9 and 10"

PATCH_OCCUPANCY = ModelSpec(
    id="PM-160", name="Levins patch occupancy", engine="E4",
    summary="A species lives as many local populations on separate sites. Each local population "
            "dies out at a fixed rate, and empty sites are recolonised by migrants from the "
            "occupied ones. The number of occupied sites settles where the two rates balance; "
            "when local extinction is faster than migration the species disappears from the "
            "whole region.",
    rule=OdeRule(system="patch-occupancy", variables=("N",)),
    params=(
        ParamSpec(name="migration", symbol="m", meaning="migration rate: the rate at which migrants "
                  "from one local population found a new one when every other site is vacant",
                  unit="1/day", lower=0.0, default=0.1, default_origin="source",
                  default_reason="worked example after Eq. 4 (p. 238): 'a clear plot at a given "
                                 "distance D is reinvaded on the average in 10 days, so that m is "
                                 "0.1'; the same example also gives 0.5 (an adjacent plot) and 0.02 "
                                 "(twice the distance)"),
        ParamSpec(name="extinction", symbol="E", meaning="extinction rate of a local population",
                  unit="1/day", lower=0.0, default=0.05, default_origin="chosen",
                  default_reason="the source prints no value of E; half the default migration rate, "
                                 "so that half the sites are occupied at equilibrium (the top of "
                                 "the migration curve of its Fig. 1)"),
        ParamSpec(name="sites", symbol="T", meaning="total number of sites that can support a local "
                  "population", lower=0.0, default=100.0, default_origin="chosen",
                  default_reason="the source prints no value of T; with 100 sites the number of "
                                 "local populations reads as a percentage"),
        ParamSpec(name="occupied_0", symbol="N(0)", meaning="number of local populations at the "
                  "start", lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source prints no starting value; a single local population, "
                                 "from which the region is invaded"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1093/besa/15.3.237",
        implemented_from="R. Levins, 'Some demographic and genetic consequences of environmental "
                         "heterogeneity for biological control', Bulletin of the Entomological "
                         "Society of America 15, 237–240 (1969); the published article, as a scan "
                         "of the journal pages on a course page of Lake Forest College (the "
                         "publisher refused the request)",
        url="http://campus.lakeforest.edu/menke/PDFs/Bio373/Levins_1969_BulEntSocA.pdf",
        read="full",
        locations="Section 'Migration and extinction': Eq. 1 (dN/dt = mN(1 − N/T) − EN), Eq. 2 "
                  "(equilibrium), Fig. 1 and its caption, the worked example of Eqs. 4–5 (m = 0.5, "
                  "0.1, 0.02); Section 'Local fluctuation': Eq. 6, 'formally identical with "
                  "equation (1)'; Appendix I: Eqs. 11–16 (its solution)",
        notes="The whole article was read, as page images (the text layer of the scan is OCR and "
              "garbles the formulas). Eq. 1 with constant m and E is implemented. The source "
              "defines it for a region without a network (migrants reach any site); the registry "
              "lists no substrate. Not implemented: the extinction rate that varies in time (Eq. "
              "3, the peak of a distribution that the source obtains from a diffusion "
              "approximation without giving the distribution of E), the decay of m with distance "
              "(Eqs. 4–5, a formula for the parameter, not a spatial model) and the equations of "
              "a single local population under predation (Eqs. 6–10). The registry names the "
              "parameters c and e; the source's symbols m and E are used. See REGISTRY_ISSUES "
              "23.E.1.",
    ),
    analytic=("levins_equilibrium", "levins_occupancy_curve"),
    verification=(
        _PATCH + "test_solution_is_the_closed_form_of_the_appendix",
        _PATCH + "test_equilibrium_of_eq_2",
        _PATCH + "test_pest_cannot_persist_when_extinction_exceeds_migration",
        _PATCH + "test_fig_1_same_change_of_extinction_matters_more_near_the_threshold",
    ),
    notes="Runs without a network and without randomness: every realisation is the same. A run "
          "needs a time limit, in the unit of time of the rates (days for the default values).",
)

MACROPARASITE = ModelSpec(
    id="PM-309", name="Macroparasite burden model (Anderson–May)", engine="E4",
    summary="A population of hosts and the parasites they carry. A host dies sooner the more "
            "parasites it carries, and the parasites in it die with it. Because the heavily "
            "infected hosts die first, what happens depends on how unevenly the parasites are "
            "spread over the hosts. If they are spread at random the two populations cycle "
            "forever; if they are clumped in a few hosts, as is usual in nature, the parasite "
            "holds the host population at a stable level.",
    rule=OdeRule(system="macroparasite", variables=("H", "P")),
    params=(
        ParamSpec(name="form", symbol="model", kind="choice", choices=("linear", "quadratic", "crowding"),
                  meaning="form of the equations: 'linear', a host's extra death rate is "
                          "proportional to its number of parasites (the source's Basic model and "
                          "model A); 'quadratic', it is proportional to the square of that number "
                          "(model B); 'crowding', as linear, and the death rate of a parasite "
                          "grows with the number of parasites in its host (model C)",
                  default="linear", default_origin="source",
                  default_reason="model A, the model of Fig. 4"),
        ParamSpec(name="distribution", symbol="p(i)", kind="choice",
                  choices=("negative-binomial", "poisson", "positive-binomial"),
                  meaning="distribution of the parasites among the hosts: clumped in few hosts "
                          "(negative binomial), independently at random (Poisson) or more evenly "
                          "than at random (positive binomial)",
                  default="negative-binomial", default_origin="source",
                  default_reason="model A, the model of Fig. 4; the Poisson distribution with the "
                                 "linear form is the Basic model of Fig. 2"),
        ParamSpec(name="clumping", symbol="k", meaning="parameter of the distribution. Negative "
                  "binomial: k, smaller means more clumped. Positive binomial: k′, the largest "
                  "number of parasites in a host, smaller means more even. Not used for Poisson",
                  lower=0.0, default=2.0, default_origin="source",
                  default_reason="caption of Fig. 4: k = 2.0"),
        ParamSpec(name="host_birth", symbol="a", meaning="birth rate of a host", unit="1/time",
                  lower=0.0, default=3.0, default_origin="source", default_reason=_FIG4),
        ParamSpec(name="host_death", symbol="b", meaning="death rate of a host from causes other "
                  "than the parasite", unit="1/time", lower=0.0, default=1.0,
                  default_origin="source", default_reason=_FIG4),
        ParamSpec(name="pathogenicity", symbol="α", meaning="extra death rate of a host per "
                  "parasite it carries (quadratic form: per squared number of parasites)",
                  unit="1/time", lower=0.0, default=0.5, default_origin="source",
                  default_reason="caption of Fig. 4 (model A); the same value in the captions of "
                                 "Figs. 2 and 10"),
        ParamSpec(name="parasite_birth", symbol="λ", meaning="rate at which a parasite produces "
                  "transmission stages (eggs, spores, cysts) that leave the host",
                  unit="1/time", lower=0.0, default=6.0, default_origin="source", default_reason=_FIG4),
        ParamSpec(name="parasite_death", symbol="μ", meaning="death rate of a parasite inside a "
                  "living host (crowding form: per parasite in the same host)", unit="1/time",
                  lower=0.0, default=0.1, default_origin="source",
                  default_reason="caption of Fig. 4 (model A); the same value in the captions of "
                                 "Figs. 2, 5, 7 and 10"),
        ParamSpec(name="transmission", symbol="H0", meaning="number of hosts at which half of the "
                  "transmission stages reach a host; a larger value means less efficient "
                  "transmission", lower=0.0, default=10.0, default_origin="source",
                  default_reason=_FIG4),
        ParamSpec(name="hosts_0", symbol="H(0)", meaning="number of hosts at the start", lower=0.0,
                  default=100.0, default_origin="chosen",
                  default_reason="the source prints no starting values; about where the host curve "
                                 "of its Fig. 4 begins (read off by eye, not measured)"),
        ParamSpec(name="parasites_0", symbol="P(0)", meaning="number of parasites at the start",
                  lower=0.0, default=200.0, default_origin="chosen",
                  default_reason="the source prints no starting values; about where the parasite "
                                 "curve of its Fig. 4 begins (read off by eye, not measured)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.2307/3933",
        implemented_from="R. M. Anderson, R. M. May, 'Regulation and stability of host-parasite "
                         "population interactions: I. Regulatory processes', Journal of Animal "
                         "Ecology 47, 219–247 (1978); the published article, as the scan of the "
                         "journal pages on the publisher's own site",
        url="https://www.blackwellpublishing.com/pdf/47-1-pp-219-247.pdf",
        read="full",
        locations="Table 1 (parameters); Eqs. 1–6 (the terms), Eqs. 7–9 (Basic model), Eqs. 10–12 "
                  "(its equilibrium), Fig. 2; Eq. 13 (model A), Eqs. 14–17, Figs. 4 and 5; Eqs. "
                  "18–19 (model B); Eqs. 20–21 (model C); Appendix 1 (moments of the three "
                  "distributions, Eqs. 1.4a, 1.5, 1.9, 1.10, 1.14a, 1.15); Appendix 2 (Eq. 2.1, "
                  "the conserved potential of the Basic model); Appendix 3 (Eqs. 3.1–3.30: "
                  "equilibria, eigenvalue equation and potential of all models)",
        notes="The whole article was read (text and appendices; the formulas from page images, "
              "because the text layer of the scan is OCR and loses the Greek letters; the "
              "figures were not measured and the reference list was not read). All three models "
              "and all three distributions of the source are implemented. The source defines "
              "them for a mixed population without a network; the registry lists a static "
              "network. What the source defines is implemented; no network version was invented. "
              "The registry describes a model that tracks the number of parasites in each host; "
              "the source follows only the totals H and P and assumes the distribution. Misprints "
              "found: Eqs. 15–16 of the main text print the host birth rate a where the "
              "derivation from Eqs. 7 and 13 and the source's own Appendix 3 give the death rate "
              "b (with the printed form the parameters of Fig. 4 would allow no equilibrium); Eq. "
              "14 prints H*/P* for P*/H*; the appendix prints the rate of change of ln V as that "
              "of V. Not implemented: density-dependent parasite fecundity (mentioned without "
              "equations) and the models D to F of the companion paper. See REGISTRY_ISSUES "
              "23.E.3.",
    ),
    analytic=("macroparasite_moment_factors", "macroparasite_coefficients", "macroparasite_threshold",
              "macroparasite_threshold_as_printed", "macroparasite_equilibrium",
              "macroparasite_log_potential", "macroparasite_damping"),
    verification=(
        _PARA + "test_basic_model_conserves_the_potential_of_appendix_2",
        _PARA + "test_basic_model_equilibrium_of_eqs_10_and_11",
        _PARA + "test_model_a_settles_at_the_equilibrium_of_fig_4",
        _PARA + "test_eq_16_as_printed_contradicts_fig_4",
        _PARA + "test_potential_of_appendix_3_falls_or_rises_as_stated",
        _PARA + "test_equilibria_are_fixed_points_of_an_independent_right_hand_side",
        _PARA + "test_eigenvalue_equation_against_a_numerical_jacobian",
        _PARA + "test_model_b_is_stable_where_the_basic_model_cycles",
        _PARA + "test_underdispersed_parasites_stability_conditions",
        _PARA + "test_unregulated_hosts_grow_and_the_mean_burden_falls",
        _PARA + "test_moment_factors_against_the_distributions",
        _PARA + "test_run_against_an_independent_integration_in_h_and_p",
    ),
    notes="Runs without a network and without randomness: every realisation is the same. A run "
          "needs a time limit, in the unit of time of the rates. Hosts that the parasite does not "
          "regulate grow exponentially; the run then ends early, with the reason size-limit, when "
          "they reach 10^12. The source's Fig. 2 is form = 'linear', distribution = 'poisson'; "
          "its Fig. 4 is the default.",
)

ECOLOGY2_SPECS = (PATCH_OCCUPANCY, MACROPARASITE)

BLOCKED_ECOLOGY2: dict[str, str] = {
    "PM-251": "MacArthur consumer-resource: the source (MacArthur, 'Species packing and competitive "
              "equilibrium for many species', Theoretical Population Biology 1, 1-11 (1970)) could "
              "not be read. The publisher's page serves the article to subscribers only (its PDF "
              "address answered HTTP 403); OpenAlex, Unpaywall and Semantic Scholar list no open "
              "copy, and four web searches found none on an author's or a university's page. A "
              "copy on a document-sharing site was not fetched because its robots.txt disallows "
              "automated agents. The open 1969 note by the same author ('Species packing, and what "
              "competition minimizes', PNAS, 1969) is a different paper, which is a substitute. "
              "Nothing was built; see REGISTRY_ISSUES 23.E.2.",
}
