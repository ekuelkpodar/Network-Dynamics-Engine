"""Spec of the random community of May (PM-161), a linear system of
differential equations run by engine E4, and the reasons why the
Rosenzweig–MacArthur predator–prey model (PM-202) and the allometric trophic
network (PM-203) are blocked.

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_MAY = "tests/verification/test_e4_random_community.py::"

RANDOM_COMMUNITY = ModelSpec(
    id="PM-161", name="Random community stability (May)", engine="E4",
    summary="Many species near an equilibrium of their populations. Each species alone returns to "
            "its equilibrium at the rate 1. Every link of the network is an effect of one species "
            "on another, with a strength drawn at random, equally likely positive or negative. "
            "The model follows the small disturbances of the populations. A large community is "
            "stable when the strength is below one over the square root of the number of species "
            "times the connectance, and unstable above it: the more species and links, the "
            "weaker the interactions must be. This is the linear model of the source; the source "
            "has no Lotka–Volterra equations.",
    rule=OdeRule(system="random-community", variables=("x",)),
    params=(
        ParamSpec(name="strength", symbol="α", meaning="interaction strength: the root mean square of "
                  "the effect of one species on another along a link, in units of the rate at which "
                  "a species alone returns to equilibrium", lower=0.0, default=0.5774,
                  default_origin="chosen",
                  default_reason="the source prints no value for its own ensemble; 0.5774 = 1/√3 is "
                                 "the value it quotes for Gardner and Ashby's computations "
                                 "(α² = 1/3, p. 414), which it compares its result with. With it a "
                                 "large community is at the edge of stability when the number of "
                                 "species times the connectance is 3"),
        ParamSpec(name="distribution", symbol="", meaning="distribution of the strength of a link, with "
                  "mean zero and mean square α²: normal; uniform between −α√3 and α√3; or two-point "
                  "(+α or −α with equal probability)", kind="choice",
                  choices=("normal", "uniform", "two-point"), default="normal", default_origin="chosen",
                  default_reason="the source says 'some statistical distribution' with mean value "
                                 "zero and a given mean square, and names none; its result does not "
                                 "depend on the choice for large communities"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/238413a0",
        implemented_from="R. M. May, 'Will a large complex system be stable?', Nature 238, 413–414 "
                         "(18 August 1972); the published letter, as a scan of the two journal pages "
                         "among the seminar papers of a faculty page of MIT (not the publisher's "
                         "page and not an author's copy)",
        url="https://www.mit.edu/~kardar/research/seminars/Populations/papers/May1972.pdf",
        read="full",
        locations="Eq. 1 (dx/dt = A x); the paragraph before Eq. 2 (diagonal elements −1; the other "
                  "elements equally likely positive or negative, from a distribution of mean zero "
                  "and given mean square); Eq. 2 (A = B − I); Eqs. 3–4 (stable for α < n^(−1/2), "
                  "unstable above, for connectance 1); the paragraph on the connectance C (an "
                  "element of B is drawn with probability C and is zero otherwise); Eqs. 5–6 "
                  "(α < (nC)^(−1/2) and above); Eq. 7 (α₁²C₁ ≈ α₂²C₂); the footnote on the "
                  "eigenvalues",
        notes="The whole letter was read, as the text layer of the scan and as page images (the "
              "equations were read from the images). The source defines a linear system for the "
              "disturbances near an equilibrium; that is what is implemented. The registry calls "
              "the row 'Generalized Lotka–Volterra community' with 'growth rates r, interaction "
              "matrix A': the source has no Lotka–Volterra equations and no growth rates (it says "
              "the populations 'may obey some quite nonlinear set of first-order differential "
              "equations' and studies their linearisation only), so none were invented. The "
              "network gives which elements of B are not zero: a link from k to j is an effect of "
              "species k on species j; on a directed random network in which every possible link "
              "is present with probability C this is the source's ensemble. The source writes "
              "that the distribution 'has mean value zero and mean square value α'; its Eqs. 3–7 "
              "and its sentence 'α²C plays the role previously played by α²' need the mean "
              "square to be α², which is what is implemented. The initial disturbances (standard "
              "normal numbers) are chosen here: the source studies eigenvalues and integrates "
              "nothing. Not implemented: the comparison with Gardner and Ashby's computations "
              "and the example of 12 species in three blocks, whose numbers the source takes "
              "from that other paper. See REGISTRY_ISSUES 21.E.1.",
    ),
    analytic=("may_critical_strength", "may_complexity", "may_equivalent_strength"),
    verification=(
        _MAY + "test_run_is_the_matrix_exponential_of_the_drawn_matrix",
        _MAY + "test_two_species_closed_form",
        _MAY + "test_no_links_every_disturbance_decays_at_rate_one",
        _MAY + "test_strengths_have_mean_zero_and_mean_square_alpha_squared",
        _MAY + "test_stability_changes_at_the_strength_of_eqs_5_and_6",
        _MAY + "test_late_growth_rate_of_a_run_is_the_leading_eigenvalue",
        _MAY + "test_equal_alpha_squared_c_gives_the_same_stability_as_in_eq_7",
        _MAY + "test_transition_does_not_depend_on_the_distribution",
    ),
    notes="Needs a network without weights; one species per node, at most 5000 species and "
          "2,000,000 interactions. A link from node k to node j makes species k affect species j; "
          "a link of an undirected network counts both ways, with two independent strengths. The "
          "source's ensemble is the directed random network ('directed_random'), whose mean "
          "degree divided by n − 1 is the connectance C. The strengths of the links and the "
          "initial disturbances are drawn afresh for every realisation. A run needs a time limit, "
          "in units of the time a species alone takes to return to equilibrium. The run reports "
          "the length of the vector of disturbances; an unstable community makes it grow without "
          "bound, and the run then ends early with the reason size-limit when the length reaches "
          "1,000,000,000,000. A run also ends with size-limit after 20,000 integrated pieces "
          "(about 100,000 divided by the largest rate of the community, in time units). The "
          "leading eigenvalue is reported for communities of up to 400 species.",
)

FOODWEBS_SPECS = (RANDOM_COMMUNITY,)

BLOCKED_FOODWEBS: dict[str, str] = {
    "PM-202": "Rosenzweig–MacArthur predator–prey: the registry's source (M. L. Rosenzweig, "
              "R. H. MacArthur, 'Graphical representation and stability conditions of "
              "predator-prey interactions', The American Naturalist 97, 209-223, 1963, doi "
              "10.1086/282272) could not be read. The publisher's page answered a plain request "
              "for the PDF with HTTP 403; JSTOR answered with an automated-access check, which was not worked around; OpenAlex, Unpaywall and "
              "Semantic Scholar list the paper as closed with no repository copy; searches found "
              "no author's or institutional copy. What a search offers instead (lecture notes on "
              "'the Rosenzweig-MacArthur model', later papers) are different texts. No substitute "
              "was used and nothing was implemented; see REGISTRY_ISSUES 21.E.2.",
    "PM-203": "Allometric trophic network: the registry's source (U. Brose, R. J. Williams, "
              "N. D. Martinez, 'Allometric scaling enhances stability in complex food webs', "
              "Ecology Letters 9, 1228-1236, 2006, doi 10.1111/j.1461-0248.2006.00978.x) could "
              "not be read. The publisher's page answered a plain request for the PDF with HTTP "
              "403; OpenAlex, Unpaywall and Semantic Scholar list the paper as closed with no "
              "repository copy (the record of TU Darmstadt has no file). The one copy a search "
              "found, on the wiki of the Santa Fe Institute, could not be fetched: the host reset "
              "every connection during the TLS handshake. No substitute was used and nothing was "
              "implemented; see REGISTRY_ISSUES 21.E.3.",
}
