"""Spec of two morphogens that react in cells and diffuse between them
(PM-032, engine E4), and the reasons why two other models of the same work
package are not implemented (PM-060 and PM-186).

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_T = "tests/verification/test_e4_morphogens.py::"
_P64 = "Sec. 10, p. 64 ('a = -2, b = -1.5625, c = 2, d = 1.500', found at X = Y = 1, i.e. h = k = 1)"
_VI = ("Sec. 10 (vi), p. 63 ('allowed to increase at the rate of 2^-7 s.u. from the value -1/4 to "
       "+1/16 ... then allowed to decrease at the same rate to zero and then remained there')")

MORPHOGENS = ModelSpec(
    id="PM-032", name="Turing reaction–diffusion (two morphogens)", engine="E4",
    summary="Two chemical substances in every cell of a tissue. They react with each other inside a "
            "cell and leak to neighbouring cells, one faster than the other. A tissue in which every "
            "cell starts almost alike can then lose its uniformity by itself: a pattern of cells rich "
            "and poor in each substance grows out of tiny differences and settles, with a spacing "
            "set by the chemistry rather than by the starting differences.",
    rule=OdeRule(system="morphogens", variables=("X", "Y")),
    params=(
        ParamSpec(name="reactions", symbol="f, g", kind="choice",
                  choices=("example-1", "example-2", "linear"),
                  meaning="the reaction system: the first or the second numerical example of the "
                          "source's Sec. 10, or reaction rates that are linear in the concentrations "
                          "(its Eq. 6.2)", default="example-1", default_origin="source",
                  default_reason="Sec. 10: the example treated in detail, whose results are Table 1 "
                                 "and Fig. 3"),
        ParamSpec(name="mu", symbol="μ", meaning="cell-to-cell diffusion constant of X: the rate at "
                  "which X passes between two neighbouring cells per unit difference of concentration",
                  unit="1/time", lower=0.0, default=0.5, default_origin="source",
                  default_reason="Sec. 10, p. 62 ('In the special units μ = 1/2, ν = 1/4')"),
        ParamSpec(name="nu", symbol="ν", meaning="cell-to-cell diffusion constant of Y",
                  unit="1/time", lower=0.0, default=0.25, default_origin="source",
                  default_reason="Sec. 10, p. 62 ('In the special units μ = 1/2, ν = 1/4')"),
        ParamSpec(name="gamma", symbol="γ", meaning="example-1 only: the amount of the catalyst C, as "
                  "its excess over the amount at which the uniform state is on the edge of "
                  "stability; the value held for good (after the ramp, if there is one)",
                  lower=-1.0, default=0.0, default_origin="source", default_reason=_VI),
        ParamSpec(name="gamma_start", symbol="", meaning="example-1 only: value of γ at time 0, from "
                  "which it rises (ignored when gamma_rate is 0)", lower=-1.0, default=-0.25,
                  default_origin="source", default_reason=_VI),
        ParamSpec(name="gamma_peak", symbol="", meaning="example-1 only: value of γ at which the rise "
                  "ends and the fall to gamma begins (ignored when gamma_rate is 0)", lower=-1.0,
                  default=0.0625, default_origin="source", default_reason=_VI),
        ParamSpec(name="gamma_rate", symbol="", meaning="example-1 only: rate at which γ rises and "
                  "then falls; 0 holds γ at gamma from the start", unit="1/time", lower=0.0,
                  default=0.0078125, default_origin="source", default_reason=_VI),
        ParamSpec(name="beta", symbol="β", meaning="example-2 only: sixteen times the constant rate "
                  "at which Y is destroyed (below 16)", default=12.0, default_origin="source",
                  default_reason="Sec. 10, p. 65 ('a ring of six cells with β = 12', Table 2)"),
        ParamSpec(name="a", symbol="a", meaning="linear only: marginal reaction rate, the change of "
                  "the production of X per unit of X", unit="1/time", default=-2.0,
                  default_origin="source", default_reason=_P64),
        ParamSpec(name="b", symbol="b", meaning="linear only: change of the production of X per unit "
                  "of Y", unit="1/time", default=-1.5625, default_origin="source", default_reason=_P64),
        ParamSpec(name="c", symbol="c", meaning="linear only: change of the production of Y per unit "
                  "of X", unit="1/time", default=2.0, default_origin="source", default_reason=_P64),
        ParamSpec(name="d", symbol="d", meaning="linear only: change of the production of Y per unit "
                  "of Y", unit="1/time", default=1.5, default_origin="source", default_reason=_P64),
        ParamSpec(name="h", symbol="h", meaning="linear only: concentration of X in the uniform "
                  "state, where the reactions balance", lower=0.0, default=1.0,
                  default_origin="source", default_reason=_P64),
        ParamSpec(name="k", symbol="k", meaning="linear only: concentration of Y in the uniform state",
                  lower=0.0, default=1.0, default_origin="source", default_reason=_P64),
        ParamSpec(name="disturbance", symbol="", meaning="largest amount by which each concentration "
                  "is displaced from the uniform state at the start (independent, uniform between "
                  "minus and plus this amount)", lower=0.0, default=0.05, default_origin="chosen",
                  default_reason="the source disturbs the cells all the time with molecular noise "
                                 "(Sec. 10 (v)) and does not state how that was computed; this model "
                                 "displaces the cells once, at the start (the assumption of Sec. 6), "
                                 "and a single displacement must be larger than the noise to bring "
                                 "out the pattern during the source's ramp of γ: on a ring of 20 "
                                 "cells none of 100 starts with 0.004 ended patterned, 72 of 100 "
                                 "with 0.02 and all 100 with 0.05 (99 with three lobes, one with "
                                 "four) and with 0.1 (95 and 5)"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1098/rstb.1952.0012",
        implemented_from="Turing, 'The chemical basis of morphogenesis', Philosophical Transactions "
                         "of the Royal Society of London B 237 (641), 37-72 (1952); the published "
                         "article, as the scan (JSTOR) on a course page of the Massachusetts Institute "
                         "of Technology",
        url="https://www.mit.edu/~kardar/research/seminars/EPB/Turing.pdf",
        read="full",
        locations="Sec. 3 (the cell model); Sec. 4 (two cells; the rule at concentration zero); "
                  "Sec. 6: Eqs. 6.1, 6.2, 6.8; Sec. 8: cases (a)-(f), Eq. 8.3, Fig. 1; Sec. 9: "
                  "Eqs. 9.1-9.4; Sec. 10: (i)-(vi), Tables 1 and 2, Fig. 3, the functions f and g "
                  "and the values on pp. 64-65",
        notes="Read in full (36 pages: the text layer of the scan, with every equation and table "
              "used checked against the page images). The source states the model for cells joined "
              "to neighbours (Sec. 3: only the amounts in a cell and its neighbours and the "
              "diffusion constant are needed) and works it out for two cells, a ring and a sphere; "
              "here the cells are the nodes of any undirected network and a ring is the network "
              "'ring'. The registry also lists multilayer networks and names Fisher-KPP fronts as "
              "the standard case; the source has neither, and neither is implemented. Not "
              "implemented from the source: its continuing molecular noise (Sec. 10 (v), given as "
              "root-mean-square sizes without the scheme of computation; the model is the "
              "deterministic Eq. 6.1 started from a displaced state, as Sec. 6 assumes), three "
              "morphogens (cases (e) and (f) of Sec. 8), the continuous ring (Sec. 7) and the sphere "
              "(Sec. 12). Misprints and results that do not reproduce, see docs/REGISTRY_ISSUES.md "
              "22.C.3 to 22.C.7. (1) The equations printed for the final equilibria on p. 64 have "
              "7Y^2 where the functions f and g printed below them, the marginal rates and Table 1 "
              "need 7X^2. (2) Table 1, three-lobed final pattern: the equilibrium of Eq. 6.1 reached "
              "from the printed values has the same six empty cells and differs from them by at "
              "most 0.044 (the printed pattern was recorded with the noise still acting). (3) "
              "Table 1, four-lobed equilibrium: the Y column (0, 0, 2.5, 2.5, 0 repeated) is "
              "reproduced exactly, the X column is not: the equations give 2.119, 2.056, 0.619, "
              "0.619, 2.056 where 1.747, 1.685, 1.445 (0.445 in the three repeats), 0.445, 1.685 "
              "are printed, and the printed X values do not balance the printed equations. (4) "
              "Second example, p. 65: the instability condition is printed as 8/k + k/8 > "
              "sqrt(3) + 1/2, 'k does not lie between 4.98 and 12.8', with a wave-length of 4.86 "
              "cells at k = 4.98. Eq. 9.4b with the printed f and g gives 8/k + k/8 > 5/2, that is "
              "k below 4 or above 16, and Eq. 9.3 gives a wave-length of 2π = 6.28 cells at k = 4; "
              "the simulation agrees with these (the uniform state is stable at k = 4.5), and so "
              "does the source's own Table 2, a ring of six cells at k = 4. The upper end of case "
              "(d), printed 9.257, is 9.275. (5) Sec. 9, case (c): the instability condition "
              "printed, a + d > 0, is that of the uniform mode; the example of case (c) in Sec. 8 "
              "(ν = 0, d = I, a = I - 1) is unstable for I > 0, that is d > 0. Not checked: the "
              "incipient patterns of Table 1 and Fig. 3 (they depend on the noise), the "
              "'slow cooking' column, the statistics of Sec. 9 (2)-(3) and Fig. 2.",
    ),
    analytic=("turing_reaction_rates", "turing_homogeneous_state", "turing_marginal_rates",
              "turing_growth_rates", "turing_ring_rates", "turing_chemical_wave", "turing_case",
              "turing_gamma"),
    verification=(
        _T + "test_two_cells_of_section_4_drift_apart_exponentially",
        _T + "test_values_printed_on_page_64",
        _T + "test_equation_8_3_and_figure_1[0.0]",
        _T + "test_equation_8_3_and_figure_1[0.3]",
        _T + "test_equation_8_3_and_figure_1[-0.2]",
        _T + "test_case_agrees_with_the_conditions_printed_in_section_9",
        _T + "test_second_example_conditions_of_page_65",
        _T + "test_against_an_independent_integration_on_a_grid_of_cells[example-1]",
        _T + "test_against_an_independent_integration_on_a_grid_of_cells[example-2]",
        _T + "test_one_wave_on_the_ring_grows_at_the_rate_of_eq_6_8[3-0.0-example-1]",
        _T + "test_one_wave_on_the_ring_grows_at_the_rate_of_eq_6_8[3-0.1-linear]",
        _T + "test_one_wave_on_the_ring_grows_at_the_rate_of_eq_6_8[4-0.1-linear]",
        _T + "test_one_wave_on_the_ring_grows_at_the_rate_of_eq_6_8[7-0.05-linear]",
        _T + "test_one_wave_on_the_ring_grows_at_the_rate_of_eq_6_8[0--0.1-linear]",
        _T + "test_table_2_is_an_equilibrium_of_the_second_example",
        _T + "test_three_lobed_final_pattern_of_table_1",
        _T + "test_four_lobed_equilibrium_of_table_1",
        _T + "test_default_run_breaks_the_uniform_ring_into_lobes[0]",
        _T + "test_default_run_breaks_the_uniform_ring_into_lobes[1]",
        _T + "test_default_run_breaks_the_uniform_ring_into_lobes[2]",
        _T + "test_default_run_breaks_the_uniform_ring_into_lobes[3]",
        _T + "test_default_run_breaks_the_uniform_ring_into_lobes[4]",
        _T + "test_default_run_breaks_the_uniform_ring_into_lobes[5]",
        _T + "test_uniform_state_of_the_second_example_is_stable_above_k_4",
        _T + "test_fastest_wave_of_the_linear_theory_appears_first",
    ),
    notes="A run needs an end time. The cells are the nodes of the network; for the source's ring of "
          "cells use the network 'ring' (20 cells in its first example, 6 in its second). Time is in "
          "the source's special units of 1000 seconds and concentrations in its special units. "
          "With the defaults the run repeats the source's first example without its noise: γ rises "
          "from -1/4 to 1/16 over 40 time units, falls to 0 in 8 more and stays; the pattern needs "
          "about 400 time units to settle. The ring of 20 cells has several stable patterns at "
          "γ = 0 besides the uniform state: three lobes of 5, 4 and 5 cells rich in Y (the final "
          "pattern of the source's Table 1), other three-lobed arrangements, and four lobes of 2 "
          "cells; which one is reached depends on the starting displacements. Settings of the source: its second example has "
          "reactions = 'example-2', mu = 0.25, nu = 0.0625, beta = 12 on a ring of 6 cells (the "
          "uniform state is then exactly on the edge of stability; raise beta a little, or start "
          "from Table 2); the two cells of its Sec. 4 are reactions = 'linear' with a = 5, b = -6, "
          "c = 6, d = -7, h = k = 1, mu = 0.5, nu = 4.5 on a network of two linked nodes. The linear "
          "system has nothing to stop the growth except the rule that a concentration cannot fall "
          "below zero; a run in which a concentration exceeds 1e9 ends there with the reason "
          "size-limit, as does a run that needs more than 2e9 cell updates. Only the starting "
          "displacements are random. mean_X and mean_Y are averages over the cells, spread_X and "
          "spread_Y the difference between the richest and the poorest cell (zero in a uniform "
          "tissue), empty_cells the number of cells without any Y, max_rate the fastest change of "
          "any concentration (zero at equilibrium) and gamma the current γ. A single run also "
          "returns X and Y of every cell at the end. Initial values, if given, are the X of every "
          "cell followed by the Y of every cell. An edge weight multiplies both diffusion constants "
          "on that edge.",
)

LATTICES_SPECS = (MORPHOGENS,)

BLOCKED_LATTICES: dict[str, str] = {
    "PM-060": "Coupled map lattice: the registry's source (Kaneko, 'Period-doubling of kink-antikink "
              "patterns, quasiperiodicity in antiferro-like structures and spatial intermittency in "
              "coupled logistic lattice', Prog. Theor. Phys. 72, 480-486 (1984)) could not be read. "
              "The publisher's pages refused automated access (HTTP 403 at academic.oup.com, for the "
              "article and for the PDF address that Semantic Scholar lists as free to read); "
              "OpenAlex, Unpaywall and CORE list no other copy, the author's laboratory site did "
              "not answer, and searches found none on an author's or institution's page. The one "
              "copy found, on typeset.io, was not fetched: that site's robots.txt disallows "
              "automated agents. The open texts found (later papers on coupled map lattices on "
              "arXiv, the Scholarpedia article) are different texts; no substitute approved.",
    "PM-186": "Hindmarsh–Rose network: the registry's source (Hindmarsh and Rose, 'A model of "
              "neuronal bursting using three coupled first order differential equations', Proc. R. "
              "Soc. Lond. B 221, 87-102 (1984)) could not be read. The publisher's pages refused "
              "automated access (HTTP 403 at royalsocietypublishing.org, for the article and its "
              "PDF); OpenAlex, Unpaywall, Semantic Scholar and Europe PMC list no open copy, and "
              "searches found none on an author's or institution's page. The one copy found, on "
              "typeset.io, was not fetched: that site's robots.txt disallows automated agents. "
              "The open texts found (later papers that restate the equations, encyclopaedia "
              "articles, a code example) are different texts; no substitute approved.",
}
