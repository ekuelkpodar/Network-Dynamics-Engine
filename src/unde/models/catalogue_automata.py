"""Specification of elementary cellular automata (PM-180, engine E1), and the
reasons why the Domany-Kinzel automaton (PM-232) and the Manna sandpile
(PM-182) are blocked.  Added to :data:`unde.models.catalogue.SPECS` and
``BLOCKED``.
"""

from __future__ import annotations

from ..spec import ModelSpec, NeighbourhoodTableRule, ParamSpec, SourceRef

_T = "tests/verification/test_batch18_automata.py::"

ELEMENTARY_AUTOMATA = ModelSpec(
    id="PM-180", name="Elementary cellular automata", engine="E1",
    summary="A line of sites, each holding 0 or 1. At every time step all sites change at once: "
            "the new value of a site is read from a fixed table with one entry for each of the "
            "eight possible values of the site and its two neighbours. The table is given by a "
            "rule number from 0 to 255. Some rules freeze or repeat at once, others (18, 22, 90, "
            "126, 150, ...) draw self-similar triangles from a single site, and some of them "
            "settle at a density that does not depend on the density they were started with.",
    rule=NeighbourhoodTableRule(rule_number="rule_number", density="density"),
    params=(
        ParamSpec(name="rule_number", symbol="R", source_symbol="rule number (decimal equivalent "
                                                                "of the eight-digit binary number)",
                  meaning="the table of the automaton as a whole number from 0 to 255: its eight "
                          "binary digits are the new values for the neighbourhoods 111, 110, 101, "
                          "100, 011, 010, 001, 000 (left neighbour, site, right neighbour)",
                  lower=0.0, upper=255.0, default=90.0, default_origin="source",
                  default_reason="rule 90 (binary 01011010, the 'modulo-two' rule) is the rule the "
                                 "source uses to define the model: Fig. 1, Fig. 2 and Eq. (2.1)"),
        ParamSpec(name="density", symbol="p", source_symbol="p (also ρ0)",
                  meaning="used when the start is drawn at random: the probability that a site "
                          "starts with value 1, independently for each site (the 'disordered' "
                          "configuration of the source); not used when the starting sites are "
                          "listed",
                  lower=0.0, upper=1.0, default=0.5, default_origin="source",
                  default_reason="Fig. 8 and p. 607: 'the value of each site chosen independently, "
                                 "with equal probabilities for values 0 and 1'; Fig. 10 also shows "
                                 "p = 0.25 and 0.75, Fig. 12 uses 0.2"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.55.601",
        implemented_from="Wolfram, 'Statistical mechanics of cellular automata', Reviews of Modern "
                         "Physics 55(3), 601-644 (1983); read as the scan of the published article "
                         "on the author's own site",
        url="https://www.stephenwolfram.com/publications/academic/statistical-mechanics-cellular-automata.pdf",
        read="sections",
        locations="Sec. II (pp. 602-607): the definition (sites with values 0 or 1 on a line, "
                  "neighbourhood of three, all sites updated at once), Fig. 1 (the table of rule "
                  "90 and the rule number), Fig. 2 (one step of rule 90), Eq. (2.1), 'legal' "
                  "rules, additive superposition Eq. (2.2), Fig. 3 (growth from a single site), "
                  "Fig. 4 (Pascal's triangle modulo two), rule 150 as (x^2 + x + 1)^n modulo two, "
                  "periodic and null boundary conditions (p. 607, Fig. 9); Sec. III "
                  "(pp. 607-615): disordered configurations, Eq. (3.1), Eq. (3.2), Eq. (3.3), "
                  "Fig. 12, the limiting densities of rules 18, 22, 122, 126, 146 and 182, and "
                  "of the simple rules 4, 204, 250 and 254; Sec. IV (pp. 621-623): finite "
                  "automata, Hamming distance, reachable configurations, Fig. 21",
        notes="Read: pp. 601-608 and 611-615 and 621-623 (Sec. I, Sec. II, the first half of "
              "Sec. III, the first three pages of Sec. IV). Not read: the rest of Sec. III "
              "(triangle and sequence statistics, pp. 616-620), the rest of Sec. IV (entropies, "
              "cycles, computation theory), Sec. V (more values per site, larger neighbourhoods, "
              "two dimensions) and Sec. VI. The scan has no text layer and was read page by page "
              "as images. Implemented: all 256 rules with two values and a neighbourhood of "
              "three, 'legal' or not (the source shows illegal rules in Fig. 7), on a ring or on "
              "an open chain. Not implemented: the extensions of Sec. V, which were not read. "
              "The registry claims static graphs in general; the source defines the model on a "
              "line only, where left and right exist, and the model is restricted to a ring or "
              "an open chain. Compared with the source and asserted in tests: Fig. 1, Fig. 2, "
              "Eq. (3.1) (exact), Eq. (3.2) and Fig. 4 (exact), rule 150 (exact), Eq. (3.3) "
              "(statistical), the limiting densities 1/4 of rule 18 and 3/4 of rule 182 "
              "(statistical), 0.35 ± 0.02 of rule 22 (measured 0.351), about 1/16 for rule 36, "
              "1/2 for rule 50, the reachable fractions 1/2 and 1/4 of rule 90 (exact), the "
              "Hamming distance 2^#1(t) of rule 90 (exact). Did not reproduce and not "
              "asserted: the limiting density 1/4 stated for rules 122 and 126 (measured 0.50 "
              "from starting densities 0.1, 0.5 and 0.9); the probability '≃ 0.13' of the null "
              "configuration in Fig. 21 (exact value 124/1024 = 0.121). Statements of the "
              "source that do not agree with its own tables: the Boolean forms printed for "
              "rules 18 and 22 (p. 603), the density ρ0²(1 − ρ0) for rule 4 (p. 613; the table "
              "gives ρ0(1 − ρ0)², asserted exactly), the wording on the configurations rule 4 "
              "reaches (p. 623). All in REGISTRY_ISSUES 21.B.1. The rule numbers and tables, "
              "which are unambiguous, were followed.",
    ),
    analytic=("automaton_table", "automaton_is_legal", "automaton_is_additive",
              "automaton_density_after_one_step", "automaton_rule90_ones", "automaton_rule90_density"),
    verification=(
        _T + "test_rule_90_table_is_fig_1",
        _T + "test_one_step_of_rule_90_is_fig_2",
        _T + "test_every_rule_against_an_independent_evaluation",
        _T + "test_rule_90_from_a_single_site_is_pascals_triangle_modulo_two",
        _T + "test_rule_150_from_a_single_site_is_the_trinomial_modulo_two",
        _T + "test_density_after_one_step_is_eq_3_1_for_every_rule",
        _T + "test_rule_90_density_follows_eq_3_3",
        _T + "test_limiting_densities_of_rules_18_182_and_22",
        _T + "test_reachable_configurations_of_section_iv",
        _T + "test_null_configuration_of_fig_21",
        _T + "test_hamming_distance_of_rule_90",
        _T + "test_simple_rules_and_the_formula_for_rule_4",
        _T + "test_legal_and_additive_rules",
        _T + "test_boundaries_start_and_refusals",
    ),
    notes="Runs on a line of sites: ring(n) (first and last site joined; the source's periodic "
          "boundary) or path(n) (open ends; the sites beyond the ends are held at 0, the source's "
          "null boundary). Node i - 1 is the left neighbour of node i. Start: either listed "
          "sites with value 1 (one site for the pictures of the source's Fig. 3), or 'random', "
          "where every site is 1 with probability 'density' independently; the number of "
          "starting nodes of the general interface is not used. One step is one time step. A "
          "run ends at the first step that leaves every site unchanged ('absorbed'); most rules "
          "never do that and the run stops at the step limit, 1000 time steps unless another "
          "limit is given. No time limit is needed. Series: 'density' (share of sites with value "
          "1) and 'sites changed' in the last step. The scalar 'mean_density' is the average of "
          "the density over all configurations from the start to the end of the run. The "
          "configurations of the first steps are returned as the event table 'history' (one row "
          "per time step, at most 4 million values in all).",
)

AUTOMATA_SPECS = (ELEMENTARY_AUTOMATA,)

BLOCKED_AUTOMATA: dict[str, str] = {
    "PM-232": "Domany–Kinzel automaton: the registry's source is Domany, Kinzel, 'Equivalence of "
              "Cellular Automata to Ising Models and Directed Percolation', Physical Review "
              "Letters 53(4), 311-314 (1984), doi 10.1103/PhysRevLett.53.311. No copy could be "
              "read. The source-access list, OpenAlex, Unpaywall and Semantic Scholar give the "
              "letter as closed with no repository file; it has no arXiv version (1984); the "
              "publisher's address answers 403. A web search named one copy, on a teaching "
              "platform of the University of Florence; that address answers 404 to a plain "
              "request, and it is neither an author's copy nor a repository. What is openly "
              "available is other papers that restate the automaton (later papers on its phase "
              "diagram, and the review that is the source of PM-075, which prints its update rule): different papers, not approved "
              "as sources. Nothing was implemented; see REGISTRY_ISSUES 21.B.2.",
    "PM-182": "Manna sandpile: the registry's source is Manna, 'Two-state model of "
              "self-organized criticality', Journal of Physics A 24(7), L363-L369 (1991), doi "
              "10.1088/0305-4470/24/7/009. No copy could be read. The source-access list, "
              "OpenAlex, Unpaywall and Semantic Scholar give the letter as closed with no "
              "repository file; it has no arXiv version (1991); the publisher's address answers "
              "403. The author's own publication list names the letter without a file. What is "
              "openly available is other papers that restate the model (the author's 1999 review, "
              "arXiv cond-mat/9908316, and papers by others): different papers, not approved as "
              "sources. Nothing was implemented; see REGISTRY_ISSUES 21.B.3.",
}
