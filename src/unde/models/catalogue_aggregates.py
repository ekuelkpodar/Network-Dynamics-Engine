"""Spec of the Yule–Simon process (PM-259, engine E6), and the reasons why two
other models of the same work package are not implemented (PM-244 and PM-285).

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, ProportionalGrowthRule, SourceRef

_T = "tests/verification/test_e6_proportional_growth.py::"

YULE_SIMON = ModelSpec(
    id="PM-259", name="Yule–Simon process", engine="E6",
    summary="A collection grows one unit at a time, and every unit belongs to a class: a text "
            "grows word by word, each word being one of the distinct words used so far or a new "
            "one. With a fixed probability the next unit starts a new class; otherwise it joins "
            "an existing class, chosen in proportion to the units that class already holds. Most "
            "classes then stay small and a few become very large: the number of classes of a "
            "given size falls off as a power of that size.",
    rule=ProportionalGrowthRule(entry="alpha"),
    params=(
        ParamSpec(name="alpha", symbol="α", source_symbol="α", lower=0.0, upper=1.0,
                  meaning="probability that the next unit starts a new class (the source's rate "
                          "at which new words are introduced); above 0 and below 1",
                  default=0.1, default_origin="chosen",
                  default_reason="the source names no single value. 0.1 is one of the values "
                                 "tabulated in its Table 1 (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9), the "
                                 "one nearest its two estimates for counts of words in prose "
                                 "(Table 2: 0.115 and 0.136)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1093/biomet/42.3-4.425",
        implemented_from="Simon, 'On a class of skew distribution functions', Biometrika 42(3/4), "
                         "425-440 (1955): the published article, read as the scan of the journal "
                         "pages (JSTOR copy) kept on a course page of Stanford University",
        url="https://snap.stanford.edu/class/cs224w-readings/Simon55Skewdistribution.pdf", read="full",
        locations="Sec. II: assumptions I, I' and II (p. 427); the equations for the expected "
                  "counts, Eqs. 2.1-2.4, and K(k) = (1 - α)/k, Eqs. 2.5-2.7; the steady state, "
                  "Eqs. 2.8-2.13, with ρ = 1/(1 - α), Eq. 2.12; f*(1) = n_k/(2 - α), Eq. 2.21; "
                  "Table 1. Sec. I: the limiting distribution A B(i, ρ + 1), Eqs. 1.2-1.6",
        notes="Read in full (16 pages: text, equations, Tables 1 to 3, references); the pages "
              "with Eqs. 2.3 to 2.12 and with Table 1 were also read as images, because the text "
              "layer of the scan garbles some formulae. The publisher's page refused a plain "
              "request (HTTP 403 at academic.oup.com); source_access.json lists no open copy. "
              "What is implemented: the process of Sec. II with a constant α, under the source's "
              "assumption I' (the probability that a particular class recurs is proportional to "
              "the number of its previous occurrences). The source derives its results from the "
              "weaker assumption I (only the total probability of all classes of one size is "
              "fixed), which does not say which class of a size recurs; I' is the one case of I "
              "that the source states completely, and it is the one it identifies with Yule's "
              "process (Sec. IV E). The source analyses a steady state and names no starting "
              "state; a run here starts from the first unit, which is necessarily new and alone "
              "in its class (k = 1, f(1, 1) = 1). "
              "Not implemented: a rate of new classes that changes with k (cases I and II of "
              "Sec. II), the process of Sec. III in which classes are also dropped (assumption "
              "III), its generalisation Eq. 3.7, and the mixture of association and imitation of "
              "Sec. IV A (Eq. 4.2). "
              "The registry files the model under engine E6 (branching in generations) with a "
              "static network; the source has no network, and the process is not a branching "
              "process in generations: it runs here as a rule of its own under E6, without a "
              "network. The registry's mechanism ('new items arrive at a steady rate; otherwise "
              "an existing item gains in proportion to its size') agrees with the source. "
              "Printed values: Table 1 is reproduced by Eqs. 2.11, 2.12 and 2.21 except one "
              "entry (f*(1)/n_k at α = 0.1 is printed 0.527; the formula gives 0.5263). The "
              "'estimate' columns of Tables 2 and 3 for classes of size 2 and 3 are not "
              "reproduced by the same formulae with the printed α; see REGISTRY_ISSUES 23.C.3.",
    ),
    analytic=("yule_simon_rho", "yule_simon_shares", "yule_simon_expected_counts"),
    verification=(
        _T + "test_every_history_of_six_units_has_its_exact_probability",
        _T + "test_expected_counts_agree_with_the_enumeration",
        _T + "test_steady_state_shares_reproduce_table_1",
        _T + "test_steady_state_is_the_beta_function_of_the_source",
        _T + "test_long_runs_reach_the_shares_of_table_1[0.1]",
        _T + "test_long_runs_reach_the_shares_of_table_1[0.5]",
        _T + "test_long_runs_reach_the_shares_of_table_1[0.9]",
    ),
    notes="No network. One step adds one unit; the run starts with one unit in one class and has "
          "no natural end: it stops at the step limit (100,000 steps unless another is given), or "
          "at 10 million units with the reason size-limit. No time limit is needed; if one is "
          "given it is a limit on the number of units. 'units' is the size of the collection (the "
          "source's k), 'classes' the number of classes (n_k), classes_per_unit their ratio "
          "(close to α), share_size_1, share_size_2 and share_size_3 the fractions of the classes "
          "that hold exactly 1, 2 and 3 units (f(i)/n_k), and largest_class the size of the "
          "largest class. A single run also returns the size of every class (class_size, in the "
          "order in which the classes appeared). The recorded series is exact at every point it "
          "holds, but long runs keep only every 2nd, 4th, ... step, so that it never holds more "
          "than about 8,000 points. The source's other readings of the same process: units are "
          "papers and classes authors; units are inhabitants and classes cities; units are "
          "dollars of income and classes persons; units are species and classes genera.",
)

AGGREGATES_SPECS = (YULE_SIMON,)

BLOCKED_AGGREGATES: dict[str, str] = {
    "PM-244": "Diffusion-limited aggregation: the registry's source (Witten and Sander, "
              "'Diffusion-limited aggregation, a kinetic critical phenomenon', Phys. Rev. Lett. 47, "
              "1400-1403 (1981)) could not be read. The publisher's page refused a plain request "
              "(HTTP 403 at link.aps.org; HTTP 401 at harvest.aps.org); OpenAlex, Unpaywall, "
              "Semantic Scholar and CORE list no open copy; the paper predates arXiv. A web search "
              "named one copy on a page of a research institute (ifisc.uib-csic.es), which "
              "answered HTTP 404; the record at cds.cern.ch answered with an automated-access "
              "check and was left alone. Four web searches found no other copy on an author's or "
              "institution's page. The open texts found (Sander's 2000 article in Contemporary "
              "Physics, the authors' 1993 'Citation Classic' note, encyclopaedia pages) are "
              "different texts, so substitutes. Nothing was implemented; see REGISTRY_ISSUES "
              "23.C.1.",
    "PM-285": "Diffusion-limited annihilation: the registry's source (Toussaint and Wilczek, "
              "'Particle-antiparticle annihilation in diffusive motion', J. Chem. Phys. 78, "
              "2642-2647 (1983)) could not be read. The publisher's page refused a plain request "
              "(HTTP 403 at pubs.aip.org); OpenAlex, Unpaywall and Semantic Scholar list no open "
              "copy. The authors' preprint (NSF-ITP-82-117, October 1982) has a record at "
              "inspirehep.net without a file; the scanned-preprint library at KEK rejected a "
              "plain request, and the second author's publication page (frankwilczek.mit.edu) "
              "could not be reached from here. Four web searches found no copy on an author's or "
              "institution's page. The open texts found (later papers on arXiv that restate the "
              "model and its decay law) are different texts, so substitutes. Nothing was "
              "implemented; see REGISTRY_ISSUES 23.C.2.",
}
