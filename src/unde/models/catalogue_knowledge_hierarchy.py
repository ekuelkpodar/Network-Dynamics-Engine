"""Specification of the knowledge-based hierarchy of batch B15 (PM-559,
engine E9).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import KnowledgeHierarchyRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_knowledge_hierarchy.py::"
_R = wiring("lam", "cost", "helping", "layers", "problems", "worker_knowledge",
            "solver_knowledge")

KNOWLEDGE_HIERARCHY = ModelSpec(
    id="PM-559", name="Problem escalation in a knowledge hierarchy", engine="E9",
    summary="Production workers learn to solve the most common problems. A problem they "
            "cannot solve goes to a first layer of specialists, who know the next most common "
            "ones, then to a second layer, and so on, until someone knows the answer. Asking "
            "costs the person asked time, so each layer is smaller than the one below: the "
            "optimal organization is a pyramid, managed by exception.",
    rule=KnowledgeHierarchyRule(**_R),
    variants={"given_knowledge": KnowledgeHierarchyRule(**_R, knowledge="given")},
    substrates=("none",),
    params=(
        p("lam", "lambda", "parameter of the exponential density of problems "
          "(predictability)", 1.0, "one: the unit in which knowledge is measured",
          lower=1e-6, upper=1e6),
        p("cost", "c", "cost of learning a unit interval of problems", 0.1,
          "a tenth of the output of a solved problem, inside the interior case of "
          "footnote 8", lower=1e-9, upper=1e6),
        p("helping", "h", "time a problem solver spends on each problem she is asked", 0.5,
          "half a unit: one problem solver serves a few production workers", lower=1e-9,
          upper=1e6),
        p("layers", "L", "layers of problem solvers", 8.0,
          "eight: the optimum has unlimited layers (Section III.A); eight leave fewer than "
          "one problem in a billion unsolved", lower=0.0, upper=200.0),
        p("problems", "N", "problems drawn", 20_000.0, "twenty thousand", lower=1.0,
          upper=10_000_000.0),
        p("worker_knowledge", "z_w", "knowledge interval of production workers "
          "(given-knowledge variant)", 1.7, "about the optimum for the defaults",
          lower=0.0, upper=1e6),
        p("solver_knowledge", "z_s", "knowledge interval of each problem solver "
          "(given-knowledge variant)", 2.4, "about the optimum for the defaults",
          lower=1e-9, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1086/317671",
        implemented_from="L. Garicano, 'Hierarchies and the organization of knowledge in "
                         "production', J. Polit. Econ. 108 (2000) 874-904 (published "
                         "article, typeset.io copy)",
        url="https://doi.org/10.1086/317671",
        read="full",
        locations="Section II (model, equations (1)-(5), Propositions 1-4, Fig. 2), Section "
                  "III (exponential density, equations (6)-(15), Propositions 5-7, Fig. 3)",
        substitute=False,
        notes="Found the published article, so the SSRN working paper Ekue had approved was "
              "not needed. The paper's model is static: the escalation of single problems is "
              "simulated with the knowledge intervals and layer sizes of the optimum. Equation "
              "(15) as printed counts one layer more than 1 - F(z_w + L z_s) gives "
              "(REGISTRY_ISSUES 42). The overlapping-knowledge extension of Section IV is not "
              "modelled.",
    ),
    verification=(
        _T + "test_closed_form_optimum_equations_11_to_14",
        _T + "test_optimum_maximizes_output_per_capita_equation_8",
        _T + "test_escalation_matches_frequency_and_delay",
        _T + "test_pyramid_and_time_constraint_propositions_4",
        _T + "test_layers_needed_equation_15",
        _T + "test_comparative_statics_propositions_5_to_7",
        _T + "test_given_knowledge_variant",
    ),
)

KNOWLEDGE_HIERARCHY_SPECS = (KNOWLEDGE_HIERARCHY,)
