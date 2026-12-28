"""Specification of the sample-space-reducing process of batch B15 (PM-565,
engine E9).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, SampleSpaceReducingRule, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_ssr.py::"
_R = wiring("states", "mixing", "restarts", "steps")

SSR = ModelSpec(
    id="PM-565", name="Sample-space-reducing process", engine="E9",
    summary="A ball bounces down a staircase: from each step it can only jump to a lower "
            "step, picked at random, until it reaches the bottom and is put back somewhere "
            "on the stairs. Because the choice keeps shrinking, low steps are visited far "
            "more often, and the visit counts follow Zipf's law: step i is visited in "
            "proportion to 1/i. Letting the ball sometimes jump anywhere (noise) flattens "
            "the law to 1/i^lambda, where lambda is the share of constrained jumps.",
    rule=SampleSpaceReducingRule(**_R),
    substrates=("none",),
    params=(
        p("states", "N", "number of states (steps of the staircase, faces of the first die)",
          10000.0, "10,000, as in the source's Fig. 3A", origin="source", lower=2.0, upper=1e7),
        p("mixing", "lambda", "mixing ratio: probability that a step is sample-space reducing "
          "(1: the pure SSR process, 0: an unconstrained random walk)", 1.0,
          "one, the pure process with Zipf's law (Eq. 1)", origin="source", lower=0.0, upper=1.0),
        p("restarts", "M", "number of restarts (visits to state 1) to run", 100000.0,
          "a hundred thousand (the source's Fig. 3A uses 10^6)", lower=1.0, upper=1e8),
        p("steps", "steps", "recording points, spaced on a log scale", 40.0, "forty",
          lower=1.0, upper=1e4),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.1420946112",
        implemented_from="B. Corominas-Murtra, R. Hanel and S. Thurner, 'Understanding scaling "
                         "through history-dependent processes with collapsing sample space', "
                         "PNAS 112 (2015) 5348-5353",
        url="https://pmc.ncbi.nlm.nih.gov/articles/PMC4418853/",
        read="sections",
        locations="SSR processes (dice and staircase pictures, Eq. 1), noisy SSR processes "
                  "(Eqs. 2-6, Fig. 3A), convergence (Eq. 7, Fig. 3B), SSR on networks (Fig. 5)",
        substitute=False,
        notes="Read from the PubMed Central copy of the published article (figures as captions "
              "only; the supporting information was not read). The registry's 'multiplication "
              "factor' does not appear in this paper and is not implemented; nor is the SSR "
              "walk on directed networks of Fig. 5 or the text analysis of Fig. 4 "
              "(REGISTRY_ISSUES 40.B).",
    ),
    analytic=("ssr_visit_distribution", "ssr_power_law", "ssr_transition_matrix",
              "ssr_frequency_exponent", "ssr_mean_steps_per_restart"),
    verification=(
        _T + "test_pure_process_follows_zipf",
        _T + "test_noisy_process_rank_exponent_is_lambda",
        _T + "test_exact_distribution_is_stationary_for_eq_4",
        _T + "test_convergence_goes_as_one_over_root_t",
        _T + "test_dice_game_of_fig_1",
    ),
)

SSR_SPECS = (SSR,)
