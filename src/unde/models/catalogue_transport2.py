"""Specification of advection on a directed network (PM-034, engine E3) and
the reasons two further rows are blocked: the continuous-time random walk
(PM-028) and the telegraph equation (PM-042).  They are added to
:data:`unde.models.catalogue.SPECS` and :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import LinearRule, ModelSpec, SourceRef

_TA = "tests/verification/test_e3_advection.py::"

ADVECTION = ModelSpec(
    id="PM-034", name="Advection on a directed network", engine="E3",
    summary="Content is carried along one-way links: each link drains its tail node at a rate "
            "proportional to what that node holds and delivers it to its head node. The total is "
            "kept, but unlike diffusion the amounts need not level out.",
    rule=LinearRule(operator="L-left", mode="flow", conserves_sum=True, nonnegative_weights=True),
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/cdc.2011.6161471",
        implemented_from="Chapman, Mesbahi, 'Advection on graphs', 50th IEEE Conference on Decision "
                         "and Control and European Control Conference (CDC-ECC), Orlando, 2011, "
                         "pp. 1461-1466; read as the copy of the conference paper kept on the "
                         "authors' laboratory pages at the University of Washington (six pages, "
                         "with the conference header and page numbers 1461-1466)",
        url="http://depts.washington.edu/uwrainlab/wordpress/wp-content/uploads/2019/02/"
            "Advection_on_Graphs_2011.pdf",
        read="full",
        locations="Sec. II Eqs. (1)-(3): dx_i/dt = -d_i x_i + sum over links j -> i of w_ij x_j, "
                  "i.e. dx/dt = -L_out x with L_out = Δ_out - A; Proposition 1 (the sum is kept); "
                  "Proposition 2 (same as consensus exactly on balanced graphs); Corollary 7 and "
                  "Proposition 8 (non-negative values stay non-negative); Eq. (6) and Proposition "
                  "10 (equilibrium); Sec. IV.A (directed cycle: equilibrium α / w, six-vehicle "
                  "example); Sec. IV.B (equilibrium of the sensor example)",
        notes="The model is the source's Eq. (3), a linear flow with the transposed Laplacian "
              "matrix of the directed, weighted network; the engine's existing flow rule computes "
              "it, exactly, with the action of the matrix exponential. The source has no "
              "parameter: the flow weights are the link weights of the network (1 without "
              "weights), so the model has none either, and time is measured in the inverse unit "
              "of the weights. The registry calls the row 'Advection-diffusion' ('directed drift "
              "along edges plus diffusion'); the source defines advection only and has no separate "
              "diffusion term: diffusion is its special case of a balanced network (an undirected "
              "network is balanced). The registry's key parameter 'directed flow weights' is the "
              "network's link weights. Misprints in the source: Eq. (1) prints the summation "
              "ranges as '{for all j | i -> k}' and the text above it gives the flow along the "
              "link i -> j as w_ij x_i, while the definitions that follow (w_ij is the weight of "
              "the link j -> i) and Eq. (2) make it w_ji x_i; Eq. (2) is what is implemented. "
              "Proposition 10 prints the limit as (1/sqrt(n)) (1^T x0) v with v of unit length, "
              "which does not have the sum 1^T x0 that Proposition 1 requires unless the entries "
              "of v add up to sqrt(n); the limit computed here is the null vector of L_out scaled "
              "to the starting sum. The y-direction weights printed for the six-vehicle example "
              "of Sec. IV.A do not give the printed shape y_s under the source's own equilibrium "
              "formula (see docs/REGISTRY_ISSUES.md 23.B.2); the x-direction weights do. The "
              "figures of the two examples start from random positions that are not given and "
              "were not reproduced. Negative link weights are refused (the source's flows are "
              "non-negative).",
    ),
    analytic=("advection_generator", "advection_is_balanced", "advection_equilibrium",
              "advection_cycle_equilibrium"),
    verification=(
        _TA + "test_matches_the_matrix_exponential_of_eq_2",
        _TA + "test_three_node_case_by_hand",
        _TA + "test_sum_is_kept_and_values_stay_nonnegative",
        _TA + "test_equals_consensus_exactly_when_balanced",
        _TA + "test_formation_example_reaches_the_printed_shape",
        _TA + "test_equilibrium_is_the_null_vector_scaled_to_the_sum",
        _TA + "test_unit_outflow_gives_the_random_walk_ranking",
        _TA + "test_sensor_example_equilibrium_condition",
    ),
    notes="A run has no end of its own: give a time limit (max_time). The values are computed "
          "exactly at the recorded times. The start is one amount per node ('values'), or an "
          "equal share of 1 on chosen nodes. Link i -> j carries content from i to j.",
)

TRANSPORT2_SPECS = (ADVECTION,)

BLOCKED_TRANSPORT2: dict[str, str] = {
    "PM-028": "Continuous-time random walk: source (Montroll & Weiss, 'Random walks on lattices. "
              "II', J. Math. Phys. 6, 167-181 (1965)) could not be read: the publisher's page and "
              "its PDF address answered plain requests with an automated-access check (HTTP 403 at "
              "pubs.aip.org and aip.scitation.org); OpenAlex, Unpaywall and Semantic Scholar list "
              "the article as closed with no repository copy, and searches found no copy kept by "
              "an author or an institution. Only the abstract record was seen. Nothing was "
              "implemented; no substitute approved. See docs/REGISTRY_ISSUES 23.B.3.",
    "PM-042": "Telegraph equation: source (Goldstein, 'On diffusion by discontinuous movements, and "
              "on the telegraph equation', Q. J. Mech. Appl. Math. 4, 129-156 (1951)) could not be "
              "read: the publisher's page and its PDF address answered plain requests with an "
              "automated-access check (HTTP 403 at academic.oup.com); OpenAlex, Unpaywall and "
              "Semantic Scholar list the article as closed with no repository copy, and searches "
              "found no copy kept by an author or an institution. No text was seen. Nothing was implemented; "
              "no substitute approved. See docs/REGISTRY_ISSUES 23.B.4.",
}
