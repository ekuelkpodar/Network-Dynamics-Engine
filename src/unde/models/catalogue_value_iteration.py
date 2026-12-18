"""Specification of Bellman's Markovian decision process of batch B05
(PM-494, engine E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, ValueIterationRule

_T = "tests/verification/test_b05_value_iteration.py::"

VALUE_ITERATION = ModelSpec(
    id="PM-494", name="Value iteration", engine="E3",
    summary="A process moves between states; in each state one picks a decision that earns a reward and "
            "sets the chances of the next state. Working backwards stage by stage, the best total reward "
            "over N stages grows like N times a single long-run rate, the same from every starting state "
            "when the states are all linked.",
    rule=ValueIterationRule(actions_param="K"),
    params=(
        ParamSpec(name="K", symbol="K", meaning="number of decisions available in each state", lower=1.0,
                  upper=20.0, default=3.0, default_origin="chosen",
                  default_reason="the source treats any finite set of decisions and gives no numbers"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1512/iumj.1957.6.56038",
        implemented_from="R. Bellman, 'A Markovian decision process', J. Math. Mech. (1957), the journal's own "
                         "scan (all 6 pages read from the page images; the file has no text layer)",
        url="http://www.iumj.indiana.edu/IUMJ/FTDLOAD/1957/6/56038/pdf",
        read="full",
        locations="Sec. 1 (Eq. 1.1); Sec. 2 (conditions 2.1-2.2, the Theorem, Eqs. 2.3-2.5); Sec. 3 (Eqs. "
                  "3.1-3.3); Secs. 4-5 (proof: Eqs. 4.1-4.2, 5.1-5.2); Sec. 6 (relaxed condition); Sec. 7 "
                  "(machine inspection example, Eqs. 7.2-7.3)",
        notes="The source gives no numbers; rewards and move probabilities are drawn at random per run. "
              "Moves go to a node or its neighbours, so the condition a_ij >= d > 0 holds only for a power "
              "of each matrix on a connected network (Sec. 6). The machine example of Sec. 7 is not built.",
    ),
    analytic=("vi_step", "vi_iterate", "vi_policy_gain", "vi_best_gain"),
    verification=(
        _T + "test_values_grow_like_n_r",
        _T + "test_gain_and_bias_solve_the_optimality_equation",
        _T + "test_engine_on_a_network",
        _T + "test_separate_systems_have_separate_rates",
    ),
)

VALUE_ITERATION_SPECS = (VALUE_ITERATION,)
