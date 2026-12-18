"""Specification of back-propagation of batch B05 (PM-495, engine E3).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import BackpropagationRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b05_backprop.py::"
_F1 = "Fig. 1 and its caption (the symmetry network)"
_R: dict[str, Any] = {"inputs_param": "inputs", "hidden_param": "hidden", "rate_param": "epsilon",
                      "momentum_param": "alpha", "init_param": "init"}

BACKPROP = ModelSpec(
    id="PM-495", name="Backpropagation of errors", engine="E3",
    summary="A small layered network of neuron-like units learns to tell whether a row of on-off "
            "inputs reads the same backwards. After each pass over all the examples, the error at the "
            "output is passed back layer by layer to give each connection its share of the blame, and "
            "every weight moves a little to reduce it.",
    rule=BackpropagationRule(**_R),
    substrates=("none",),
    params=(
        ParamSpec(name="inputs", symbol="n", meaning="input units (even; 2^n cases)", lower=2, upper=14,
                  default=6, default_origin="source", default_reason=_F1),
        ParamSpec(name="hidden", symbol="h", meaning="hidden units", lower=1, default=2,
                  default_origin="source", default_reason=_F1),
        ParamSpec(name="epsilon", symbol="epsilon", meaning="learning rate in Eq. (9)", lower=0.0,
                  default=0.1, default_origin="source", default_reason=_F1),
        ParamSpec(name="alpha", symbol="alpha", meaning="momentum (exponential decay factor) in Eq. (9)",
                  lower=0.0, upper=1.0, default=0.9, default_origin="source", default_reason=_F1),
        ParamSpec(name="init", symbol="a", meaning="initial weights uniform on [-a, a]", lower=0.0,
                  default=0.3, default_origin="source", default_reason=_F1),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/323533a0",
        implemented_from="D. E. Rumelhart, G. E. Hinton and R. J. Williams, 'Learning representations by "
                         "back-propagating errors', Nature (1986), a scan of the published letter (four "
                         "pages, read in full)",
        url="https://doi.org/10.1038/323533a0",
        read="full",
        locations="Eqs. (1)-(9); Fig. 1 and caption (symmetry); Figs. 2-4 (family trees); Fig. 5 "
                  "(iterative nets)",
        notes="Only the symmetry task is built. The family-tree task (Figs. 2-4) is not: its 104 triples "
              "would have to be rebuilt from the drawn trees. The recurrent (iterative) form of Fig. 5 "
              "is not built. The net has one hidden layer and no skip connections, as in Fig. 1.",
    ),
    analytic=("bp_symmetry_cases", "bp_forward", "bp_error", "bp_gradients", "bp_sweep"),
    verification=(
        _T + "test_backward_pass_gives_the_gradient",
        _T + "test_momentum_update",
        _T + "test_symmetry_is_learned",
        _T + "test_learned_solution_of_figure_1",
    ),
)

BACKPROP_SPECS = (BACKPROP,)
