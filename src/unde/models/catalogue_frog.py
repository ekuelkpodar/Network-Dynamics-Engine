"""Specification of the frog model of batch B15 (PM-507, engine E9).  Listed
in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import FrogRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_frog.py::"
_R = wiring("dim", "frogs", "delta", "horizon", "report")

FROG = ModelSpec(
    id="PM-507", name="Frog model", engine="E9",
    summary="Frogs sleep on every site of a lattice except the origin, where they are awake. "
            "Awake frogs hop as independent random walks, and every sleeping frog they land "
            "on wakes up and starts hopping too. The woken region grows linearly in time "
            "towards a fixed convex shape inside the diamond |x| <= t.",
    rule=FrogRule(**_R),
    variants={"heavy_tailed": FrogRule(**_R, distribution="heavy")},
    substrates=("none",),
    params=(
        p("dim", "d", "dimension of the lattice Z^d (1, 2 or 3)", 2.0,
          "Z^d, Section 1", origin="source", lower=1.0, upper=3.0),
        p("frogs", "m", "sleeping frogs per site", 1.0,
          "one per site (Theorem 1.1); m per site in Theorem 1.2", origin="source",
          lower=1.0, upper=1e6),
        p("delta", "delta", "tail exponent of the heavy-tailed variant, P[eta >= (2d)^n] = "
          "n^-delta", 1.0, "condition (1.3) of Theorem 1.3 (delta < d)", origin="source",
          lower=1e-3, upper=10.0),
        p("horizon", "n", "number of steps", 150.0, "long enough to see the shape",
          lower=1.0, upper=1e4),
        p("report", "dt", "steps between recorded points", 10.0, "ten steps", lower=1.0,
          upper=1e4),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1214/aoap/1026915614",
        implemented_from="O.S.M. Alves, F.P. Machado and S.Yu. Popov, 'The shape theorem for "
                         "the frog model', arXiv math/0102182v1 (2001), the preprint of Ann. "
                         "Appl. Probab. 12 (2002) 533-546",
        url="https://arxiv.org/abs/math/0102182",
        read="full",
        locations="Section 1 (model, (1.1)-(1.2), Theorems 1.1-1.3), Section 4 (flat edge "
                  "and full diamond proofs)",
        substitute=False,
        notes="Built from the arXiv preprint, which Ekue approved on 2026-12-29 because the "
              "published text on Project Euclid sits behind a human check. The paper proves "
              "limit theorems and reports no numbers; the checks are its statements at finite "
              "time. The registry's 'walker lifetime' belongs to later papers on the frog "
              "model and is not in this one; it is not implemented (REGISTRY_ISSUES 42).",
    ),
    verification=(
        _T + "test_woken_set_stays_in_the_diamond",
        _T + "test_front_grows_linearly_not_diffusively",
        _T + "test_rescaled_shape_concentrates",
        _T + "test_more_frogs_give_a_larger_shape",
        _T + "test_flat_edge_for_many_frogs",
        _T + "test_full_diamond_for_heavy_tails",
        _T + "test_one_dimension_also_grows_linearly",
    ),
)

FROG_SPECS = (FROG,)
