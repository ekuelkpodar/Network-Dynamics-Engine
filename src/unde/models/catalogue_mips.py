"""Specification of interacting run-and-tumble particles (PM-514, engine E12;
registry batch B16).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, RunTumbleRule, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b16_mips.py::"
_R = wiring("particles", "length", "speed", "slowing", "saturation", "tumble", "range", "dt",
            "cells")

MIPS = ModelSpec(
    id="PM-514", name="Motility-induced phase separation", engine="E12",
    summary="Bacteria swim in straight runs broken by random tumbles. If they slow down "
            "where it is crowded, they pile up where they are slow, and slow down further "
            "because they have piled up. With no attraction at all, a uniform suspension "
            "then splits into dense, sluggish clusters and a thin, fast-moving gas, "
            "exactly as an attractive fluid separates into liquid and vapour.",
    rule=RunTumbleRule(**_R),
    variants={"separated": RunTumbleRule(**_R, start="separated")},
    substrates=("none",),
    params=(
        p("particles", "N", "number of particles", 6400.0, "6400, the source's Fig. 1",
          origin="source", lower=1.0, upper=1e7),
        p("length", "L", "length of the periodic box", 16.0, "16, the source's Fig. 1",
          origin="source", lower=1e-3, upper=1e6),
        p("speed", "v0", "run speed at zero density", 2.5, "2.5, the source's Fig. 1",
          origin="source", lower=1e-9, upper=1e6),
        p("slowing", "lambda", "rate at which the speed falls with density", 0.01,
          "0.01, the source's Fig. 1", origin="source", lower=0.0, upper=1e3),
        p("saturation", "phi", "density scale at which the slowing saturates", 250.0,
          "250, the source's Fig. 1", origin="source", lower=1e-9, upper=1e12),
        p("tumble", "alpha", "tumble rate", 1.0,
          "one: the source works in units where alpha is O(1) and gives no value",
          lower=1e-9, upper=1e6),
        p("range", "gamma", "half-width of the smoothing of the density", 0.5,
          "1/2, the source's Fig. 1 (finite range +-1/2)", origin="source", lower=1e-6,
          upper=1e6),
        p("dt", "dt", "time step of the Euler-Maruyama integration", 0.01,
          "0.01, small against the time to diffuse across the smoothing range",
          lower=1e-9, upper=1.0),
        p("cells", "M", "grid cells for the density", 512.0,
          "512 (32 cells per unit length), resolving the smoothing range", lower=8.0,
          upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.100.218103",
        implemented_from="J. Tailleur and M. E. Cates, 'Statistical mechanics of "
                         "interacting run-and-tumble bacteria', Phys. Rev. Lett. 100 (2008) "
                         "218103 (arXiv:0803.1069v2)",
        url="https://arxiv.org/abs/0803.1069",
        read="full",
        locations="Eqs. 1-10 and 17-20, Fig. 1",
        substitute=False,
        notes="Built from the arXiv v2 text (posted after publication), with the owner's "
              "approval (2026-12-29). Simulates the paper's Eq. 10 as in Fig. 1; the "
              "smoothing kernel (a cos^2 bump of range +-1/2) and alpha = 1 are choices, "
              "since the paper names neither. Mean-field spinodals and binodals in "
              "unde.analytic_mips. The colloidal-drift and sedimentation results are not "
              "built. See REGISTRY_ISSUES 41.B.4.",
    ),
    analytic=("spinodals", "binodals"),
    verification=(
        _T + "test_eq_19_spinodal_window",
        _T + "test_common_tangent_densities_of_fig_1",
        _T + "test_free_particles_diffuse_with_v2_over_alpha",
        _T + "test_fig_1_spinodal_dynamics",
        _T + "test_dilute_system_stays_uniform",
        _T + "test_separated_state_persists_between_binodals",
    ),
)

MIPS_SPECS = (MIPS,)
