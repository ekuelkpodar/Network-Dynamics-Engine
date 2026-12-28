"""Specification of the sovereign-bank doom loop of batch B14 (PM-517, engine E11).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import DoomLoopRule, ModelSpec, SourceRef
from ._b14 import p, wiring

_T = "tests/verification/test_b14_doom_loop.py::"
_R = wiring("alpha", "k0", "share", "gamma", "beta", "m", "default_loss", "k_a", "n_d", "l1",
            "r_low", "r_high", "sweep_from", "sweep_to", "points")

_FIG = "the value of Figures 3-6"

DOOM_LOOP = ModelSpec(
    id="PM-517", name="Sovereign-bank doom loop", engine="E11",
    summary="Banks that owe too much hold back the lending the rest of the economy needs. The "
            "government can rescue them by handing over newly printed bonds, paid for by future "
            "taxes. Raising taxes discourages investment, so instead it may pile on so much debt "
            "that it might not repay, which dilutes the bonds already out there. The rescue "
            "makes the country's own credit risky, and banks holding its bonds then suffer: a "
            "loop from bank risk to sovereign risk and back. Push the banks' debt far enough and "
            "the government gives up on its creditors altogether.",
    rule=DoomLoopRule(**_R),
    variants={
        "sweep_existing_debt": DoomLoopRule(**_R, sweep="N_D"),
        "certain_solvent": DoomLoopRule(**_R, regime="certain_solvent"),
        "certain_default": DoomLoopRule(**_R, regime="certain_default"),
        "single": DoomLoopRule(**_R, sweep="none"),
    },
    substrates=("none",),
    params=(
        p("alpha", "alpha", "productivity in f = alpha K0^(1-s) s0^s", 1.0, _FIG, origin="source"),
        p("k0", "K0", "capital of the nonfinancial sector", 1.0,
          "one; the figures do not state it", lower=1e-9),
        p("share", "s", "factor share of financial services in f", 0.3, _FIG, origin="source",
          upper=1.0),
        p("gamma", "gamma", "curvature of the investment payoff V(K1) = K1^gamma", 0.2, _FIG,
          origin="source", upper=1.0),
        p("beta", "beta", "scale of the cost of services c = beta s0^m / m", 0.5, _FIG,
          origin="source", lower=1e-9),
        p("m", "m", "exponent of the cost of services", 1.3, _FIG, origin="source", lower=1.0),
        p("default_loss", "D", "deadweight loss of a sovereign default", 0.06, _FIG,
          origin="source"),
        p("k_a", "k_A", "share of the existing government bonds held by the banks", 0.0, _FIG,
          origin="source", upper=1.0),
        p("n_d", "N_D", "outstanding government debt (face value)", 0.05,
          "0.05: with the figures' 0.25 and K0 = 1 the optimum is no bailout or total default "
          "(REGISTRY_ISSUES 39.B); a lower debt shows the interior optimum of Proposition 3"),
        p("l1", "L1", "banks' debt due at t = 1 (the debt overhang)", 0.5,
          "0.5, the solid line of Figure 3", origin="source"),
        p("r_low", "a", "lower end of the uniform output shock R_V", 0.6, _FIG, origin="source"),
        p("r_high", "b", "upper end of the uniform output shock R_V", 1.4, _FIG, origin="source"),
        p("sweep_from", "from", "first value of the swept parameter", 0.5,
          "0.5, so the sweep runs from little to severe overhang", upper=1e3),
        p("sweep_to", "to", "last value of the swept parameter", 1.1,
          "1.1, past the jump to total default", upper=1e3),
        p("points", "n", "values in the sweep", 25.0, "twenty-five", lower=1.0, upper=1e4),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/jofi.12206",
        implemented_from="V. Acharya, I. Drechsler and P. Schnabl, 'A pyrrhic victory? Bank "
                         "bailouts and sovereign credit risk', J. Finance 69 (2014) 2689-2739",
        url="https://doi.org/10.1111/jofi.12206",
        read="full",
        locations="Section I (the financial and nonfinancial sectors, government, consumer, Eqs. "
                  "1-4, Figure 2), Section II (Eqs. 5-11, Lemmas 1-3, Propositions 1-3, Figures "
                  "3-6, the discussion of Proposition 4); Sections III-V (empirical analysis) "
                  "are not modelled",
        substitute=False,
        notes="Read from the authors' copy of the published article (journal pages 2689-2739). "
              "The derivations in the Internet Appendix were not read. K0 is not given for the "
              "figures; with K0 = 1 and the figures' parameters (N_D = 0.25) the government's "
              "best choice is either no bailout or total default, so the interior optimum shown "
              "in Figures 3-4 appears only with less existing debt (REGISTRY_ISSUES 39.B). The "
              "extension with explicit guarantees (Proposition 4) is not implemented.",
    ),
    analytic=("laffer_peak", "tax_revenue", "bond_price_uniform", "default_probability_uniform"),
    verification=(
        _T + "test_laffer_curve_of_lemmas_2_and_3",
        _T + "test_transfer_raises_solvency_and_services_lemma_1",
        _T + "test_bond_price_and_default_probability_eqs_9_10",
        _T + "test_proposition_1_under_certainty",
        _T + "test_proposition_2_net_benefit_of_default",
        _T + "test_proposition_3_overhang_raises_insolvency_ratio",
        _T + "test_jump_to_total_default_and_rising_welfare_past_the_support",
    ),
)

DOOM_LOOP_SPECS = (DOOM_LOOP,)
