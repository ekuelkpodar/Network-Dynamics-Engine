"""Specification of the second-order traffic flow model of Aw and Rascle
(PM-280, engine E4), and the reasons why the kinematic wave model (PM-152)
and the cell transmission model (PM-153) are blocked.  Added to
:data:`unde.models.catalogue.SPECS` and ``BLOCKED``.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, RoadRiemannRule, SourceRef

_T = "tests/verification/test_batch18_aw_rascle.py::"

_NO_VALUE = ("the source has no numerical example and prints no value (its figures are sketches "
             "without scales); chosen here: ")

AW_RASCLE = ModelSpec(
    id="PM-280", name="Aw-Rascle-Zhang traffic", engine="E4",
    summary="Traffic on a long road described by two quantities at every point: how dense the "
            "cars are and how fast they drive. Cars are conserved, and every driver carries "
            "along the sum of the own speed and a 'pressure' that grows with the density just "
            "ahead: drivers brake when the traffic they are driving into gets denser, not when "
            "it is merely denser further down the road. No information travels faster than the "
            "cars. The run starts from two uniform stretches of traffic that meet in the middle "
            "of the road and follows the waves that form.",
    rule=RoadRiemannRule(system="aw-rascle", gamma="gamma", rho_left="rho_left", v_left="v_left",
                         rho_right="rho_right", v_right="v_right", cells="cells"),
    params=(
        ParamSpec(name="gamma", symbol="γ", source_symbol="γ", lower=0.0,
                  meaning="exponent of the pressure p(ρ) = ρ^γ: how strongly drivers respond to "
                          "the density; must be above 0",
                  default=1.0, default_origin="chosen",
                  default_reason="the source asks only for γ > 0 (Eq. 2.2) and prints no value; "
                                 "chosen here: 1, the pressure proportional to the density, between "
                                 "the two ranges the captions of its sketches name (γ > 1 in "
                                 "Fig. 2, 0 < γ < 1 in Fig. 8b)"),
        ParamSpec(name="rho_left", symbol="ρ₋", source_symbol="ρ_-", lower=0.0,
                  meaning="density of the cars behind the jump (at x < 0) at the start; 0 is an "
                          "empty road",
                  default=0.4, default_origin="chosen",
                  default_reason=_NO_VALUE + "0.4, which with the other defaults gives the "
                                 "source's Case 1 (faster traffic running into slower traffic: a "
                                 "shock that moves backwards, followed by a contact discontinuity "
                                 "that moves with the cars)"),
        ParamSpec(name="v_left", symbol="v₋", source_symbol="v_-", lower=0.0,
                  meaning="velocity of the cars behind the jump at the start (not used if that "
                          "side is empty)",
                  default=0.5, default_origin="chosen",
                  default_reason=_NO_VALUE + "0.5 (see rho_left)"),
        ParamSpec(name="rho_right", symbol="ρ₊", source_symbol="ρ_+", lower=0.0,
                  meaning="density of the cars ahead of the jump (at x > 0) at the start; 0 is an "
                          "empty road",
                  default=0.6, default_origin="chosen",
                  default_reason=_NO_VALUE + "0.6 (see rho_left)"),
        ParamSpec(name="v_right", symbol="v₊", source_symbol="v_+", lower=0.0,
                  meaning="velocity of the cars ahead of the jump at the start (not used if that "
                          "side is empty)",
                  default=0.2, default_origin="chosen",
                  default_reason=_NO_VALUE + "0.2 (see rho_left)"),
        ParamSpec(name="cells", symbol="N", lower=10.0, upper=20000.0,
                  meaning="number of equal cells the road is cut into for the computation (an "
                          "even whole number); more cells give sharper waves and a longer run",
                  default=400.0, default_origin="chosen",
                  default_reason="not a quantity of the source, which gives no computation; "
                                 "chosen here: 400 cells, with which the density of the default "
                                 "case is within 0.002 of the exact solution on average and a run "
                                 "takes a fraction of a second"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1137/s0036139997332099",
        implemented_from="Aw, Rascle, 'Resurrection of \"Second Order\" Models of Traffic Flow', "
                         "SIAM Journal on Applied Mathematics 60(3), 916-938 (2000); read in full "
                         "as the authors' preprint 1999-008 of the Conservation Laws Preprint "
                         "Server ('Resurrection of \"second order\" models of traffic flow?', 28 "
                         "pages, PostScript, marked 'To appear in SIAM Appl. Math.'), text "
                         "extracted from the file and the equations of Sec. 2 checked on the "
                         "page images",
        url="https://www.math.ntnu.no/conservation/1999/008.html", read="full",
        locations="Sec. 1: the critique of earlier models, the system (Eq. 1.7), Principles A to "
                  "E; Sec. 2.1: the equations (Eq. 2.1), the pressure (Eqs. 2.2 and 2.3), the "
                  "eigenvalues (Eq. 2.7), the conservative form and the variable y (Eqs. 2.10 "
                  "and 2.11); Sec. 2.2: the Riemann invariants (Eq. 2.14), rarefactions "
                  "(Eqs. 2.15 to 2.19), contact discontinuities (Eq. 2.20), shocks and the "
                  "Rankine-Hugoniot relations (Eqs. 2.22 to 2.30); Sec. 3: the Riemann problem, "
                  "the region R (Eq. 3.3), Cases 1 to 5; Sec. 4: admissibility, the "
                  "perturbations (i) to (vii) near the vacuum, the invariant region and the "
                  "Godunov scheme (Eq. 4.4); Sec. 5: Theorem 5.1 and the relaxation term "
                  "proposed for later work; the Appendix",
        notes="The published article could not be fetched (closed; no open copy is listed). The "
              "preprint is the authors' own, under the same title, and is marked as to appear in "
              "the journal; whether the printed article differs in detail was not seen. "
              "Implemented: the system without relaxation (Eq. 2.10) with the pressure ρ^γ "
              "(Eq. 2.2), for the initial condition the source studies and no other, the Riemann "
              "problem (two constant states). The exact solution in all five cases of Sec. 3 is "
              "in unde.analytic. The source gives no computation; it names the Godunov scheme "
              "('using the Riemann Problem and taking averages', Sec. 4) as an approximation that "
              "stays in the invariant region, and that scheme, built on the exact solution of "
              "the Riemann problem, is what the engine runs. Chosen here because the source is "
              "silent: the road is the stretch from -1/2 to 1/2 and continues in the two given "
              "states beyond its ends; the time step is 0.8 cell widths over the largest "
              "possible wave speed; a run ends after cells / 2 steps, when the changes "
              "that spread from the jump by one cell per step have just reached the two "
              "outermost cells, so that the ends of the road are never felt; a cell with less than 10^-12 of the larger "
              "initial density counts as empty. The model has no units: the pressure ρ^γ is "
              "added to a velocity as it stands. The source defines no network; the registry's "
              "'static graph' is not used. The registry lists a relaxation time among the key "
              "parameters: the source leaves relaxation out ('Assuming no diffusion and - in "
              "this paper - no relaxation') and only proposes the term for later work (Sec. 5), "
              "without the preferred velocity it needs, so it is not implemented. The registry's "
              "name includes Zhang, whose paper of 2002 is not the cited source and was not "
              "read. The scheme is known to be only first-order accurate: fronts are smeared "
              "over several cells, and in the few cells over which a contact discontinuity is "
              "smeared the velocity can exceed the velocities of the data (most where the "
              "density jumps to an empty road) while staying inside the invariant region. Misprints "
              "in the preprint are listed in REGISTRY_ISSUES 21.F.3.",
    ),
    analytic=("aw_rascle_pressure", "aw_rascle_eigenvalues", "aw_rascle_case",
              "aw_rascle_middle_state", "aw_rascle_waves", "aw_rascle_riemann",
              "aw_rascle_invariant_region", "aw_rascle_godunov_flux"),
    verification=(
        _T + "test_cases_and_middle_states_of_section_3",
        _T + "test_shock_satisfies_rankine_hugoniot_and_lax",
        _T + "test_exact_solution_is_a_weak_solution",
        _T + "test_no_wave_is_faster_than_the_cars",
        _T + "test_sensitivity_near_the_vacuum_of_section_4",
        _T + "test_godunov_step_by_hand",
        _T + "test_engine_converges_to_the_exact_solution",
        _T + "test_engine_conserves_cars_and_stays_in_the_invariant_region",
        _T + "test_engine_plateau_and_wave_positions",
    ),
    notes="The model has no network. The road runs from -1/2 to 1/2 with the jump at 0; density, "
          "velocity and time have no units. A run ends by itself ('absorbed') after cells / 2 "
          "steps, before anything that started at the jump can have reached an end of the road; no time "
          "limit is needed. The model is deterministic: all realisations of an ensemble are the "
          "same. Node values have one entry per cell, from the back of the road to the front; "
          "the velocity of an empty cell is not defined (NaN).",
)

ROADFLOW_SPECS = (AW_RASCLE,)

BLOCKED_ROADFLOW = {
    "PM-152": "source not accessible: Lighthill & Whitham, 'On kinematic waves II' (Proc. R. Soc. "
              "A 229, 1955) is closed at the publisher (automated-access check), the reprint in "
              "Highway Research Board Special Report 79 did not answer, and no author copy "
              "exists; see REGISTRY_ISSUES 21.F.1",
    "PM-153": "source not accessible: Daganzo, 'The cell transmission model' (Transportation "
              "Research B 28, 1994) is closed at the publisher and the author's report version "
              "in the University of California repository is behind an automated-access check; "
              "see REGISTRY_ISSUES 21.F.2",
}
