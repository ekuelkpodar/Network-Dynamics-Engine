"""Spec of the AC power flow equations (PM-150, engine E13), and the reasons
why two other models of the same work package are not implemented: hydraulic
network flow (PM-151) and the macroscopic fundamental diagram (PM-229).

Kept in a module of its own; :mod:`unde.models.catalogue` lists them with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, PowerFlowRule, SourceRef

_AC = "tests/verification/test_e13_ac_power_flow.py::"
_PER_NODE = "one value per node in node order"

AC_POWER_FLOW = ModelSpec(
    id="PM-150", name="AC power flow", engine="E13",
    summary="An electricity grid in steady state. Every node has a voltage with a magnitude and "
            "a phase angle; power is fed in at some nodes and drawn at others, and it travels "
            "over the lines as active power (which does work) and reactive power (which swings "
            "back and forth). The power entering each node must equal the power leaving it. "
            "Unlike the DC power flow these balance equations are nonlinear: voltages sag under "
            "load, lines lose power as heat, and beyond a certain load there is no solution at "
            "all.",
    rule=PowerFlowRule(active="active", reactive="reactive", voltage="voltage",
                       resistance_ratio="r_over_x", tolerance="tolerance"),
    params=(
        ParamSpec(name="active", symbol="P", kind="vector", source_symbol="P_i",
                  meaning=f"active power fed in at each node, {_PER_NODE}: positive for supply, "
                          "negative for demand, 0 for neither. They need not sum to zero: the "
                          "slack node of each connected part makes up the difference and the "
                          "losses, and its own entry is used only to choose it"),
        ParamSpec(name="reactive", symbol="Q", kind="vector", source_symbol="Q_i",
                  meaning=f"reactive power fed in at each node, {_PER_NODE} (negative for a "
                          "demand). Used at the nodes whose voltage is not controlled; ignored at "
                          "voltage-controlled nodes, whose reactive power follows from the "
                          "solution"),
        ParamSpec(name="voltage", symbol="|V|", kind="vector", source_symbol="|V_i|", lower=0.0,
                  meaning=f"voltage set-points, {_PER_NODE}: a positive value makes the node "
                          "voltage-controlled and holds its voltage magnitude at that value; 0 "
                          "marks a node whose voltage is not controlled and is solved for. Every "
                          "connected part needs at least one voltage-controlled node; the one "
                          "with the largest active power is its slack node"),
        ParamSpec(name="r_over_x", symbol="r/x", lower=0.0, default=0.0, default_origin="chosen",
                  meaning="resistance of every line as a multiple of its reactance. The link "
                          "weight of a line is its susceptance b = 1/x (1 without weights), as in "
                          "the DC power flow (PM-149); its resistance is r = (r/x)·x. With 0 the "
                          "lines lose no power",
                  default_reason="the source gives no line data (its networks are IEEE test "
                                 "cases, not shipped). 0 means lossless lines, the case Y = iB "
                                 "that its Section 2.2 compares with ('B is the imaginary part of "
                                 "the admittance matrix Y as calculated when neglecting the line "
                                 "resistances'), so that PM-149 on the same network is exactly "
                                 "the source's DC approximation of this model. High-voltage "
                                 "lines have r/x of roughly 0.1 to 0.5"),
        ParamSpec(name="tolerance", symbol="", lower=0.0, default=1e-8, default_origin="chosen",
                  meaning="the iteration stops when no balance equation is off by more than "
                          "this, in the units of the powers. It does not change the solution, "
                          "only how exactly it is computed",
                  default_reason="the source gives no stopping rule. Voltages are of order 1, so "
                                 "1e-8 is eight digits; Newton's method doubles the number of "
                                 "correct digits per iteration, so a tighter value costs at most "
                                 "one more iteration"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/3199524.3199559",
        implemented_from="Cetinay, Soltan, Kuipers, Zussman, Van Mieghem, 'Analyzing cascading "
                         "failures in power grids under the AC and DC power flow models', ACM "
                         "SIGMETRICS Perform. Eval. Rev. 45(3), 198-203 (2018); the accepted "
                         "author manuscript from the TU Delft repository (same paper, not the "
                         "publisher's typeset text)",
        url="https://repository.tudelft.nl/file/File_ed8a6bea-6338-4781-b54e-73366ff1d50d",
        read="full",
        locations="Section 2.1: node voltages V_i = |V_i| exp(i theta_i), the injected apparent "
                  "power S_i = V_i (YV)*_i (Eq. 1), and the equations for P_i and Q_i (Eqs. 2 "
                  "and 3); Section 2.2: the three conditions under which they reduce to the DC "
                  "equations (Eq. 4); Section 3.1: the flow on a line is (|S_ik| + |S_ki|)/2 "
                  "(Eq. 7), the losses are known only after the equations are solved and are "
                  "made up by the slack node, the slack node is 'the voltage-controlled node "
                  "with the maximum power output' of its component, the iteration may have no "
                  "solution or diverge; Section 4.1.2: solved with MATPOWER",
        notes="Read in full: all six pages (text, captions, references). What the source states "
              "and what it leaves to its references. Stated: Eqs. 1 to 3; Eq. 7 for the flow on a "
              "line; that there are voltage-controlled nodes and one slack node per component, "
              "which one it is, and that it makes up the losses; that demands have active and "
              "reactive power and supplies active power. Not stated, and what is done here: "
              "(1) which quantities are given at which node. The source names the kinds of node "
              "but does not set the problem out; the reading used is the one its terms mean in "
              "its solver: P and Q given at a node whose voltage is not controlled, P and |V| "
              "given at a voltage-controlled node, V given at the slack node. (2) How Y is made "
              "from the lines (it cites a textbook): here each line is a series admittance "
              "y = 1/(r + ix), Y_ik = -y and Y_ii is the sum over the lines at i, which is the "
              "form its own Eqs. 4 and 5 imply (row sums of B are zero). Line charging, shunts "
              "at nodes and transformers are not modelled; the solver function itself accepts "
              "any admittance matrix. (3) The formula for S_ik: here V_i conj(y (V_i - V_k)), "
              "the power entering the line at i. The source writes the loss on a line as "
              "'S_ik - S_ki', which takes S_ki as the power received; with both measured into "
              "the line, as here, the loss is S_ik + S_ki. (4) The method of solution: the "
              "source says 'iterative process' and uses MATPOWER; here Newton's method from "
              "|V| = 1, angle 0, one iteration per step. (5) Units: none are given for Eqs. 1 "
              "to 3; all quantities are in per unit, |V| = 1 being the nominal voltage as in "
              "the source's condition 3 of Section 2.2. Checked outside the repository: with "
              "the admittance matrices of the IEEE 30-, 118- and 300-bus test cases (the "
              "source's networks: 41, 186 and 411 lines and 189.2, 4242 and 23,525.85 MW of "
              "demand, as it says) the solver function gives the same voltages as PYPOWER, a "
              "port of MATPOWER, to 1e-11 degrees and 1e-13 per unit, with losses of 2.444, "
              "132.863 and 409.526 MW. The test cases are not shipped and that check is not in "
              "the test suite. Only the power flow equations are implemented, not the paper's "
              "cascade model: its AC cascade leaves the reserved loss factor without a value "
              "and does not say by how much supply and demand are reduced when the iteration "
              "fails, and none of its results (all on the IEEE cases and the Polish grid) was "
              "reproduced or attempted. When the iteration does not converge the run ends at "
              "the step limit with converged = 0 and nothing is shed. The equations can have "
              "several solutions; the one found from the flat start is the usual high-voltage "
              "one in every case tested, but this is not guaranteed. No misprint was found.",
    ),
    analytic=("power_flow_two_node_voltage", "power_flow_two_node_limit", "power_flow_lossless_line_angle"),
    verification=tuple(_AC + name for name in (
        *(f"test_two_nodes_give_the_closed_form[{case}]" for case in ("lossless", "resistive", "reactive", "heavy")),
        "test_two_nodes_have_no_solution_beyond_the_loading_limit",
        "test_lossless_line_between_two_held_voltages",
        *(f"test_solution_satisfies_equations_2_and_3_written_out[{seed}]" for seed in (1, 2, 3)),
        "test_solution_agrees_with_an_independent_root_finder",
        "test_losses_are_the_heat_in_the_line_resistances",
        "test_small_injections_tend_to_the_dc_power_flow",
        "test_jacobian_matches_finite_differences",
        "test_slack_node_is_the_controlled_node_with_the_largest_output",
    )),
    notes="A run needs three lists with one value per node: active power, reactive power and "
          "voltage set-points; all in per unit (voltages near 1). Link weights are line "
          "susceptances 1/x. A step is one Newton iteration; a run ends when the equations are "
          "met (usually after 3 to 6 iterations) or at the step limit (50 unless another is "
          "given), which means that no solution was found: see 'converged' in the summary. A network too "
          "large for the linear solver ends the run with 'size-limit' (see the explanation). The "
          "model is deterministic and has no initial condition to choose; realisations of an "
          "ensemble are identical. The per-node table gives voltage magnitude, angle and the "
          "active and reactive power fed in; the per-line table gives the flow of Eq. 7, the "
          "active and reactive power entering the line at each end, and the loss.",
)

FLOWS2_SPECS = (AC_POWER_FLOW,)

#: PM-151 and PM-229: sources read in full; neither states the model the registry row describes
BLOCKED_FLOWS2: dict[str, str] = {
    "PM-151": "Hydraulic network flow: the registry's source (Klise, Bynum, Moriarty, Murray, 'A "
              "software framework for assessing the resilience of drinking water systems to "
              "disasters with an example earthquake case study', Environmental Modelling & "
              "Software 95, 420-431 (2017)) was read in full, in the authors' manuscript "
              "SAND2017-6950J from OSTI (24 pages) and compared with the accepted manuscript at "
              "PubMed Central (PMC6262876); the publisher's copy answered HTTP 403. The paper "
              "describes the software WNTR and an earthquake case study. It does not state the "
              "hydraulic model: no equation for the flow or head loss in a pipe, no mass balance "
              "at a node, no pump curve, no tank equation. Its Section 3.6 says only that 'the "
              "set of nonlinear equations describing network pressures and flows comprising the "
              "hydraulic model ... is solved directly using a Newton-Raphson algorithm' and "
              "refers to the EPANET manual and to the software. What it does print are the "
              "pressure-driven demand of a node (Eq. 10), the leak rate through a hole (Eq. 9), "
              "earthquake attenuation and repair-rate formulas (Eqs. 1-8) and two service "
              "metrics (Eqs. 11-13), none of which is a network model without the hydraulic "
              "equations. The registry's key parameters (pipe resistances, pump curves, tank "
              "levels) are not defined in the text. Building the model would mean taking the "
              "equations from the EPANET manual or the WNTR documentation, which are different "
              "sources. No substitute approved. Nothing was implemented; see REGISTRY_ISSUES "
              "16.D.2.",
    "PM-229": "Macroscopic fundamental diagram: the registry's source (Geroliminis & Daganzo, "
              "'Existence of urban-scale macroscopic fundamental diagrams: some experimental "
              "findings', Transportation Research Part B 42(9), 759-770 (2008)) was read in full, "
              "in the journal's own PDF from the EPFL repository Infoscience; the publisher's "
              "page answered HTTP 403. It is a report of measurements in Yokohama (500 fixed "
              "detectors and 140 taxis, December 2001), not a model. It shows that average flow, "
              "density and speed of a neighbourhood lie on one curve and that the trip completion "
              "rate is proportional to the production (average trip length about 2.3 km), but it "
              "gives no equation for how the number of vehicles changes in time, no formula for "
              "the curve (it is shown as a scatter plot and a 'fitted curve' of unstated form), "
              "and nothing on several regions or transfers between them. For the dynamics it "
              "refers to Daganzo (2005, 2007) and Geroliminis & Daganzo (2007). The registry row "
              "('region-level flow as a function of vehicle accumulation, with transfers between "
              "regions'; key parameters 'regional flow-accumulation curve, boundary capacities') "
              "describes the model of those other papers. No substitute approved. Nothing was "
              "implemented; see REGISTRY_ISSUES 16.D.3.",
}
