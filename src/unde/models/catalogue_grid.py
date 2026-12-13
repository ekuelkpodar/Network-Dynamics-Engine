"""Spec of the power dispatch cascade, the fast dynamics of the OPA blackout
model (PM-081, engine E7), and the reasons why two further models of the same
work package, the hidden failure model (PM-127) and the Manchester model
(PM-128), are not implemented.

Kept in a module of its own; :mod:`unde.models.catalogue` lists them with the
others.
"""

from __future__ import annotations

from ..spec import DispatchCascadeRule, ModelSpec, ParamSpec, SourceRef

_OPA = "tests/verification/test_e7_dispatch_cascade.py::"

OPA_CASCADE = ModelSpec(
    id="PM-081", name="OPA power grid", engine="E7",
    summary="A power transmission network of generators, loads and lines. An operator serves as "
            "much of the demand as the generators and the line limits allow. Lines that end up "
            "at their limit can go out of service; the power is then dispatched again on what "
            "is left, which can overload further lines. The blackout is measured by the share "
            "of the demand that is not served and by the number of lines lost.",
    rule=DispatchCascadeRule(capacity="capacity", demand="demand", level="level", limit="limit",
                             outage="p1", spread="gamma", margin="margin", price="W"),
    params=(
        ParamSpec(name="capacity", symbol="Pmax", source_symbol="P_i^max", kind="vector", lower=0.0,
                  meaning="largest power each node can generate, one value per node in node order; "
                          "0 for a node without a generator"),
        ParamSpec(name="demand", symbol="", kind="vector", lower=0.0,
                  meaning="how the total demand is divided over the nodes, one value per node in "
                          "node order; 0 for a node without load. Only the proportions count: the "
                          "total is set by 'level'"),
        ParamSpec(name="limit", symbol="Fmax", source_symbol="F_ij^max", kind="vector",
                  meaning="largest power flow each line can carry, one value per line in the "
                          "order of the line list (lower node number first, sorted by both "
                          "ends); a single value applies to all lines"),
        ParamSpec(name="level", symbol="PD/PC", source_symbol="P_D/P_C",
                  meaning="total power demand as a multiple of the total generation limit (the "
                          "sum of 'capacity')", lower=0.0, default=0.87, default_origin="source",
                  default_reason="Table I: load 74 at each of the 370 load nodes and generator "
                                 "limit 2623.9 at each of the 12 generators of the 382-node tree "
                                 "give 370 × 74 / (12 × 2623.9) = 0.870, the low-demand case of "
                                 "Figs. 3 and 4 (whose captions call it 0.3; see the notes). "
                                 "The source then scans the level from 0.75 to 1.75 (Fig. 5)"),
        ParamSpec(name="p1", symbol="p₁", source_symbol="p_1",
                  meaning="probability that an overloaded line goes out of service, tested once "
                          "after every dispatch in which it is overloaded", lower=0.0, upper=1.0,
                  default=1.0, default_origin="source",
                  default_reason="Sec. IV: 'We have done the calculation for p1 = 1. That is, all "
                                 "overloaded lines suffer outages' (Figs. 5, 9, 10; Fig. 11 also "
                                 "shows 0.1 and 0)"),
        ParamSpec(name="gamma", symbol="γ",
                  meaning="load fluctuation: every node's demand is multiplied once, at the "
                          "start, by an independent random number between 2 − γ and γ. 1: no "
                          "fluctuation", lower=1.0, upper=2.0, default=1.0, default_origin="source",
                  default_reason="Sec. III: 'without load fluctuations so that γ = 1', the "
                                 "setting of Secs. III and IV (Sec. V uses 1.9)"),
        ParamSpec(name="margin", symbol="",
                  meaning="a line counts as overloaded when its flow is within this share of its "
                          "limit", lower=0.0, upper=1.0, default=0.01, default_origin="source",
                  default_reason="Sec. II: 'We consider that a line is overloaded if the power "
                                 "flow through this line is within 1% of F_ij^max'"),
        ParamSpec(name="W", symbol="W", meaning="price of a unit of load that is not served, in "
                  "units of the cost of generating it. Above 1 the dispatch serves as much load "
                  "as it can; below 1 it serves none", lower=0.0, default=100.0,
                  default_origin="source",
                  default_reason="Sec. II: 'we set up a high price for load shed by setting "
                                 "W = 100'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1063/1.1505810",
        implemented_from="Carreras, Lynch, Dobson, Newman, 'Critical points and transitions in an "
                         "electric power transmission model for cascading failure blackouts', "
                         "Chaos 12(4), 985-994 (2002); the published article (journal pages "
                         "985-994) from the University of Wisconsin repository MINDS@UW",
        url="https://minds.wisconsin.edu/bitstream/1793/10882/1/file_1.pdf", read="full",
        locations="Sec. II: nodes, lines, the DC power flow Eq. (1), the cost function Eq. (2) "
                  "with W = 100 and its four constraints, the loading M_ij Eq. (3), the 1% "
                  "overload rule, the outage probability p1 and the repetition of the dispatch; "
                  "Sec. III: the tree networks (Fig. 1), Table I, the load fluctuation γ, the "
                  "low-demand solution (Figs. 3, 4) and Eq. (4); Sec. IV: the two transitions "
                  "(Fig. 5), the bands of solutions (Figs. 9, 10), the dependence on p1 "
                  "(Fig. 11), the remark on the numerical method; Sec. V: load fluctuations by "
                  "region and the random line failure p0; Sec. VI: IEEE 118-bus network; "
                  "Appendix: Eqs. (A1), (A2)",
        notes="Read in full: all ten journal pages (text, Table I, captions, appendix, references); "
              "Figs. 1, 3, 5 and 11 were also read as images. The file is the published article "
              "as deposited by an author's university, not a preprint. What the paper defines, "
              "and what is implemented, is the fast cascade on a fixed network; the paper says "
              "so itself ('we assume a fixed network and only study the fast dynamics of the "
              "model of Refs. 9-11'). The registry row describes the full OPA model with slow "
              "load growth and line upgrades ('load growth, line limits, outage and upgrade "
              "rules', adaptive substrate); those are in the papers this one cites as Refs. "
              "9-11, which were not read, and are not implemented. "
              "Corrected or completed from the paper's own text: (1) Eq. (2) is printed as "
              "Cost = sum over generators of P_i - W x sum over loads of P_j with loads "
              "negative (P_j <= 0). Minimising that as printed rewards shedding: it would "
              "serve no load at all. The text says W = 100 is 'a high price for load shed' "
              "and all results have load shed only when it cannot be avoided, so the cost "
              "implemented is generation + W x (demand - served load). (2) The constraints "
              "list P_j <= 0 for loads but not that a load cannot be served more than it "
              "demands; that bound is implemented. "
              "Left open by the paper, and what is done here: (3) the least-cost dispatch is "
              "often not unique, and the paper says that its solutions above the line-limit "
              "transition 'may depend on the numerical method' (it used the simplex routine "
              "of Numerical Recipes). Here the vertex returned by the HiGHS dual simplex "
              "method is used. The load shed by one dispatch is the same for every optimum; "
              "which lines are at their limit, and so the outages, are not. (4) An outage is "
              "modelled in the paper by multiplying the line's impedance by a large number "
              "and dividing its limit by another, 'so that there is practically no power flow "
              "through this line'; the two numbers are not given. Here the line is removed, "
              "the limit of that procedure, and parts of the network that become separated "
              "are dispatched each with its own balance. (5) The distribution of the load "
              "fluctuation r, '2 - γ <= r <= γ', is not named; uniform is used. The paper's "
              "formula for the resulting spread of the total demand, (γ - 1)/(2 sqrt(N_F)) "
              "P_D, would follow from a standard deviation of r of (γ - 1)/2, while a uniform "
              "r has (γ - 1)/sqrt(3). The paper prints the range of γ as 0 to 2; below 1 the "
              "interval is empty, so 1 to 2 is accepted. "
              "Not implemented because the paper does not state them in full: the grouping "
              "of nodes into regions that fluctuate together (Sec. V; the regions are not "
              "given), the random line failure with probability p0 = 1e-4 (Sec. V; one "
              "sentence, without saying when a line is tested), and the IEEE 118-bus case "
              "(Sec. VI; its data are not in the paper). The probability distributions of "
              "blackout size of Figs. 12, 13 and 16 were therefore not reproduced and no "
              "test asserts them. "
              "Reproduced on the 382-node tree with the data of Table I (see the tests): the "
              "loading 0.601 of every line outside the ring of generators and ten generators "
              "at their limit, one reduced, one idle (Figs. 3, 4 and the text); no load shed "
              "up to P_D/P_C = 1 and the share 1 - P_C/P_D above (Fig. 5); the line-limit "
              "transition, at 1.445 when a line must reach its limit (the paper: 1.45) and "
              "at 1.431 with the 1% rule as stated; a jump of the load shed there to 0.92 to "
              "0.94 with p1 = 1 (Fig. 5: about 0.85 to 0.92), to 0.65 with p1 = 0.1 (standard "
              "deviation over runs 0.03) "
              "(Fig. 11: about 0.62 to 0.75) and none with p1 = 0 (0.42 at 1.73, as in Fig. "
              "11). Not reproduced: the number of line outages above the transition, 324 to "
              "346 here against about 150 to 170 in Fig. 5; it depends on which loads the "
              "solver sheds (point 3). "
              "Misprints and inconsistencies found: the captions of Figs. 3 and 4 give "
              "P_D/P_C = 0.3 for the low-demand case, but the loading 0.601 and the pattern "
              "of generator outputs they show are those of the loads of Table I, P_D/P_C = "
              "0.870 (at 0.3 the loading would be 0.207 and four generators would run); "
              "Eq. (4) gives the line flow for generation k = 4 only (it halves the flow per "
              "generation, while a line feeds 2^(n-k+1) - 1 loads; the line limits of Table I "
              "follow the exact count); Table I lists the largest network as 384 nodes (382 "
              "everywhere else).",
    ),
    analytic=("dispatch_shed_at_generation_limit", "dispatch_tree_line_flow",
              "dispatch_tree_line_flow_as_printed", "dispatch_tree_line_limit_level"),
    verification=tuple(_OPA + name for name in (
        *(f"test_dispatch_serves_the_maximum_flow_on_a_tree[{k}]" for k in range(8)),
        *(f"test_dispatch_matches_a_second_formulation_on_a_network_with_loops[{k}]"
          for k in range(6)),
        "test_triangle_worked_by_hand",
        "test_outage_probability_on_the_triangle",
        "test_load_fluctuation_is_uniform_between_two_minus_gamma_and_gamma",
        *(f"test_tree_network_is_the_one_of_figure_1_and_table_1[{g}]" for g in (4, 5, 6, 7)),
        "test_low_demand_solution_of_the_382_node_tree",
        *(f"test_line_flows_of_the_tree_at_low_demand[{g}]" for g in (4, 5, 6, 7)),
        "test_first_transition_is_at_the_generation_limit",
        "test_second_transition_is_at_the_line_limits",
        "test_outage_probability_sets_the_size_of_the_jump",
    )),
    notes="Needs no time limit: a run ends with the first dispatch after which no line goes "
          "out, after at most one round per line. No initial nodes: the run is set by the "
          "parameters. Three parameters have no default and must be given: the generation "
          "limit and the demand share of every node, and the limit of every line (in the order "
          "of the line list: lower node number first, sorted by both ends). Link weights are "
          "line susceptances (1 without weights). The source's tree networks with the data of "
          "its Table I are built by unde.engines.e7_dispatch.tree_case(generations), which "
          "returns the network and these parameters. With γ = 1 and p1 = 0 or 1 the run is "
          "deterministic and the seed changes nothing. Each round solves one linear programme "
          "with three unknowns per node (under 10 ms for 382 nodes).",
)

GRID_SPECS = (OPA_CASCADE,)

_REVIEW = ("Guo, Sun, Su, Simunovic, 'A review on simulation models of cascading failures in power "
           "systems', iEnergy vol. 2 (December 2023)")
_REVIEW_READ = ("The publisher's file (IEEE Xplore) answered a plain request with HTTP 418; the "
                "authors' accepted manuscript at OSTI (osti.gov/biblio/2336649, 20 pages, the same "
                "paper) was read instead. Its body has no text layer; Sections 3.1.1 to 3.1.3 and "
                "Table 2 were read from the page images. ")

#: PM-127 and PM-128: the registry's source is a review that does not state the rules
BLOCKED_GRID: dict[str, str] = {
    "PM-127": "Hidden failure model: the registry's source is a review, " + _REVIEW + ". "
              + _REVIEW_READ +
              "Its Section 3.1.3 gives the model one paragraph: lines connected to a tripped line "
              "are 'exposed' and can trip incorrectly with a probability that is 'quite low' while "
              "the line flow is below the limit, rises linearly between the limit and 1.4 times "
              "the limit and is constant at 'its maximum value' above; an exposed line that has "
              "tripped once by hidden failure does not do so again; the model is 'based on the DC "
              "OPF method'. No number is given for the low or the maximum probability, and the "
              "dispatch, the initial event, the treatment of overloaded lines, the load shedding "
              "and the order of events are not stated: for these the review points to its "
              "references 33-36 (Chen, Thorp and Dobson 2005 and others), which are different "
              "papers and not approved as sources. The rules are not stated in full in the "
              "registry's source, so nothing was implemented; see REGISTRY_ISSUES 16.E.2.",
    "PM-128": "Manchester model: the registry's source is a review, " + _REVIEW + ". "
              + _REVIEW_READ +
              "Its Section 3.1.2 gives the model four sentences: it computes the expected cost of "
              "unscheduled outages, is based on AC power flow, and models hidden failures, "
              "generator instability and weather by 'different failure probabilities'. No "
              "equation, rule, sequence of steps or number is given; the review points to its "
              "references 31 and 32, which are different papers and not approved as sources. The "
              "row also needs an AC power flow, of which the review states nothing. Nothing was "
              "implemented; see REGISTRY_ISSUES 16.E.3.",
}
