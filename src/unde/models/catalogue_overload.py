"""Specifications of explosive percolation (PM-124, engine E10), overload
breakdown in a growing network (PM-189, engine E7) and congestion-aware
routing (PM-156, engine E9).  They are listed in
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    EdgeChoiceRule,
    GrowthOverloadRule,
    ModelSpec,
    PacketRoutingRule,
    ParamSpec,
    SourceRef,
)

_T = "tests/verification/test_batch9_overload.py::"

EXPLOSIVE_PERCOLATION = ModelSpec(
    id="PM-124", name="Explosive percolation", engine="E10",
    summary="Links are added one at a time, each chosen from two random candidates so as to keep "
            "clusters small; the giant cluster then appears much later and almost at once.",
    rule=EdgeChoiceRule(nodes="nodes", selection="selection", candidates=2,
                        lower_exponent="lower_exponent", upper_share="upper_share",
                        resolution="resolution"),
    params=(
        ParamSpec(name="nodes", symbol="n", meaning="number of nodes; the process starts with no links",
                  lower=2.0, default=512_000.0, default_origin="source",
                  default_reason="Fig. 1C caption: 'Typical evolution of C/n for ER, BF and PR, shown "
                                 "for n = 512,000'"),
        ParamSpec(name="selection", symbol="rule", kind="choice",
                  choices=("product", "sum", "bohman-frieze", "random", "max-product", "max-sum"),
                  meaning="which of the two candidate links is added: the one with the smaller product "
                          "(or sum) of the sizes of the two clusters it joins, the first if it joins "
                          "two isolated nodes and otherwise the second (Bohman-Frieze), always the "
                          "first (links added at random, the Erdős–Rényi process), or the one with "
                          "the larger product (or sum)",
                  default="product", default_origin="source",
                  default_reason="third page: 'For concreteness, we present evidence for the so-called "
                                 "product-rule (PR)'; the other rules are the ones the paper names"),
        ParamSpec(name="lower_exponent", symbol="γ", lower=0.0, upper=1.0,
                  meaning="t0 is the last number of links at which the largest cluster is smaller "
                          "than n to the power γ",
                  default=0.5, default_origin="source",
                  default_reason="definition of Δ: 't0 denote the last step for which C < n^(1/2)'"),
        ParamSpec(name="upper_share", symbol="A", lower=0.0, upper=1.0,
                  meaning="t1 is the first number of links at which the largest cluster is larger "
                          "than A n",
                  default=0.5, default_origin="source",
                  default_reason="definition of Δ: 't1 the first step for which C > 0.5n'"),
        ParamSpec(name="resolution", symbol="points", lower=1.0,
                  meaning="number of recorded points per n links added; it only sets how finely the "
                          "curve is recorded, the links are always added one at a time",
                  default=200.0, default_origin="chosen",
                  default_reason="fine enough to draw the curve of Fig. 1C; the source gives no "
                                 "recording interval and the process does not depend on it"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1126/science.1167782",
        implemented_from="Achlioptas, D'Souza, Spencer, 'Explosive percolation in random networks', "
                         "Science 323, 1453 (2009); the published article, read as the copy on the "
                         "second author's university page",
        url="https://mae.engr.ucdavis.edu/dsouza/Pubs/EPScience.pdf", read="full",
        locations="second paragraph (the Erdős–Rényi process: links one by one between two nodes "
                  "picked uniformly at random; C ≈ (4r - 2)n just above r = 1/2); fourth and fifth "
                  "paragraphs and Fig. 1B with its caption (two candidate links per step, the "
                  "Bohman-Frieze rule, the product rule, the sum rule, ties broken arbitrarily); "
                  "the paragraph defining t0, t1 and Δ (Δ > 0.193 n for ER; Δ < 2 n^(2/3) and "
                  "Δ / n^(2/3) → 1 for the product rule; t0/n and t1/n → 0.888...); Fig. 2 caption "
                  "(γ + 1.2 β = 1.3)",
        notes="The three pages of the report were read in full (text and captions; the figures as "
              "far as their captions and the text describe them); the supporting online material "
              "was not obtained. The model has no input network: it builds one from n isolated nodes "
              "(the registry row claims a static network). Points the report leaves open, and what is "
              "done here: (1) a candidate link joins two different nodes chosen uniformly at random; "
              "the same pair can be drawn again, and a link inside one cluster or between nodes "
              "already linked is added like any other and changes no cluster; (2) for a candidate "
              "with both ends in one cluster the product (sum) is that of the cluster's size with "
              "itself; (3) the report breaks ties 'arbitrarily': here the first candidate drawn is "
              "kept; (4) the run ends when all nodes form one cluster, or at the time limit, given "
              "in links per node. With these readings the report's numbers are reproduced: "
              "t1/n = 0.888 and Δ / n^(2/3) between 1.2 and 1.4 (below 2, falling with n) for the "
              "product rule, and Δ/n above 0.193, falling towards it with n, for random links. Δ / "
              "n^(2/3) is still 1.20 at four million nodes, so the limit 1 the report expects was "
              "not confirmed or refuted. The scaling relation γ + 1.2 β = 1.3 was not tested. For the "
              "Bohman-Frieze rule, implemented as stated, Δ/n is 0.182 at a million nodes where "
              "Fig. 2A shows about 0.204 (REGISTRY_ISSUES 12.F.2); this is not asserted. The "
              "'max' rules are the report's remark that the same criterion can be used to "
              "accelerate percolation.",
    ),
    analytic=("random_links_largest_share", "explosive_percolation_reported"),
    verification=(
        _T + "test_choice_process_matches_exact_enumeration[product]",
        _T + "test_choice_process_matches_exact_enumeration[sum]",
        _T + "test_choice_process_matches_exact_enumeration[bohman-frieze]",
        _T + "test_choice_process_matches_exact_enumeration[random]",
        _T + "test_choice_process_matches_exact_enumeration[max-product]",
        _T + "test_choice_process_matches_exact_enumeration[max-sum]",
        _T + "test_choice_rules_differ_as_the_report_says",
        _T + "test_random_links_follow_the_erdos_renyi_curve",
        _T + "test_product_rule_window_and_threshold_of_the_report",
        _T + "test_random_links_window_of_the_report",
    ),
)

GROWTH_OVERLOAD = ModelSpec(
    id="PM-189", name="Overload breakdown in evolving networks", engine="E7",
    summary="A network grows by preferential attachment; a node through which too many shortest paths "
            "run loses all its links, which shifts load onto others and can break the network up.",
    rule=GrowthOverloadRule(initial_nodes="initial_nodes", links_per_node="links_per_node",
                            attachment="attachment", max_load="max_load",
                            max_load_per_node="max_load_per_node"),
    params=(
        ParamSpec(name="initial_nodes", symbol="m0", meaning="number of nodes at the start, without links",
                  lower=1.0, default=24.0, default_origin="source",
                  default_reason="Fig. 1 caption: 'm0/2 = m = 12'"),
        ParamSpec(name="links_per_node", symbol="m", meaning="number of links each new node attaches, "
                  "one per time step", lower=1.0, default=12.0, default_origin="source",
                  default_reason="Fig. 1 caption: 'm0/2 = m = 12'"),
        ParamSpec(name="attachment", symbol="attachment", kind="choice", choices=("preferential", "random"),
                  meaning="how a new node chooses the node it links to: with probability proportional "
                          "to degree + 1 (Eq. 1), or uniformly (P_u = 1/N)",
                  default="preferential", default_origin="source",
                  default_reason="Sec. II A, Eq. (1); the random alternative is the one of Sec. III, Fig. 3"),
        ParamSpec(name="max_load", symbol="C_B^max", lower=0.0,
                  meaning="load (betweenness) above which a node breaks, the part that does not depend "
                          "on the size of the network",
                  default=700.0, default_origin="source",
                  default_reason="Fig. 1 caption: 'the ECA case with C_B^max = 700'"),
        ParamSpec(name="max_load_per_node", symbol="c_B^max", lower=0.0,
                  meaning="part of the load limit that grows with the network: the limit is "
                          "C_B^max + c_B^max N(t), N(t) = m0 + t/m",
                  default=0.0, default_origin="source",
                  default_reason="Sec. II B: the limit is constant in the ECA case, which is the case of "
                                 "the other defaults; the ICA case of Figs. 5 and 6 is C_B^max = 0, "
                                 "c_B^max = 5"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.65.066109",
        implemented_from="Holme, Kim, 'Vertex overload breakdown in evolving networks', Phys. Rev. E 65, "
                         "066109 (2002); read as the authors' arXiv version cond-mat/0204120v1 (same paper)",
        url="https://arxiv.org/abs/cond-mat/0204120", read="full",
        locations="Sec. II A (growth: m0 nodes and no links at the start, one node with m links "
                  "attached iteratively, Eq. (1), time counted in added links); Sec. II B (load = "
                  "betweenness, Eq. (2); Eqs. (3)-(5): a fixed capacity is a constant C_B^max in the "
                  "ECA case and C_B^max(N) = N c_B^max in the ICA case; an overloaded node loses all "
                  "its links but stays, loads are recalculated and the removal iterated); Sec. II C "
                  "(S, L, Eq. (7)); Sec. III with Figs. 1 to 4 and captions; Sec. IV with Figs. 5 to "
                  "9, Eqs. (8)-(10)",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text; all of "
              "it. The model has no input network: it grows one (the registry row claims static and "
              "adaptive networks). What the paper leaves to the reader, and what is done here: "
              "(1) when loads are checked: after every added link (the paper counts time in links, "
              "says a new node 'becomes overloaded when it attaches its last edge', and this reading "
              "gives its Fig. 1 maxima; a check only after each node's last link gives a largest "
              "component above 200 where the paper has 159); (2) betweenness counts ordered pairs, "
              "so a pair counts twice: this is what the paper's examples m(m - 1) and s^2/2 use; "
              "(3) a node breaks when its load is greater than the limit, not when equal; (4) all "
              "nodes above the limit lose their links together, then loads are recalculated "
              "('remove edges of newly overloaded vertices'); (5) a new node chooses among the nodes "
              "it is not linked to at that moment, itself excluded, with the weights of Eq. (1); a "
              "node that broke keeps attaching its remaining links; (6) in the ICA case the limit "
              "is c_B^max (m0 + t/m) with the paper's N(t) = m0 + t/m, which is not a whole number "
              "between arrivals. The two cases of the paper are one rule here: the limit is "
              "C_B^max + c_B^max N(t); ECA is c_B^max = 0, ICA is C_B^max = 0. Eq. (7) is "
              "implemented as printed (mean of 1/d over ordered pairs); the maxima the paper prints "
              "(0.2914, 0.2929, 0.2170) are half of what this gives, as if every pair were summed "
              "once and divided by N(N - 1). Eq. (10) defines the giant-component criterion on "
              "3 m0 <= N(t) <= 6 m0 with N(t) = m0 + t/m, which for m = 12 is 576 <= t <= 1440, "
              "while the caption of Fig. 7 gives 864 <= t <= 1728 for the same criterion; the "
              "criterion is not built in, the series of S lets either be applied. Reproduced "
              "(REGISTRY_ISSUES 12.F.3): the maxima and times of Fig. 1 and the maxima of Fig. 3 lie "
              "within the spread of runs; the share of ICA runs that form a giant component "
              "(Fig. 9) for m = 6 and 8. Not reproduced: after the final break-up the paper's "
              "Fig. 1 shows the number of links rising steadily to about 290 at t = 7000 and a mean "
              "time of 5.8 between breakdowns; here the links stay near 110 at t = 7000 (six runs: "
              "76 to 147) and the mean time between broken nodes is 6.9 (6.3 to 7.5). Fig. 9 at "
              "m = 10, 11, 12 (about 0.80, 0.55, 0.20) is not matched either (0.65, 0.40, 0.135 "
              "here), nor are the printed maxima of the mean inverse distance. These numbers are "
              "not asserted in the tests. Removing only the most loaded node at a time, which the "
              "paper does not describe, would fit the late stage of Fig. 1 better (12.F.3); it is "
              "not implemented.",
    ),
    analytic=("overload_star_load", "overload_minimum_largest_load"),
    verification=(
        _T + "test_load_is_betweenness_over_ordered_pairs",
        _T + "test_attachment_follows_eq_1",
        _T + "test_growth_without_overload_and_an_exact_breakdown_cycle",
        _T + "test_fig_1_maxima_and_times_lie_within_the_spread_of_runs[preferential]",
        _T + "test_fig_1_maxima_and_times_lie_within_the_spread_of_runs[random]",
        _T + "test_giant_component_share_of_fig_9[m=6]",
        _T + "test_giant_component_share_of_fig_9[m=8]",
    ),
)

CONGESTION_ROUTING = ModelSpec(
    id="PM-156", name="Congestion-aware routing", engine="E9",
    summary="Packets travel towards random destinations; each node passes one packet per step to the "
            "neighbour that best combines a short way to the destination with a short queue.",
    rule=PacketRoutingRule(rate="rate", awareness="awareness"),
    params=(
        ParamSpec(name="rate", symbol="p", meaning="number of packets created per time step, each with "
                  "a random source and a random destination", unit="packets per step", lower=1.0,
                  default=13.0, default_origin="source",
                  default_reason="Fig. 1(c),(d), Fig. 3 and Fig. 4: p = 13 with h = 0.85, a congested "
                                 "case on the source's network of 11 174 nodes; where congestion "
                                 "starts depends on the network"),
        ParamSpec(name="awareness", symbol="h", lower=0.0, upper=1.0,
                  meaning="weight of the distance to the destination against the queue of the next "
                          "node: 1 routes by distance alone, smaller values avoid busy nodes",
                  default=0.85, default_origin="source",
                  default_reason="Fig. 1(c),(d), Fig. 3 and Fig. 4: 'the traffic-aware routing with "
                                 "h = 0.85'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1209/epl/i2005-10080-8",
        implemented_from="Echenique, Gómez-Gardeñes, Moreno, 'Dynamics of jamming transitions in complex "
                         "networks', Europhys. Lett. 71, 325 (2005); read as the authors' arXiv version "
                         "cond-mat/0412053v1 (2 December 2004, same paper)",
        url="https://arxiv.org/abs/cond-mat/0412053", read="full",
        locations="second page, 'The model is defined as follows' to Eq. (1): p packets per time step "
                  "with random source and destination, one packet sent per node per time step, queue "
                  "c_i, effective distance δ_i = h d_i + (1 - h) c_i, the packet goes through the "
                  "neighbour that minimises it; A(t), the packets that have not arrived; Eq. (2), the "
                  "order parameter ρ; Figs. 1 and 2 with captions (p_c = 3 for h = 1, p_c ≈ 9 for "
                  "h ≠ 1); third page: a neighbour with c_i - c_min > 2h/(1 - h) is never used; "
                  "Figs. 3 and 4",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text; all five "
              "pages. The source states the rule in one paragraph and leaves these points open; what "
              "is done here: (1) source and destination of a packet are two different nodes, each "
              "uniform; (2) a node sends the packet that has waited longest (the source says only "
              "that a node sends one packet per step); (3) all nodes choose at the same moment from "
              "the queue lengths after the step's packets have been created, a queue counting every "
              "packet waiting there, and all packets then move together; (4) among neighbours with "
              "the same effective distance one is drawn at random; (5) Eq. (1) is applied to every "
              "neighbour, the destination included (d = 0), so with h < 1 a packet can pass by a "
              "destination whose queue is long; (6) a packet leaves when it arrives at its "
              "destination; (7) p is a whole number (the source uses 3, 4, 8, 13). The order "
              "parameter reported is Eq. (2) taken over the second half of the run (the source "
              "gives no observation time). The network must be connected. With these readings the "
              "source's results were reproduced on the network it used, taken from the SNAP "
              "collection (oregon1_010526, autonomous systems seen from the Oregon route server, "
              "11 174 nodes, 23 409 links; the source dates its copy one day earlier); that file is "
              "not part of this library, so these runs are recorded in REGISTRY_ISSUES 12.F.5 and "
              "are not among the tests: for h = 1 no congestion at p = 3 and ρ = 0.072, 0.12, 0.27, "
              "0.46, 0.59 at p = 4, 5, 10, 20, 30 (the source: p_c = 3 and, read from its Fig. 2, "
              "about 0.10, 0.26, 0.45, 0.60 at 5, 10, 20, 30); for h = 0.85 no congestion at p = 8 "
              "in 40 000 steps, slowly growing congestion at p = 9, and ρ = 0.75 at p = 10 (the "
              "source: p_c ≈ 9 with a jump of ρ to about 0.6). The threshold for h = 1 is the rate "
              "at which the busiest node has to send more than one packet per step (own remark, "
              "exact for this rule): 3.11 on that network. Misprints or inconsistencies seen in the "
              "source: the axis of Fig. 1(c) is labelled A x 10^5, but with p = 13 only 78 000 "
              "packets exist by t = 6000; the panel agrees with Fig. 1(d) and with this "
              "implementation if the factor is 10^4. Fig. 4 (stated for h = 0.85, p = 13) shows A "
              "turning steep near t = 25 000, where Fig. 1(c), for the same parameters, shows it "
              "near t = 3000; here p = 13 gives the latter and p = 9 a curve like Fig. 4. Not "
              "implemented: the clusters of 'impermeable' nodes of Fig. 4.",
    ),
    analytic=("routing_sending_shares", "routing_distance_only_threshold",
              "routing_distance_only_order_parameter"),
    verification=(
        _T + "test_next_hop_minimises_eq_1",
        _T + "test_sending_shares_and_threshold_for_distance_only_routing",
        _T + "test_star_has_an_exact_order_parameter[1.0]",
        _T + "test_star_has_an_exact_order_parameter[0.85]",
        _T + "test_congestion_sets_in_at_the_computed_threshold",
    ),
)

OVERLOAD_SPECS: tuple[ModelSpec, ...] = (EXPLOSIVE_PERCOLATION, GROWTH_OVERLOAD, CONGESTION_ROUTING)
