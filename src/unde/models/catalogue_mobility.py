"""Specifications of exploration and preferential return (PM-250, engine E9),
payment-system gridlock (PM-255, engine E9) and the Bornholdt-Rohlf adaptive
threshold network (PM-211, engine E1).  They are listed in
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    ActivityRewiringRule,
    ExplorationReturnRule,
    ModelSpec,
    ParamSpec,
    PaymentQueueRule,
    SourceRef,
)

_T = "tests/verification/test_batch10_mobility.py::"

EXPLORATION_RETURN = ModelSpec(
    id="PM-250", name="Exploration and preferential return", engine="E9",
    summary="One person moves between locations: with a probability that falls as more locations are "
            "known it explores a new one, otherwise it returns to a known one in proportion to its "
            "earlier visits.",
    rule=ExplorationReturnRule(rho="rho", gamma="gamma", jump_exponent="jump_exponent",
                               wait_exponent="wait_exponent"),
    params=(
        ParamSpec(name="rho", symbol="ρ", lower=0.0, upper=1.0,
                  meaning="probability that the first move explores; with S locations known a move "
                          "explores with probability ρ S^-γ",
                  default=0.1, default_origin="source",
                  default_reason="Fig. 4(c) caption: 'the IM model using α = 0.75, β = 0.6, γ = 0.2 "
                                 "and ρ = 0.1'; also Fig. 1(d). The mean measured for phone users is "
                                 "0.6 (Fig. 3c)"),
        ParamSpec(name="gamma", symbol="γ", lower=0.0,
                  meaning="how fast the tendency to explore falls with the number S of known "
                          "locations (exponent of S)",
                  default=0.2, default_origin="source",
                  default_reason="Fig. 4(c) caption and Fig. 1(d): γ = 0.2; measured for phone users: "
                                 "0.21 ± 0.02 (Fig. 3a)"),
        ParamSpec(name="jump_exponent", symbol="α", lower=0.0,
                  meaning="exponent of the jump lengths of exploring moves: their density falls as "
                          "Δr^-(1+α) for Δr >= 1",
                  default=0.75, default_origin="source",
                  default_reason="Fig. 4(c) caption: α = 0.75 (Fig. 1(d) uses 0.5; measured: "
                                 "0.55 ± 0.05)"),
        ParamSpec(name="wait_exponent", symbol="β", lower=0.0,
                  meaning="exponent of the waiting times between moves: their density falls as "
                          "Δt^-(1+β) for Δt >= 1",
                  default=0.6, default_origin="source",
                  default_reason="Fig. 4(c) caption: β = 0.6 (measured: 0.8 ± 0.1)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nphys1760",
        implemented_from="Song, Koren, Wang, Barabási, 'Modelling the scaling properties of human "
                         "mobility', Nature Physics 6, 818 (2010); read as the authors' arXiv version "
                         "1010.0436v1 (same paper, main text of 15 pages; the Supplementary Material "
                         "it cites is not part of the arXiv file and was not read)",
        url="https://arxiv.org/abs/1010.0436", read="full",
        locations="'Generic Mechanisms and Individual Mobility Model': the individual starts at a "
                  "preferred location, waits Δt drawn from P(Δt), then (i) with probability "
                  "P_new = ρ S^-γ (Eq. 3) moves to a new location at a distance Δr drawn from P(Δr) "
                  "in a random direction, S becoming S + 1, or (ii) returns to a visited location i "
                  "with probability Π_i = f_i, its share of the visits (Eq. 4); Fig. 2 and caption; "
                  "'Model Predictions': S ~ n^(1/(1+γ)), μ = β/(1+γ) (Eq. 5), ζ = 1 + γ for γ > 0 and "
                  "1 - ρ for γ = 0 (Eq. 6); Fig. 1(d),(e) and Fig. 4(c),(d) captions (parameter "
                  "values of the simulations); first page: P(Δr) ~ |Δr|^-(1+α), P(Δt) ~ |Δt|^-(1+β)",
        notes="The model is one individual in the plane; there is no network, and the registry's "
              "claim of static and temporal networks is not something the source defines. One run "
              "is one individual; an ensemble is a population of independent individuals. Left "
              "open by the main text, and what is done: (1) the waiting-time and jump-length "
              "densities are given by their exponents only; pure power laws above 1 are used "
              "(β x^-(1+β) and α x^-(1+α) for x >= 1), which sets the units of time and length, and "
              "no upper cut-off (the data have cut-offs at 17 hours and 100 km; the model figures "
              "state none). (2) A return can choose the location where the individual already is "
              "(Eq. 4 is applied to all S visited locations); the move then changes nothing but the "
              "visit count. (3) The starting location counts as one visit. (4) The jump of an "
              "exploring move starts from the current location (Fig. 2 caption: 'at distance Δr "
              "from its current location'). Results (5) and (6) do not depend on points (1) and "
              "(4); with these readings both are reproduced (see the tests). The exponents are "
              "reached slowly when ρ S^-γ is not small: with ρ = 0.6 and 10^6 moves the rank "
              "exponent measured was 0.9 to 1.0 instead of 1.2, because the growth of a location's "
              "visits is slowed by the factor 1 - ρ S^-γ that the source's argument drops; with the "
              "source's simulation value ρ = 0.1 it was 1.16 to 1.19, depending on the ranks fitted. The source uses ζ in Eq. (6) and δ in "
              "Eq. (2) and in the text for the same exponent (the Zipf exponent of visits). Not "
              "implemented: the mean square displacement of Eq. (7) (its derivation is in the "
              "supplement), the 'democratic' comparison model of Fig. 1(e), and the daily and "
              "weekly modulation the source names as an extension. The radius of gyration reported "
              "counts every move once (root mean square distance of the visits from their centre); "
              "the source does not define it for the model.",
    ),
    analytic=("exploration_return_locations_distribution", "exploration_return_mean_locations",
              "exploration_return_exponents"),
    verification=(
        _T + "test_number_of_locations_follows_the_exact_chain",
        _T + "test_first_moves_match_exact_enumeration",
        _T + "test_waiting_times_and_jump_lengths_are_power_laws",
        _T + "test_visit_rank_exponent_of_eq_6[gamma=0.2]",
        _T + "test_visit_rank_exponent_of_eq_6[gamma=0]",
        _T + "test_locations_grow_in_time_with_the_exponent_of_eq_5[beta=0.6]",
        _T + "test_locations_grow_in_time_with_the_exponent_of_eq_5[beta=0.4]",
    ),
)

PAYMENT_GRIDLOCK = ModelSpec(
    id="PM-255", name="Payment-system gridlock", engine="E9",
    summary="Banks pass unit payments to their neighbours as their customers instruct; a bank without "
            "funds queues the instructions, and an incoming payment releases them in cascades.",
    rule=PaymentQueueRule(liquidity="liquidity", deposits_per_link="deposits_per_link"),
    params=(
        ParamSpec(name="liquidity", symbol="l", lower=0.0,
                  meaning="liquidity factor: a bank with k neighbours starts with a balance of "
                          "l x sqrt(k) payment units (a fractional part is one more unit with that "
                          "probability)", unit="payment units",
                  default=1.0, default_origin="source",
                  default_reason="Sec. 4.1 and Fig. 2: 'the growth of payment queues ... for l = 1'; "
                                 "also Figs. 6, 9, 11, 16, 19. The source scans l from 0.1 to 250"),
        ParamSpec(name="deposits_per_link", symbol="d0", lower=1.0,
                  meaning="initial deposits of a bank per neighbour, in payment units; every unit "
                          "turns into a payment instruction at the rate 1/d0, so that every link "
                          "carries one payment in each direction per unit of time on average",
                  unit="payment units",
                  default=10_000.0, default_origin="source",
                  default_reason="Sec. 4: 'A d0 value of 10000 was used in the main simulations' with "
                                 "'p_e d0 = 1, so that λ_i = k_i'; the sensitivity study uses 1000"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.physa.2007.05.061",
        implemented_from="Beyeler, Glass, Bech, Soramäki, 'Congestion and cascades in payment systems', "
                         "Physica A 384, 693 (2007); read as the authors' working-paper version of the "
                         "same paper, Federal Reserve Bank of New York Staff Report no. 259 (September "
                         "2006)",
        url="https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr259.pdf",
        read="full",
        locations="Sec. 2.1, Eqs. (1)-(3): deposits D_i, balance B_i, queue Q_i; banks settle whenever "
                  "they have funds, queue otherwise, and use funds received to settle queued "
                  "instructions at once; Sec. 2.3, Eqs. (10)-(12): instruction rate λ_i D_i(t)/D_i(0), "
                  "D_i(0) = d0 k_i, destination equally likely any of the k_i neighbours, "
                  "B_i(0) = l (D_i(0)/d0)^(1/2), footnote 3 (whole balances without a market, the "
                  "fractional part a probability); Sec. 3, Eqs. (13)-(18): P(E), <L> = 1/P(E) - 1; "
                  "Sec. 4 (d0 = 10000, p_e d0 = 1, 200 banks and 580 links) and Sec. 4.1; Appendix A, "
                  "Eq. (A.1); Appendix B, steps 2a, 2b, 2d, 2e and the remark on drawing the receiver "
                  "of a queued instruction when it is paid",
        notes="All 39 pages of the staff report were read (text, appendices, figure captions); the "
              "journal text was not obtained, so differences between the two versions are not "
              "known. Implemented: the 'primitive payment system' of Sec. 2.1 and 2.3, which is "
              "what the registry row describes. Not implemented: the diffusive liquidity market of "
              "Sec. 2.2 (conductance c; the source solves it with a semi-implicit scheme whose step "
              "control Appendix B only outlines) and the source's network generator (Appendix B, "
              "step 1: a growth rule with a 'sampled' number of initial connections whose "
              "distribution is not given), so the source's own network of 200 banks cannot be "
              "rebuilt; the model runs on any undirected network without isolated nodes. The rule "
              "itself is stated in full. Points fixed here: the length of a settlement cascade is "
              "the number of queued instructions released after one instruction that was paid on "
              "arrival, and the mean is taken over all such instructions, those releasing none "
              "included: this is the quantity for which Eq. (16) is a balance of queued and "
              "released instructions. Eq. (18), a geometric law on lengths h > 0 with mean 1/P(E), "
              "disagrees with Eq. (16) by one; Eq. (16) is used. Summaries are taken over the "
              "second half of a run (the source collects statistics 'after' a quasi-steady state "
              "found by experimentation). The source's Eq. (A.1) (Poisson deposits) is the limit of "
              "a bank with a small share of the links; for the two-bank example of its Fig. A.1 the "
              "exact law of this rule is binomial with half that variance (own remark). Runs on a "
              "Barabási-Albert network of 200 banks and 594 links with d0 = 10000 (not the source's "
              "network, so not asserted; REGISTRY_ISSUES 13.E.2): mean cascade length from 220 at "
              "l = 0.1 to 0.26 at l = 100, within 2 % of 1/P(E) - 1 throughout, log-log slope -0.90 "
              "(the source: about -5/6); 1.4 % of deposits queued at l = 0.1 (the source: 2.7 % at "
              "its lowest liquidity).",
    ),
    analytic=("payment_mean_cascade_length", "payment_deposit_moments", "payment_time_scales"),
    verification=(
        _T + "test_three_banks_match_the_exact_markov_chain",
        _T + "test_deposits_without_congestion_follow_appendix_a",
        _T + "test_money_is_conserved_and_a_queue_means_no_funds",
        _T + "test_cascade_length_follows_eq_16[1.0]",
        _T + "test_cascade_length_follows_eq_16[10.0]",
        _T + "test_congestion_appears_as_liquidity_falls",
    ),
)

ADAPTIVE_THRESHOLD = ModelSpec(
    id="PM-211", name="Bornholdt–Rohlf adaptive threshold network", engine="E1",
    summary="A network of threshold units rewires itself: a node whose state stays frozen gains an "
            "incoming link, a node whose state changes loses one, and the number of links per node "
            "settles near the critical value 2.",
    rule=ActivityRewiringRule(nodes="nodes", connectivity="connectivity", max_updates="max_updates"),
    params=(
        ParamSpec(name="nodes", symbol="N", lower=2.0, meaning="number of nodes",
                  default=1024.0, default_origin="source",
                  default_reason="Fig. 1: 'for a system of size N = 1024'"),
        ParamSpec(name="connectivity", symbol="K_ini", lower=0.0,
                  meaning="links per node of the random network the model starts from",
                  default=1.5, default_origin="source",
                  default_reason="Fig. 1 caption: 'two different initial connectivities (K_ini = 1.5 "
                                 "and K_ini = 3.0)'; the lower one is the default because its runs "
                                 "are faster at first"),
        ParamSpec(name="max_updates", symbol="T_max", lower=2.0,
                  meaning="updates of the node states after which the search for an attractor is "
                          "given up; activity is then judged over the last half of the updates",
                  unit="updates",
                  default=1000.0, default_origin="source",
                  default_reason="Fig. 1 caption: 'Individual runs were limited to T_max = 1000 "
                                 "iterations'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.84.6114",
        implemented_from="Bornholdt, Rohlf, 'Topological evolution of dynamical networks: global "
                         "criticality from local dynamics', Phys. Rev. Lett. 84, 6114 (2000); read as "
                         "the authors' arXiv version cond-mat/0003215v2 (21 June 2000, same paper)",
        url="https://arxiv.org/abs/cond-mat/0003215", read="full",
        locations="Eqs. (1), (2) with h = 0 and c_ij = ±1 or 0; the rewiring rule in italics; Eq. (3) "
                  "(average activity over the attractor, or over the last T_max/2 updates); the "
                  "algorithm, steps (1)-(8); Fig. 1 and caption (N = 1024, K_ini = 1.5 and 3.0, "
                  "T_max = 1000, K_ev = 2.55 ± 0.04); Fig. 2 and Eq. (4) (K_ev - 2 = c N^-δ, "
                  "c = 12.4 ± 0.5, δ = 0.47 ± 0.01); Fig. 3, Eqs. (5)-(7) (frozen component)",
        notes="All four pages were read. The model has no input network: it starts from a random "
              "one and rewires it, so the registry's claim of static and adaptive networks is met "
              "by the model itself and not by a network the user supplies. Left open by the "
              "source, and what is done: (1) the sign of a zero sum. Eq. (1) is sgn(f_i) with "
              "h = 0, and f_i = 0 happens often (always for a node with no incoming link). Here "
              "sgn(0) = +1. With it the frozen component of random networks follows the source's "
              "fit of Fig. 3 and the evolved connectivity its Fig. 2 (see the tests); leaving a "
              "node unchanged at f_i = 0 instead was tried and gives more than 10 links per node at "
              "N = 64 where the source has 3.76 (REGISTRY_ISSUES 13.E.3). Measured with sgn(0) = +1: "
              "4.23, 3.65, 3.20, 2.89 links per node at N = 32, 64, 128, 256 (Eq. 4: 4.43, 3.76, "
              "3.27, 2.92; the small sizes lie at the lower edge of the fit's stated errors) and "
              "2.53 and 2.56 in two runs at N = 1024 (the source: 2.55 ± 0.04). (2) The random start: K_ini N links (rounded) on "
              "uniformly drawn ordered pairs of different nodes, no pair twice, signs ±1 with "
              "equal probability. (3) The new link of step (6) comes from a node drawn uniformly "
              "among the other nodes that the node has no link from. (4) A node with no incoming "
              "link that is found active (it cannot be: such a node is frozen) or a frozen node "
              "that already has links from all others is left as it is. (5) The states of step "
              "(2) are ±1 with equal probability, independently. (6) When no attractor is found "
              "the last T_max/2 updates are used, as the source says. The time axis counts "
              "evolutionary steps (one attractor search and one rewiring). Not implemented: the "
              "variants the source mentions without detail (activity measured with the transient; "
              "correlation-based rewiring).",
    ),
    analytic=("threshold_network_evolved_connectivity", "threshold_network_frozen_share"),
    verification=(
        _T + "test_update_and_attractor_match_direct_iteration",
        _T + "test_rewiring_follows_the_rule_of_the_source",
        _T + "test_frozen_share_of_fig_3[64]",
        _T + "test_frozen_share_of_fig_3[256]",
        _T + "test_evolved_connectivity_of_eq_4[64]",
        _T + "test_evolved_connectivity_of_eq_4[256]",
        _T + "test_connectivity_does_not_depend_on_the_start",
    ),
)

MOBILITY_SPECS: tuple[ModelSpec, ...] = (EXPLORATION_RETURN, PAYMENT_GRIDLOCK, ADAPTIVE_THRESHOLD)
