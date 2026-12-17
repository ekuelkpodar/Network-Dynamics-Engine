"""Specification of target-centred gossip of batch B01 (PM-415, engine E1).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, TargetGossipRule

_T = "tests/verification/test_b01_gossip.py::"

TARGET_GOSSIP = ModelSpec(
    id="PM-415", name="Target-centred gossip", engine="E1",
    summary="Gossip about one person (the victim) starts with one of their friends and passes only "
            "between people who both know the victim. The spread factor f is the share of the "
            "victim's friends who end up hearing it, and the spreading time is how many steps that "
            "takes. Variants let it reach friends of friends, or let each person pass it on only "
            "with probability q.",
    rule=TargetGossipRule(reach=1, attempts="repeated", spread_param="q"),
    variants={
        "second-neighbours": TargetGossipRule(reach=2, attempts="repeated", spread_param="q"),
        "single-attempt": TargetGossipRule(reach=1, attempts="once", spread_param="q"),
    },
    params=(
        ParamSpec(name="q", symbol="q", lower=0.0, upper=1.0, source_symbol="q",
                  meaning="probability that a node passes the gossip on at a step (q = 1: always)",
                  default=1.0, default_origin="source",
                  default_reason="Lind et al. 2007, Sec. II and III use certain spreading; Sec. IV: "
                                 "'For the particular case q = 1 one reduces to the situations "
                                 "studied previously'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.76.036117",
        implemented_from="P. G. Lind, L. R. da Silva, J. S. Andrade Jr., H. J. Herrmann, 'Spreading "
                         "gossip in social networks', Phys. Rev. E 76, 036117 (2007): the authors' "
                         "version arXiv:0705.3224v1 (all pages read)",
        url="https://arxiv.org/pdf/0705.3224",
        read="full",
        locations="Sec. I (the model: victim, originator, spreading only to nodes linked to the "
                  "spreader and the victim, the burning analogy; spread factor f = n_f / k and "
                  "spreading time tau, Fig. 1); Sec. II (BA networks, Eq. 1 and 2; the Apollonian "
                  "network, N_n, L_n, degrees, f = 1 and tau proportional to n, Fig. 4; school "
                  "networks, Fig. 5, 6; small-world and random networks, Fig. 7); Sec. III (first and "
                  "second neighbours, Fig. 8, 9; whole network, F_N); Sec. IV (probability q, repeated "
                  "attempts with tau' = tau / q, Eq. 5, Fig. 14, 15; a single attempt, Fig. 16)",
        notes="Sec. IV calls q 'a probability that a node has to spread the gossip'; here a spreading "
              "node that succeeds tells all its uninformed neighbours in the neighbourhood at once, "
              "and a failed node tells none of them (the source does not say whether q applies per "
              "node or per link). For the second-neighbour regime the source keeps the name f but "
              "does not restate its denominator; here f = n_f / (nodes within two links of the "
              "victim). The victim is never part of the neighbourhood, so the gossip never passes "
              "through the victim. The source's whole-network regime (Sec. III) is not offered: "
              "it is plain spreading from one node, as the network's other spreading models do. "
              "The victim is the first initial node and the originator, when given, the second; "
              "otherwise they are drawn as in the source.",
    ),
    analytic=("gossip_exact", "apollonian_network", "apollonian_counts", "gossip_chain_time",
              "gossip_chain_informed"),
    verification=(
        _T + "test_certain_gossip_is_a_search_inside_the_neighbourhood",
        _T + "test_apollonian_network_gives_f_one_and_tau_growing_with_log_k",
        _T + "test_repeated_attempts_take_tau_over_q",
        _T + "test_single_attempt_reaches_the_mean_of_section_iv",
        _T + "test_second_neighbours_reach_further",
    ),
)

GOSSIP_SPECS = (TARGET_GOSSIP,)
