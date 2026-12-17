"""Specification of social balance dynamics of batch B01 (PM-352, engine
E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, TriadBalanceRule

_T = "tests/verification/test_b01_balance.py::"

SOCIAL_BALANCE = ModelSpec(
    id="PM-352", name="Social balance dynamics", engine="E1",
    summary="Every link is friendly or hostile. A triangle with one or three hostile links is "
            "imbalanced ('the enemy of my enemy is my enemy' fails), and one of its links changes "
            "sign to fix it. With a bias p towards friendship above 1/2 everyone ends up friends; "
            "below 1/2 a large network hovers at a steady mix and a small one splits into two "
            "hostile camps.",
    rule=TriadBalanceRule(dynamics="local", friendly_param="p", initial_param="rho0"),
    variants={"constrained": TriadBalanceRule(dynamics="constrained", friendly_param="p",
                                              initial_param="rho0")},
    params=(
        ParamSpec(name="p", symbol="p", lower=0.0, upper=1.0, source_symbol="p",
                  meaning="probability that a triangle with one hostile link is fixed by making that "
                          "link friendly (local dynamics; the constrained variant does not use it)",
                  default=1.0 / 3.0, default_origin="source",
                  default_reason="Antal, Krapivsky, Redner 2005, Sec. II and Fig. 3(a): p = 1/3, where "
                                 "each link of an imbalanced triad is flipped equiprobably"),
        ParamSpec(name="rho0", symbol="ρ0", lower=0.0, upper=1.0, source_symbol="ρ0",
                  meaning="probability that a link starts friendly (independently for every link)",
                  default=0.0, default_origin="source",
                  default_reason="Antal, Krapivsky, Redner 2005, Fig. 3: 'an initially antagonistic "
                                 "society (rho0 = 0)'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.72.036121",
        implemented_from="T. Antal, P. L. Krapivsky, S. Redner, 'Dynamics of social balance on "
                         "networks', Phys. Rev. E 72, 036121 (2005): the authors' version "
                         "arXiv:cond-mat/0506476v1 (all pages read)",
        url="https://arxiv.org/pdf/cond-mat/0506476",
        read="full",
        locations="Sec. I (signs, triad types, balance); Sec. II (local triad dynamics with p, Fig. 1, "
                  "time unit of L events; constrained triad dynamics); Sec. III.A, B (rate equations, "
                  "stationary densities Eq. 7, 8, Fig. 2); Sec. III.C (Eq. 9 to 13); Sec. III.D (finite "
                  "networks, absorbing balanced states, Fig. 3); the constrained dynamics section (jammed "
                  "states, Fig. 4; Eq. 21 to 24; bipolar final states, Fig. 5, 6)",
        notes="The source studies complete graphs; here any undirected network without weights can be "
              "given, and its triangles are the triads. Read from Fig. 1 and the remark on p = 1/3, "
              "not stated in words: when a type-1 triad goes to type 2 each of its two friendly links "
              "is picked with equal chance, and when a type-3 triad goes to type 2 each of its three "
              "links is. A run ends when no imbalanced triangle is left (on a complete graph these "
              "states are absorbing for both dynamics); in the constrained variant it also ends in a "
              "jammed state. On a network that is not complete, a link in no triangle never changes "
              "under the local dynamics and changes with probability 1/2 at each pick under the "
              "constrained one, as the source's rule says. The registry also lists higher-order and "
              "adaptive substrates; the network here is fixed and only the signs change.",
    ),
    analytic=("balance_stationary_density", "balance_triad_densities", "balance_density_ltd",
              "balance_density_ctd"),
    verification=(
        _T + "test_local_dynamics_matches_the_exact_chain_on_four_nodes",
        _T + "test_stationary_friendly_density_of_eq_8",
        _T + "test_friendly_density_follows_eq_10_and_11",
        _T + "test_constrained_dynamics_follows_eq_24_and_ends_balanced",
    ),
)

BALANCE_SPECS = (SOCIAL_BALANCE,)
