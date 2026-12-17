"""Specification of synergistic contagion of batch B01 (PM-384, engine E1).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, SynergyRule

_T = "tests/verification/test_b01_synergy.py::"

SYNERGY = ModelSpec(
    id="PM-384", name="Synergistic contagion", engine="E1",
    summary="An SIR epidemic in which each host stays infected for a fixed time, and the rate at "
            "which an infected host infects a neighbour depends on how many other infected hosts are "
            "nearby. With recipient synergy it depends on how many infected neighbours are attacking "
            "the same host; with donor synergy, on how many infected neighbours the attacker has. "
            "Helping (constructive) synergy gives dense, fast outbreaks; interfering synergy gives "
            "sparse, branching ones that still travel far.",
    rule=SynergyRule(synergy="recipient", rate_param="alpha", synergy_param="beta", period_param="tau"),
    variants={"donor": SynergyRule(synergy="donor", rate_param="alpha", synergy_param="beta",
                                   period_param="tau")},
    params=(
        ParamSpec(name="alpha", symbol="α", lower=0.0, source_symbol="α",
                  meaning="elementary infection rate of a donor-recipient pair with no synergy",
                  default=0.47, default_origin="source",
                  default_reason="Pérez-Reche et al. 2011, Fig. 3(a): alpha = 0.47 with r-synergy "
                                 "beta = 5 gives invasion probability 0.5 on a 31 x 31 lattice"),
        ParamSpec(name="beta", symbol="β", source_symbol="β",
                  meaning="strength of synergy: positive helps transmission (constructive), negative "
                          "hinders it (interfering)",
                  default=5.0, default_origin="source",
                  default_reason="Pérez-Reche et al. 2011, Fig. 3: beta = 5 for constructive synergy"),
        ParamSpec(name="tau", symbol="τ", lower=0.0, source_symbol="τ",
                  meaning="infectious period: a host is removed exactly this long after its infection",
                  default=1.0, default_origin="source",
                  default_reason="Pérez-Reche et al. 2011: 'it stays in such a state for a fixed unit of "
                                 "time, tau = 1'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.106.218701",
        implemented_from="F. J. Pérez-Reche, J. J. Ludlam, S. N. Taraskin, C. A. Gilligan, 'Synergy in "
                         "spreading processes: from exploitative to explorative foraging strategies', "
                         "Phys. Rev. Lett. 106, 218701 (2011): the authors' version arXiv:1106.0848v1 "
                         "with its appendices (all pages read)",
        url="https://arxiv.org/pdf/1106.0848",
        read="full",
        locations="Main text (the SIR model with fixed infectious period tau = 1; Eq. 1, "
                  "lambda_dr = max(0, alpha + beta_dr); r-synergy beta (n_r - 1) and d-synergy beta n_d, "
                  "Fig. 1; phase diagram, Fig. 2; patterns, Fig. 3; branching transition alpha_b = -beta "
                  "and growing self-avoiding walks for d-synergy, Fig. 4); Appendix A (invasion "
                  "probability); Appendix E (transmissibility, Eq. E1 to E3); Appendix F (simple model, "
                  "Eq. F1 to F16)",
        notes="Donor synergy: the source defines n_d as the number of 'connections of this host to "
              "other infectious hosts' (Fig. 1b, 'connection indicated by an edge'), and its Appendix F "
              "counts them as transmission bonds; here n_d counts the infected hosts joined to the "
              "donor by a transmission (its infector and the hosts it infected). The source uses a square lattice and starts from one host in the centre; here any "
              "undirected network without weights can be given, and any set of initial hosts. The "
              "source's continuous-time algorithm (an extended n-fold way) is not given in detail; "
              "here the rates are constant between events, so the next infection is drawn exactly "
              "from the total rate and races the next removal. Invasion (reaching all four edges of "
              "the lattice) is specific to the lattice and is not reported; the final number of "
              "hosts ever infected is.",
    ),
    analytic=("synergy_transmissibility", "synergy_donor_weights", "synergy_threshold_donor",
              "synergy_threshold_recipient"),
    verification=(
        _T + "test_without_synergy_each_pair_transmits_with_one_minus_exp",
        _T + "test_recipient_synergy_rate_scales_with_attackers",
        _T + "test_donor_synergy_rate_scales_with_infected_neighbours_of_the_donor",
        _T + "test_strong_interfering_donor_synergy_gives_self_avoiding_walks",
        _T + "test_invasion_on_the_square_lattice_follows_the_phase_diagram",
        _T + "test_simple_model_thresholds_of_appendix_f",
    ),
)

SYNERGY_SPECS = (SYNERGY,)
