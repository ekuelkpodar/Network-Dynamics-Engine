"""Model specifications implemented so far.

Each spec states where it was implemented from and how much of that source was
read.  Parameter names follow the registry's Key parameters column;
``source_symbol`` records the symbol used in the source when it differs.
"""

from __future__ import annotations

from ..spec import (
    ActivationRule,
    CompartmentalRule,
    Contact,
    LinearRule,
    ModelSpec,
    ParamSpec,
    SourceRef,
    Spontaneous,
)

_RMP = "Pastor-Satorras, Castellano, Van Mieghem, Vespignani, Rev. Mod. Phys. 87, 925 (2015)"
_RMP_URL = "https://arxiv.org/abs/1408.2701"
_KEMPE = "Kempe, Kleinberg, Tardos, 'Maximizing the spread of influence through a social network', KDD 2003"
_KEMPE_URL = "https://www.cs.cornell.edu/home/kleinber/kdd03-inf.pdf"
_MASUDA = "Masuda, Porter, Lambiotte, 'Random walks and diffusion on networks', Phys. Rep. (2017), arXiv:1612.03281v3"
_MASUDA_URL = "https://arxiv.org/abs/1612.03281"

_TIME_UNIT = "sets the unit of time; the source gives no numerical value"


def _rate(name: str, symbol: str, meaning: str, source_symbol: str = "") -> ParamSpec:
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, unit="1/time", lower=0.0,
                     source_symbol=source_symbol)


def _unit_rate(name: str, symbol: str, meaning: str, source_symbol: str = "") -> ParamSpec:
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, unit="1/time", lower=0.0,
                     default=1.0, default_origin="chosen", default_reason=_TIME_UNIT,
                     source_symbol=source_symbol)


_BETA = _rate("beta", "β", "infection rate along each edge from an infected to a susceptible node")

_COMPARTMENTAL_NOTE = (
    "Simulated as an exact continuous-time Markov process on the graph: each "
    "infected node infects each susceptible neighbour at rate beta (times the "
    "edge weight on weighted graphs). The review states the reactions; "
    "the per-edge reading follows its Sec. V.A.2 ('infection rate beta from "
    "each infected neighbor')."
)

SI = ModelSpec(
    id="PM-001", name="SI", engine="E1",
    summary="Susceptible nodes become infected through contact and stay infected.",
    rule=CompartmentalRule(
        states=("S", "I"),
        transitions=(Contact(src="S", dst="I", by="I", rate="beta"),),
        seed_state="I", activation_state="I",
    ),
    params=(_BETA,),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.87.925",
        implemented_from=_RMP, url=_RMP_URL, read="sections",
        locations="Sec. II.A: SI is 'the first transition in Eqs. (2) and (3)', S + I -> 2I at rate beta",
        notes="The registry source is a review, not a primary paper.",
    ),
    analytic=("si_complete_graph_mean_time",),
    verification=(
        "tests/verification/test_e1_exact.py::test_matches_exact_markov_chain[PM-001]",
        "tests/verification/test_e1_exact.py::test_si_complete_graph_time_to_full_infection",
    ),
    notes=_COMPARTMENTAL_NOTE,
)

SIS = ModelSpec(
    id="PM-002", name="SIS", engine="E1",
    summary="Infected nodes recover and become susceptible again, so infection can persist.",
    rule=CompartmentalRule(
        states=("S", "I"),
        transitions=(
            Contact(src="S", dst="I", by="I", rate="beta"),
            Spontaneous(src="I", dst="S", rate="mu"),
        ),
        seed_state="I", activation_state="I",
    ),
    params=(_BETA, _unit_rate("mu", "μ", "recovery rate of an infected node")),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.87.925",
        implemented_from=_RMP, url=_RMP_URL, read="sections",
        locations="Sec. II.A Eq. (2): S + I -> 2I at rate beta, I -> S at rate mu; "
                  "Sec. V.A.2 Eq. (34) and (43) for the threshold 1/Lambda_1",
        notes="The registry source is a review, not a primary paper.",
    ),
    analytic=("sis_threshold_lower_bound",),
    verification=(
        "tests/verification/test_e1_exact.py::test_matches_exact_markov_chain[PM-002]",
        "tests/verification/test_e1_thresholds.py::test_sis_spectral_threshold",
    ),
    notes=_COMPARTMENTAL_NOTE,
)

SIR = ModelSpec(
    id="PM-003", name="SIR", engine="E1",
    summary="Infected nodes are removed (recovered or dead) and cannot be infected again.",
    rule=CompartmentalRule(
        states=("S", "I", "R"),
        transitions=(
            Contact(src="S", dst="I", by="I", rate="beta"),
            Spontaneous(src="I", dst="R", rate="gamma"),
        ),
        seed_state="I", activation_state="I",
    ),
    params=(_BETA, _unit_rate("gamma", "γ", "removal rate of an infected node", source_symbol="μ")),
    source=SourceRef(
        registry_source="https://doi.org/10.1098/rspa.1927.0118",
        implemented_from=_RMP, url=_RMP_URL, read="sections", substitute=True,
        locations="Sec. II.A Eq. (3): S + I -> 2I at rate beta, I -> R at rate mu; "
                  "Sec. V.B.4 Eqs. (59)-(62) for the percolation mapping and threshold",
        notes="Substitute approved by the owner on 2026-12-11: Kermack & McKendrick 1927 could "
              "not be retrieved, and it describes a deterministic fully mixed model, not the "
              "stochastic network process in the registry row.",
    ),
    analytic=("sir_final_size", "sir_threshold_tree"),
    verification=(
        "tests/verification/test_e1_exact.py::test_matches_exact_markov_chain[PM-003]",
        "tests/verification/test_e1_thresholds.py::test_sir_final_size_dense_random_graph",
        "tests/verification/test_e1_thresholds.py::test_sir_threshold_random_graph",
    ),
    notes=_COMPARTMENTAL_NOTE,
)

SIRS = ModelSpec(
    id="PM-004", name="SIRS", engine="E1",
    summary="As SIR, but immunity wears off and removed nodes become susceptible again.",
    rule=CompartmentalRule(
        states=("S", "I", "R"),
        transitions=(
            Contact(src="S", dst="I", by="I", rate="beta"),
            Spontaneous(src="I", dst="R", rate="gamma"),
            Spontaneous(src="R", dst="S", rate="omega"),
        ),
        seed_state="I", activation_state="I",
    ),
    params=(
        _BETA,
        _unit_rate("gamma", "γ", "removal rate of an infected node", source_symbol="μ"),
        _rate("omega", "ω", "rate at which immunity is lost", source_symbol="η"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.87.925",
        implemented_from=_RMP, url=_RMP_URL, read="sections",
        locations="Sec. II.A Eq. (4): SIR plus R -> S at rate eta",
        notes="The registry source is a review, not a primary paper.",
    ),
    verification=("tests/verification/test_e1_exact.py::test_matches_exact_markov_chain[PM-004]",),
    notes=_COMPARTMENTAL_NOTE,
)

SEIR = ModelSpec(
    id="PM-005", name="SEIR", engine="E1",
    summary="As SIR, with a latent stage: exposed nodes are infected but not yet infectious.",
    rule=CompartmentalRule(
        states=("S", "E", "I", "R"),
        transitions=(
            Contact(src="S", dst="E", by="I", rate="beta"),
            Spontaneous(src="E", dst="I", rate="sigma"),
            Spontaneous(src="I", dst="R", rate="gamma"),
        ),
        seed_state="I", activation_state="E",
    ),
    params=(
        _BETA,
        _rate("sigma", "σ", "rate at which an exposed node becomes infectious", source_symbol="γ"),
        _unit_rate("gamma", "γ", "removal rate of an infectious node", source_symbol="μ"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.87.925",
        implemented_from=_RMP, url=_RMP_URL, read="sections",
        locations="Sec. II.A Eq. (5): S + I -> E + I at rate beta, E -> I at rate gamma, "
                  "I -> R at rate mu",
        notes="The registry source is a review. Note the symbol clash: the review's gamma is "
              "the E -> I rate, which the registry calls sigma.",
    ),
    analytic=("sir_final_size",),
    verification=(
        "tests/verification/test_e1_exact.py::test_matches_exact_markov_chain[PM-005]",
        "tests/verification/test_e1_thresholds.py::test_seir_final_size_equals_sir",
    ),
    notes=_COMPARTMENTAL_NOTE,
)

SEIRS = ModelSpec(
    id="PM-006", name="SEIRS", engine="E1",
    summary="SEIR with waning immunity.",
    rule=CompartmentalRule(
        states=("S", "E", "I", "R"),
        transitions=(
            Contact(src="S", dst="E", by="I", rate="beta"),
            Spontaneous(src="E", dst="I", rate="sigma"),
            Spontaneous(src="I", dst="R", rate="gamma"),
            Spontaneous(src="R", dst="S", rate="omega"),
        ),
        seed_state="I", activation_state="E",
    ),
    params=(
        _BETA,
        _rate("sigma", "σ", "rate at which an exposed node becomes infectious", source_symbol="γ"),
        _unit_rate("gamma", "γ", "removal rate of an infectious node", source_symbol="μ"),
        _rate("omega", "ω", "rate at which immunity is lost", source_symbol="η"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.87.925",
        implemented_from=_RMP, url=_RMP_URL, read="sections",
        locations="Sec. VII.A.3 (The SEIR model): SEIRS is SEIR, Eq. (5), with 'one additional transition rule, Eq. (4)'",
        notes="The registry source is a review, not a primary paper.",
    ),
    verification=("tests/verification/test_e1_exact.py::test_matches_exact_markov_chain[PM-006]",),
    notes=_COMPARTMENTAL_NOTE,
)

INDEPENDENT_CASCADE = ModelSpec(
    id="PM-015", name="Independent Cascade", engine="E2",
    summary="Each newly active node gets one chance to activate each inactive neighbour.",
    rule=ActivationRule(mechanism="edge-probability", probability="p",
                        probability_source_param="edge_probabilities"),
    params=(
        ParamSpec(name="p", symbol="p", meaning="probability that an activation attempt along an edge succeeds",
                  lower=0.0, upper=1.0, default=0.1, default_origin="source",
                  default_reason="Kempe et al. 2003, Sec. 3: uniform p of 1% and 10% in separate trials; "
                                 "the larger value is used here",
                  source_symbol="p_{v,w}"),
        ParamSpec(name="edge_probabilities", symbol="", kind="choice", choices=("uniform", "edge-weights"),
                  meaning="use the single probability p on every edge, or read each edge's "
                          "probability from its weight",
                  default="uniform", default_origin="chosen",
                  default_reason="the source defines per-edge probabilities; uniform is its experimental setting"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1023/a:1011122126881",
        implemented_from=_KEMPE, url=_KEMPE_URL, read="full", substitute=True,
        locations="Sec. 1, 'Independent Cascade Model' paragraph; Claim 2.3 for the live-edge equivalence",
        notes="Substitute approved by the owner on 2026-12-11: Goldenberg, Libai & Muller 2001 "
              "could not be retrieved. The row has not been compared with that paper.",
    ),
    analytic=("bond_percolation_threshold", "percolation_giant_fraction"),
    verification=(
        "tests/verification/test_e2.py::test_ic_matches_exact_enumeration",
        "tests/verification/test_e2.py::test_ic_bond_percolation_threshold",
    ),
)

LINEAR_THRESHOLD = ModelSpec(
    id="PM-019", name="Linear Threshold", engine="E2",
    summary="A node activates when the total weight of its active neighbours reaches its random threshold.",
    rule=ActivationRule(mechanism="threshold", influence="parameter", influence_param="weights",
                        thresholds="uniform01"),
    params=(
        ParamSpec(name="weights", symbol="b", kind="choice", choices=("inverse-in-degree", "edge-weight"),
                  meaning="influence weight of each in-neighbour: 1/in-degree, or the edge weights "
                          "(which must sum to at most 1 into every node)",
                  default="inverse-in-degree", default_origin="source",
                  default_reason="Kempe et al. 2003, Sec. 3: edge (u,v) has weight c_uv/d_v, which is "
                                 "1/d_v on a simple graph",
                  source_symbol="b_{v,w}"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1086/226707",
        implemented_from=_KEMPE, url=_KEMPE_URL, read="full", substitute=True,
        locations="Sec. 1, 'Linear Threshold Model' paragraph (thresholds uniform on [0,1], "
                  "activation when the active weight is at least the threshold); Claim 2.6 "
                  "for the live-edge equivalence",
        notes="Substitute approved by the owner on 2026-12-11: Granovetter 1978 could not be "
              "retrieved and, as far as the registry's own Reclassified tab indicates, describes a "
              "fully mixed threshold model without edge weights.",
    ),
    verification=("tests/verification/test_e2.py::test_lt_matches_live_edge_enumeration",),
)

WATTS = ModelSpec(
    id="PM-020", name="Watts Cascade", engine="E2",
    summary="A node switches on when at least a fraction phi of its neighbours are on.",
    rule=ActivationRule(mechanism="threshold", influence="inverse-in-degree",
                        thresholds="parameter", threshold_param="phi"),
    params=(
        ParamSpec(name="phi", symbol="φ", kind="scalar-or-node-vector",
                  meaning="threshold fraction of neighbours that must be active; one number for "
                          "all nodes or one per node",
                  lower=0.0, upper=1.0, default=0.18, default_origin="source",
                  default_reason="Watts 2002, Fig. 2: cross-section of the cascade window at phi* = 0.18",
                  source_symbol="φ*"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.082090499",
        implemented_from="Watts, 'A simple model of global cascades on random networks', PNAS (2002)",
        url="https://pmc.ncbi.nlm.nih.gov/articles/PMC122850/", read="sections",
        locations="Model section (update rule, single-seed initial condition, homogeneous "
                  "thresholds); text after Eq. 5 for the Poisson cascade condition z Q(K*-1, z) = 1",
        notes="Read as the PubMed Central HTML, in which equations 1-5 are images. The cascade "
              "condition was taken from the surrounding text. The paper updates nodes in random "
              "asynchronous order; this engine uses synchronous rounds, which reach the same final "
              "active set because activation is monotone (tested), but the time course differs.",
    ),
    analytic=("watts_cascade_window_poisson",),
    verification=(
        "tests/verification/test_e2.py::test_watts_cascade_window",
        "tests/verification/test_e2.py::test_threshold_final_set_is_order_independent",
    ),
)

RANDOM_WALK = ModelSpec(
    id="PM-027", name="Random walk", engine="E3",
    summary="A walker hops to a neighbour chosen with probability proportional to edge weight.",
    rule=LinearRule(operator="T-left", mode="walker"),
    variants={"distribution": LinearRule(operator="T-left", mode="iterate", conserves_sum=True)},
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.physrep.2017.07.007",
        implemented_from=_MASUDA, url=_MASUDA_URL, read="sections",
        locations="Sec. 3.2.1 Eqs. (26)-(29): p(n+1) = p(n) T; Sec. 3.2.2 Eq. (31): stationary "
                  "density proportional to strength on undirected networks",
        notes="The registry source is a review. Biased walks (the registry's 'biased "
              "probabilities') are obtained by supplying edge weights. The 'distribution' variant "
              "iterates the master equation instead of sampling a walker.",
    ),
    analytic=("random_walk_stationary",),
    verification=(
        "tests/verification/test_e3.py::test_random_walk_stationary_distribution",
        "tests/verification/test_e3.py::test_random_walk_distribution_converges",
    ),
)

RANDOM_WALK_RESTART = ModelSpec(
    id="PM-029", name="Random Walk with Restart", engine="E3",
    summary="A walker that keeps returning to its start; its visit distribution scores "
            "relevance to the start (personalized PageRank).",
    rule=LinearRule(operator="parameter", operator_param="normalization", mode="iterate",
                    gain="1-restart", source_gain="restart"),
    variants={"walker": LinearRule(operator="T-left", mode="walker", restart="restart")},
    params=(
        ParamSpec(name="restart", symbol="r", meaning="probability of returning to the start at each step",
                  lower=0.0, upper=1.0, source_symbol="1 - c"),
        ParamSpec(name="normalization", symbol="", kind="choice", choices=("random-walk", "symmetric"),
                  meaning="how the adjacency matrix is normalised: column-stochastic (a true "
                          "random walk) or symmetric D^-1/2 A D^-1/2",
                  default="random-walk", default_origin="chosen",
                  default_reason="gives the walker interpretation the registry row describes; the "
                                 "source itself uses the symmetric form"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/icdm.2006.70",
        implemented_from="Tong, Faloutsos, Pan, 'Fast random walk with restart and its applications', ICDM 2006",
        url="https://www.cs.cmu.edu/~htong/pdf/ICDM06_tong.pdf", read="sections",
        locations="Sec. 2.1 Eq. (1): r = c W r + (1 - c) e; Eq. (2): r = (1 - c)(I - c W)^-1 e; "
                  "Sec. 2.3 on normalisation",
        notes="The source calls c 'the restart probability' in its symbol table, but in its "
              "Eq. (1) the restart term carries weight 1 - c. This implementation follows Eq. (1) "
              "and exposes restart = 1 - c.",
    ),
    analytic=("restart_walk_closed_form",),
    verification=(
        "tests/verification/test_e3.py::test_restart_walk_matches_closed_form",
        "tests/verification/test_e3.py::test_restart_walk_matches_sampled_walker",
    ),
)

LAPLACIAN_DIFFUSION = ModelSpec(
    id="PM-031", name="Graph Laplacian diffusion", engine="E3",
    summary="A quantity on the nodes flows along edges from high to low values; the heat equation on a graph.",
    rule=LinearRule(operator="L-left", mode="flow", rate="diffusion", conserves_sum=True),
    params=(
        ParamSpec(name="diffusion", symbol="D", meaning="diffusion constant multiplying the Laplacian",
                  unit="1/time", lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="sets the unit of time; the source normalises the rate to 1"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.physrep.2017.07.007",
        implemented_from=_MASUDA, url=_MASUDA_URL, read="sections",
        locations="Sec. 3.3.1 Eqs. (76), (78)-(80): dp/dt = -p L with L = D - A; uniform "
                  "stationary state on connected undirected networks",
        notes="The registry source is a review.",
    ),
    analytic=("laplacian_relaxation",),
    verification=(
        "tests/verification/test_e3.py::test_laplacian_diffusion_ring_modes",
        "tests/verification/test_e3.py::test_laplacian_diffusion_reaches_uniform",
    ),
)

FRIEDKIN_JOHNSEN = ModelSpec(
    id="PM-047", name="Friedkin–Johnsen", engine="E3",
    summary="Opinions are repeatedly averaged with neighbours while staying anchored to their initial values.",
    rule=LinearRule(operator="W-row", mode="iterate", gain="alpha", source_gain="beta"),
    params=(
        ParamSpec(name="alpha", symbol="α", meaning="weight of neighbours' current opinions",
                  lower=0.0, upper=1.0),
        ParamSpec(name="beta", symbol="β", meaning="weight of each node's initial opinion",
                  lower=0.0, upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1080/0022250x.1990.9990069",
        implemented_from="Friedkin & Johnsen, 'Social influence and opinions', J. Math. Sociol. 15(3-4), 193-205 (1990)",
        url="https://escholarship.org/uc/item/2r82w1vs", read="sections",
        locations="Eqs. (4)-(5): Y_t = alpha W Y_{t-1} + beta Y_1; Eq. (6): "
                  "Y_inf = (I - alpha W)^-1 beta Y_1",
        notes="Read from a scanned copy with noisy OCR. The 1990 paper uses scalar weights alpha "
              "and beta; the per-node susceptibilities in the registry's Key parameters column "
              "belong to later formulations and are not implemented. W is taken as the "
              "row-normalised adjacency matrix; the source allows any W.",
    ),
    analytic=("friedkin_johnsen_fixed_point",),
    verification=("tests/verification/test_e3.py::test_friedkin_johnsen_fixed_point",),
)

SPECS: tuple[ModelSpec, ...] = (
    SI, SIS, SIR, SIRS, SEIR, SEIRS,
    INDEPENDENT_CASCADE, LINEAR_THRESHOLD, WATTS,
    RANDOM_WALK, RANDOM_WALK_RESTART, LAPLACIAN_DIFFUSION, FRIEDKIN_JOHNSEN,
)

#: Registry rows that were attempted and could not be implemented, with the reason.
BLOCKED: dict[str, str] = {
    "PM-045": "Voter: source (Holley & Liggett 1975) could not be retrieved; no substitute approved.",
    "PM-046": "DeGroot: source (DeGroot 1974) could not be retrieved; no substitute approved.",
}
