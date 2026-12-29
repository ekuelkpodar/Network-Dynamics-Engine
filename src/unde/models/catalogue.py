"""Model specifications implemented so far.

Each spec states where it was implemented from and how much of that source was
read.  Parameter names follow the registry's Key parameters column;
``source_symbol`` records the symbol used in the source when it differs.
"""

from __future__ import annotations

from ..spec import (
    ActivationRule,
    AgentRule,
    AssignmentRule,
    BranchingRule,
    ClearingRule,
    CompartmentalRule,
    Contact,
    DirectedPercolationRule,
    EfficiencyRule,
    FiberBundleRule,
    FieldSweepRule,
    GroupUpdateRule,
    ImitationRule,
    InvasionRule,
    LinearRule,
    LoadRule,
    ModelSpec,
    NetworkSolveRule,
    OdeRule,
    PairExchangeRule,
    PairInfluenceRule,
    ParamSpec,
    PointProcessRule,
    QueueRule,
    SandpileRule,
    SourceRef,
    Spontaneous,
    StepContagion,
    StepContagionRule,
    StructuralRule,
    TemporalOdeRule,
    ThresholdUnitRule,
    TransportRule,
    UrnContagionRule,
)
from .catalogue_structure import CONT_BOUCHAUD, FOOD_WEB, LIMITED_PATH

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

# ----------------------------------------------------------------- Phase 4
_SCAN = ("Read page by page from a scanned copy of the original (page images, no text layer).")

BASS = ModelSpec(
    id="PM-024", name="Bass Diffusion", engine="E4",
    summary="Adoption of a new product: some buy independently, others imitate previous buyers.",
    rule=OdeRule(system="bass", variables=("F",)),
    params=(
        ParamSpec(name="p", symbol="p", meaning="coefficient of innovation: purchase rate with no previous buyers",
                  unit="1/time", lower=0.0, default=0.027877, default_origin="source",
                  default_reason="Table I, row 'Black and white television' (time in years); "
                                 "the choice of that row among the eleven products is ours"),
        ParamSpec(name="q", symbol="q", meaning="coefficient of imitation", unit="1/time", lower=0.0,
                  default=0.25105, default_origin="source",
                  default_reason="Table I, row 'Black and white television'"),
        ParamSpec(name="m", symbol="m", meaning="total number of initial purchases over the life of the product",
                  lower=0.0, default=96717.0, default_origin="source",
                  default_reason="Table I, row 'Black and white television' (thousands of units)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1287/mnsc.15.5.215",
        implemented_from="Bass, 'A new product growth for model consumer durables', Management Science 15(5), 215-227 (1969)",
        url="https://pdodds.w3.uvm.edu/files/papers/others/1969/bass1969a.pdf", read="sections",
        locations="pp. 216-218: f(T)/[1-F(T)] = p + q F(T); F(T) closed form; T* and S(T*); "
                  "Table I (p. 218) and Table 2 (p. 221)",
        notes=_SCAN + " Pages 215-221 read; the estimation and forecasting sections after p. 221 "
              "were not needed. The model is aggregate: it has no network.",
    ),
    analytic=("bass_fraction", "bass_peak"),
    verification=(
        "tests/verification/test_e4.py::test_bass_matches_closed_form",
        "tests/verification/test_e4.py::test_bass_reproduces_table_2",
    ),
)

HAWKESN = ModelSpec(
    id="PM-146", name="HawkesN (SIR-Hawkes)", engine="E5",
    summary="A self-exciting stream of events in a finite population: every event raises the rate "
            "of further events, and the rate falls as the population is used up.",
    rule=PointProcessRule(process="hawkesn"),
    params=(
        ParamSpec(name="mu", symbol="μ", meaning="background event rate", unit="1/time", lower=0.0,
                  default=0.0, default_origin="source",
                  default_reason="Sec. 5.1: for cascades 'the background intensity is zero'"),
        ParamSpec(name="kappa", symbol="κ", meaning="expected number of events triggered by one event "
                  "while the population is far from exhausted", lower=0.0, default=5.0,
                  default_origin="source", default_reason="Sec. 5.2 synthetic experiment: kappa = 5"),
        ParamSpec(name="theta", symbol="θ", meaning="decay rate of an event's influence", unit="1/time",
                  lower=1e-12, default=0.2, default_origin="source",
                  default_reason="Sec. 5.2 synthetic experiment: theta = 0.2"),
        ParamSpec(name="population", symbol="N", meaning="maximum number of events", lower=1.0,
                  default=100.0, default_origin="source",
                  default_reason="Sec. 5.2 synthetic experiment: N = 100"),
        ParamSpec(name="seed_events", symbol="n₀", meaning="events at time 0 that start the stream",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="with mu = 0 nothing happens without a first event; one is the "
                                 "smallest start (the source's cascades begin with one post)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/3178876.3186108",
        implemented_from="Rizoiu, Mishra, Kong, Carman, Xie, 'SIR-Hawkes: linking epidemic models and "
                         "Hawkes processes to model diffusions in finite populations', WWW 2018 (arXiv:1711.01679v3)",
        url="https://arxiv.org/abs/1711.01679", read="sections",
        locations="Eq. (7): intensity (1 - N_t/N)[mu + sum phi(t - t_j)]; Eq. (8): phi = kappa theta "
                  "exp(-theta tau); Sec. 5.1-5.2 parameter values; Appendix I Eq. (42): n* = kappa",
        notes="The paper gives no simulation algorithm; the exact event-by-event sampler is ours and is "
              "verified against the stated intensity. Seed events count towards N_t. The registry's "
              "plain Hawkes process (PM-094) is a separate row.",
    ),
    analytic=("hawkesn_pure_birth_mean",),
    verification=(
        "tests/verification/test_e5.py::test_hawkesn_time_rescaling",
        "tests/verification/test_e5.py::test_hawkesn_pure_birth_mean",
        "tests/verification/test_e5.py::test_hawkesn_large_population_branching",
        "tests/verification/test_e5.py::test_hawkesn_matches_discretised_simulation",
    ),
)

HAWKES = ModelSpec(
    id="PM-094", name="Hawkes process", engine="E5",
    summary="A stream of events in which every event raises the rate of further events for a "
            "while; on a network every node has its own stream and events also excite the neighbours.",
    rule=PointProcessRule(process="hawkes"),
    params=(
        ParamSpec(name="lam", symbol="λ", kind="scalar-or-node-vector",
                  meaning="background event rate of a stream; one number for all streams or one per node",
                  unit="1/time", lower=0.0, default=1.0, default_origin="source",
                  default_reason="Fig. 11 (a pair of mutually exciting processes): lambda_1 = lambda_2 = 1"),
        ParamSpec(name="alpha", symbol="α", meaning="jump in a stream's rate at each of its own events",
                  unit="1/time", lower=0.0, default=2.0, default_origin="source",
                  default_reason="Fig. 11: alpha_{1,1} = alpha_{2,2} = 2"),
        ParamSpec(name="alpha_cross", symbol="α×", source_symbol="α_{i,j}, i ≠ j",
                  meaning="jump in a stream's rate at each event of a neighbouring node, per unit "
                          "of edge weight (ignored when there is no network)",
                  unit="1/time", lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="0 leaves the streams independent, each the one-stream process of "
                                 "Definition 5. The source's only value (Fig. 11: 2, for two streams) "
                                 "makes the process explode on any network whose nodes have three or "
                                 "more neighbours, so it is not used as the default"),
        ParamSpec(name="beta", symbol="β", meaning="rate at which the effect of an event decays",
                  unit="1/time", lower=1e-12, default=8.0, default_origin="source",
                  default_reason="Fig. 11: all beta_{i,j} = 8"),
    ),
    substrates=("none", "static"),
    source=SourceRef(
        registry_source="https://doi.org/10.1093/biomet/58.1.83",
        implemented_from="Laub, Taimre, Pollett, 'Hawkes Processes', arXiv:1507.02822v1 (2015)",
        url="https://arxiv.org/abs/1507.02822", read="full", substitute=True,
        locations="Definition 5 and Eq. (3): the process; Eq. (4): exponential excitation "
                  "alpha exp(-beta t); Eq. (5): branching ratio n = alpha/beta; Eqs. (6)-(7): mean "
                  "intensity lambda/(1-n); Sec. 3.3: immigration-birth representation; Theorem 1: "
                  "asymptotic normality; Definition 7 and Eq. (13): mutually exciting processes; "
                  "Eq. (18) and Theorem 4: compensator and random time change; Algorithm 2: thinning; "
                  "Fig. 11: parameter values",
        notes="Substitute source, approved by the project owner: the registry's source (Hawkes 1971, "
              "Biometrika) is behind a paywall and was not read. Only the exponential excitation "
              "function is implemented (the source's power-law form is not). The source defines "
              "mutual excitation with a free matrix alpha_{i,j} and a decay rate beta_{i,j} for "
              "every pair (Eq. 13). Implemented here is the special case the network gives: "
              "alpha_{i,i} = alpha, alpha_{i,j} = alpha_cross times the weight of the edge between i "
              "and j (0 without an edge), and one decay rate beta for all pairs. Pair-specific "
              "decay rates, asymmetric influence (directed graphs) and temporal networks are not "
              "implemented. The run starts at time 0 with no earlier events (Definition 5). The "
              "source gives no simulation method for several streams (Sec. 6.4); the exact "
              "event-by-event sampler is ours and is verified against the source's thinning "
              "algorithm and its stated results. alpha = 0 and alpha >= beta are allowed: the "
              "first is a Poisson process, the second grows without bound (Sec. 3.3).",
    ),
    analytic=("hawkes_branching_ratio", "hawkes_stationary_rate", "hawkes_mean_count",
              "hawkes_network_branching_ratio", "hawkes_network_mean_counts"),
    verification=(
        "tests/verification/test_e5.py::test_hawkes_mean_and_variance_of_counts",
        "tests/verification/test_e5.py::test_hawkes_time_rescaling",
        "tests/verification/test_e5.py::test_hawkes_background_fraction",
        "tests/verification/test_e5.py::test_hawkes_matches_thinning",
        "tests/verification/test_e5.py::test_hawkes_pair_pools_to_one_stream",
        "tests/verification/test_e5.py::test_hawkes_network_time_rescaling_and_rates",
    ),
)

KURAMOTO = ModelSpec(
    id="PM-058", name="Kuramoto", engine="E4",
    summary="Every node is an oscillator with its own natural frequency; linked oscillators pull "
            "each other's phases together, and with enough coupling they fall into step.",
    rule=OdeRule(system="kuramoto", variables=("theta",)),
    params=(
        ParamSpec(name="coupling", symbol="λ", meaning="coupling strength between linked oscillators "
                  "(negative values push linked oscillators apart)",
                  unit="1/time", source_symbol="λ (the registry's K)"),
        ParamSpec(name="normalisation", symbol="norm", kind="choice",
                  choices=("none", "size", "mean-degree"),
                  meaning="what the coupling is divided by: nothing, the number of nodes, or the mean degree",
                  default="none", default_origin="source",
                  default_reason="Eq. (12): constant coupling with no normalisation, the form the "
                                 "review adopts for networks. 'size' is Eq. (1) (lambda/N, complete "
                                 "graph); 'mean-degree' is lambda/<k> (Sec. 2.1)"),
        ParamSpec(name="frequencies", symbol="g", kind="choice",
                  choices=("lorentzian", "gaussian", "uniform", "given"),
                  meaning="distribution the natural frequencies are drawn from (centred on 0), or "
                          "'given' to use omega",
                  default="gaussian", default_origin="source",
                  default_reason="Sec. 2.1: the first network study the review reports draws the "
                                 "frequencies from a Gaussian. The choice of this one among the "
                                 "distributions the review uses is ours: a Lorentzian (Eq. 89) "
                                 "produces a few very fast oscillators that make integration slow",
                  source_symbol="g(ω)"),
        ParamSpec(name="frequency_width", symbol="Δ", lower=0.0,
                  meaning="width of the frequency distribution: half-width at half-maximum "
                          "(lorentzian), standard deviation (gaussian), or half-range (uniform on "
                          "[-width, width])",
                  unit="1/time", default=1.0, default_origin="source",
                  default_reason="the Gaussian printed after Eq. (302) has unit variance; the "
                                 "Lorentzian of Eq. (89) has unit width"),
        ParamSpec(name="omega", symbol="ω", kind="scalar-or-node-vector",
                  meaning="natural frequencies used when frequencies = 'given': one number for all "
                          "nodes or one per node",
                  unit="1/time", default=0.0, default_origin="chosen",
                  default_reason="only read when frequencies = 'given'; 0 means identical "
                                 "oscillators in the frame rotating at the mean frequency, which the "
                                 "source adopts (after Eq. 1)"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.77.137",
        implemented_from="Rodrigues, Peron, Ji, Kurths, 'The Kuramoto model in complex networks', "
                         "arXiv:1511.07139v1 (2015)",
        url="https://arxiv.org/abs/1511.07139", read="sections", substitute=True,
        locations="Eq. (1): complete graph; Eq. (2): order parameter; Eqs. (8)-(10): self-consistent "
                  "equation and critical coupling 2/(pi g(0)); Eqs. (11)-(12): the model on a network "
                  "and the choice of normalisation; Eq. (26) and Eq. (37): critical coupling on "
                  "networks; Eq. (89): Lorentzian frequencies; Eqs. (120)-(124): two oscillators",
        notes="Substitute source, approved by the project owner: the registry's source (Acebrón et al., "
              "Rev. Mod. Phys. 2005) is behind a paywall and was not read. Read: Sec. 2 up to "
              "Eq. (48) and the passages listed; Secs. 3-10 (delays, adaptive coupling, explosive "
              "synchronisation, noise, inertia, applications) were searched, not read in full. "
              "The registry row lists an optional phase lag alpha (Sakaguchi-Kuramoto). The "
              "substitute does not define that model for first-order oscillators (a phase lag "
              "appears only in Eq. (332), for oscillators with inertia), so it is not implemented. "
              "The review covers only static, single-layer networks for this model as implemented; "
              "the registry's temporal, multilayer, higher-order and adaptive substrates are not "
              "implemented. Edge weights multiply the coupling (lambda_ij of Eq. 11). The source "
              "does not prescribe initial phases: they are drawn uniformly on [-pi, pi) (the "
              "incoherent state described under Eq. 2) unless given explicitly. Frequencies are "
              "drawn first, then phases, from the realisation's random stream.",
    ),
    analytic=("kuramoto_critical_coupling", "kuramoto_order_parameter",
              "kuramoto_network_critical_coupling", "kuramoto_pair_phase_difference"),
    verification=(
        "tests/verification/test_e4.py::test_kuramoto_matches_independent_integration",
        "tests/verification/test_e4.py::test_kuramoto_two_oscillators",
        "tests/verification/test_e4.py::test_kuramoto_order_parameter_lorentzian",
        "tests/verification/test_e4.py::test_kuramoto_order_parameter_gaussian",
        "tests/verification/test_e4.py::test_kuramoto_incoherent_below_threshold",
    ),
)

GALTON_WATSON = ModelSpec(
    id="PM-082", name="Galton–Watson", engine="E6",
    summary="Each individual independently leaves a random number of offspring; lines die out or grow.",
    rule=BranchingRule(offspring="offspring"),
    params=(
        ParamSpec(name="offspring", symbol="t", kind="vector", lower=0.0, upper=1.0,
                  meaning="probabilities t_0, t_1, ... of having 0, 1, ... offspring (must sum to 1)",
                  default=(1 / 3, 1 / 3, 1 / 3), default_origin="source",
                  default_reason="Watson's first illustration, p. 141: q = 2 and t_0 = t_1 = t_2 = 1/3",
                  source_symbol="t_0 ... t_q"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.2307/2841222",
        implemented_from="Watson & Galton, 'On the probability of the extinction of families', "
                         "J. Anthropol. Inst. 4, 138-144 (1875)",
        url="https://pdf.galton.org/essays/1870-1879/galton-1874-jaigi-family-extinction.pdf", read="sections",
        locations="pp. 139-143: problem statement; f_r(x) = f_{r-1}(f(x)); worked examples "
                  "(1 + x + x^2)/3 and (3 + x)^5/4^5 with extinction fractions by generation",
        notes=_SCAN + " Pages 138-143 read. Watson concludes (p. 143) that all surnames tend to "
              "extinction; that is wrong when the mean number of offspring exceeds 1 and is not "
              "implemented as a claim. Two of his printed values for the first example differ from "
              "exact iteration. Both are recorded in docs/REGISTRY_ISSUES.md.",
    ),
    analytic=("galton_watson_extinction", "galton_watson_ultimate_extinction"),
    verification=(
        "tests/verification/test_e6.py::test_extinction_iteration_reproduces_watson_binomial_table",
        "tests/verification/test_e6.py::test_extinction_iteration_against_watson_first_example",
        "tests/verification/test_e6.py::test_simulated_extinction_matches_iteration",
        "tests/verification/test_e6.py::test_simulated_generation_sizes_match_exact_distribution",
    ),
)

_ML_SILENT = ("The paper does not say how a unit is routed when a pair has several shortest paths, "
              "whether a path counts at its own end nodes, or whether overloaded nodes fail together "
              "or one at a time. Here the unit is split equally over the shortest paths, all nodes "
              "over capacity after a recomputation fail together, and the end-node convention is the "
              "parameter 'endpoints'.")

MOTTER_LAI = ModelSpec(
    id="PM-078", name="Motter–Lai", engine="E7",
    summary="Removing a node reroutes shortest paths; nodes pushed above their capacity fail in turn.",
    rule=LoadRule(load="shortest-path", tolerance="alpha"),
    params=(
        ParamSpec(name="alpha", symbol="α", meaning="tolerance: capacity is (1 + α) times the initial load",
                  lower=0.0),
        ParamSpec(name="attack", symbol="", kind="choice", choices=("random", "highest-load", "highest-degree"),
                  meaning="how the initially removed node(s) are chosen", default="random",
                  default_origin="chosen",
                  default_reason="the paper studies all three; random breakdown assumes nothing about an attacker"),
        ParamSpec(name="endpoints", symbol="", kind="choice", choices=("counted", "not-counted"),
                  meaning="whether a shortest path counts towards the load of its own two end nodes",
                  default="counted", default_origin="chosen",
                  default_reason="the paper is silent; with end nodes counted a node of degree 1 has a "
                                 "non-zero load, as a node that sends and receives should"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.66.065102",
        implemented_from="Motter & Lai, 'Cascade-based attacks on complex networks', Phys. Rev. E 66, 065102(R) "
                         "(2002) (arXiv:cond-mat/0301086v1)",
        url="https://arxiv.org/abs/cond-mat/0301086", read="full",
        locations="load definition; Eq. (1): C_j = (1 + alpha) L_j; failure when the load 'becomes larger "
                  "than the capacity'; Eq. (3): G = N'/N; Figs. 1-2 settings and the quantitative statements in the text",
        notes="Read as the arXiv v1 text; figures could not be read, only their captions. " + _ML_SILENT,
    ),
    verification=(
        "tests/verification/test_e7.py::test_load_matches_igraph_betweenness",
        "tests/verification/test_e7.py::test_cascade_on_hand_worked_graph",
        "tests/verification/test_e7.py::test_matches_independent_reference_implementation",
        "tests/verification/test_e7.py::test_homogeneous_network_does_not_cascade",
        "tests/verification/test_e7.py::test_scale_free_network_statements",
    ),
    notes=_ML_SILENT,
)

_BTW_OPEN = (
    "Points the paper leaves open, and what is done here. (1) The critical value K has no number: the paper "
    "says a shift of K only shifts z. K is the parameter 'threshold'. (2) The paper topples a site whose z "
    "'exceeds' K but also says the array stops when all z are 'less than' K; 'exceeds' is used, so z = K is "
    "stable. (3) 'Random initial conditions z >> K' has no distribution: integers uniform on K+1 .. "
    "K+initial_excess are used. (4) 'Fixed boundary conditions, z = 0 on boundaries' does not say whether "
    "the boundary is the outer row of the array or lies just outside it: here every site of the array is "
    "active and units sent over the edge are removed, so an array of side L here has L, not L-2, active rows. "
    "(5) The 'small local perturbation' is not defined: one unit is added to z at one site, which topples "
    "the site only if it was at K. (6) Whether the array is restored between perturbations is not said: "
    "here every run starts from an unchanged copy of a prepared array. (7) 'Number of affected sites' is "
    "taken as the number of distinct sites that toppled. (8) The rule is printed for two dimensions only; "
    "the one- and three-dimensional arrays the paper mentions are not implemented, and nothing is assumed "
    "about other graphs."
)

BTW_SANDPILE = ModelSpec(
    id="PM-086", name="Bak–Tang–Wiesenfeld sandpile", engine="E7",
    summary="A site above its critical value passes four units to its neighbours, which may topple in turn; "
            "one added unit can set off an avalanche of any size.",
    rule=SandpileRule(threshold="threshold", initial_excess="initial_excess", piles="piles",
                      pile_seed="pile_seed"),
    params=(
        ParamSpec(name="threshold", symbol="K", meaning="critical value: a site topples when its value exceeds it",
                  default=3.0, default_origin="chosen", source_symbol="K",
                  default_reason="the paper gives no number and states that shifting K only shifts z (p. 382); "
                                 "with 3 the stable values are 0 to 3 and can be read as a count of units"),
        ParamSpec(name="initial_excess", symbol="m", lower=1.0,
                  meaning="an array starts from whole numbers drawn uniformly from K+1 to K+m, then relaxes",
                  default=8.0, default_origin="chosen",
                  default_reason="the paper says only 'random initial conditions z >> K'; 8 starts every site "
                                 "unstable by up to two topplings. Measured slope of the size distribution on "
                                 "50 x 50 arrays: 0.99 to 1.02 for m = 4, 8, 16 and 32 (standard error about "
                                 "0.008 each), but 0.96 for m = 2, which leaves a nearly regular array"),
        ParamSpec(name="piles", symbol="", lower=1.0,
                  meaning="number of independently prepared arrays; each run uses one of them, drawn at random",
                  default=200.0, default_origin="source",
                  default_reason="Fig. 2 caption: distributions averaged over 200 samples"),
        ParamSpec(name="pile_seed", symbol="", lower=0.0,
                  meaning="whole number that fixes the prepared arrays (array i is built from this number and i)",
                  default=0.0, default_origin="chosen",
                  default_reason="any value serves; a fixed one makes the prepared arrays, and so every run, "
                                 "reproducible from the stored parameters"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.59.381",
        implemented_from="Bak, Tang, Wiesenfeld, 'Self-organized criticality: an explanation of 1/f noise', "
                         "Phys. Rev. Lett. 59, 381 (1987), the journal pages 381-384",
        url="https://doi.org/10.1103/physrevlett.59.381", read="full",
        locations="p. 382: the two-dimensional update (z - 4 at the site, + 1 at the four neighbours, when z "
                  "exceeds K), 'no parameters', fixed boundary with z = 0, preparation from random z >> K, "
                  "probing by local perturbations; p. 383: cluster size = number of affected sites from a seed "
                  "at one site, D(s) ~ s^-tau with tau = 0.98 (Fig. 2a, 50 x 50, 200 samples), lifetimes "
                  "weighted by s/t with alpha = 0.42 (Eq. 2, Fig. 3a)",
        notes="Read from a scan of the journal pages. " + _BTW_OPEN + " Not reproduced: the lifetime exponent "
              "alpha = 0.42; this implementation gives 0.49 to 0.52 depending on the fitted range, so it is "
              "not asserted. Differences from the later 'Abelian sandpile' convention: the pile is prepared by "
              "relaxing from far above the critical value, not built up grain by grain; the prepared array is "
              "probed and not driven continuously; size means distinct sites, not topplings (both are reported); "
              "the paper's z is a local slope or force, not a height.",
    ),
    analytic=("btw_reported_exponents",),
    verification=(
        "tests/verification/test_e7_sandpile.py::test_small_piles_worked_by_hand",
        "tests/verification/test_e7_sandpile.py::test_final_configuration_does_not_depend_on_toppling_order",
        "tests/verification/test_e7_sandpile.py::test_units_are_conserved_except_at_the_edge",
        "tests/verification/test_e7_sandpile.py::test_prepared_arrays_and_runs_are_reproducible",
        "tests/verification/test_e7_sandpile.py::test_size_distribution_slope_matches_paper",
        "tests/verification/test_e7_sandpile.py::test_unbounded_power_law_is_rejected_by_tail_fit",
    ),
    notes=_BTW_OPEN,
)

_CALLAWAY = ("Callaway, Newman, Strogatz, Watts, 'Network robustness and fragility: percolation on random "
             "graphs', Phys. Rev. Lett. 85, 5468 (2000) (arXiv:cond-mat/0007300v2)")

SITE_PERCOLATION = ModelSpec(
    id="PM-073", name="Site percolation", engine="E10",
    summary="Each node is kept with a fixed probability; what matters is the largest connected piece left.",
    rule=StructuralRule(process="site-percolation", occupation="occupation"),
    params=(ParamSpec(name="occupation", symbol="q", meaning="probability that a node is kept",
                      lower=0.0, upper=1.0),),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.85.5468",
        implemented_from=_CALLAWAY, url="https://arxiv.org/abs/cond-mat/0007300", read="full",
        locations="uniform site occupation, Eqs. (5)-(6); threshold Eq. (12): q_c = 1/G_1'(1); "
                  "giant component Eqs. (14)-(15)",
        notes="Only uniform occupation is implemented; the paper's degree-dependent occupation "
              "(Eq. 13, targeted removal) is not.",
    ),
    analytic=("poisson_site_percolation", "percolation_giant_fraction"),
    verification=(
        "tests/verification/test_e10.py::test_percolation_components_match_scipy[site-percolation]",
        "tests/verification/test_e10.py::test_site_percolation_matches_generating_function",
    ),
)

BOND_PERCOLATION = ModelSpec(
    id="PM-074", name="Bond percolation", engine="E10",
    summary="Each edge is kept with a fixed probability; what matters is the largest connected piece left.",
    rule=StructuralRule(process="bond-percolation", occupation="occupation"),
    params=(ParamSpec(name="occupation", symbol="q", meaning="probability that an edge is kept",
                      lower=0.0, upper=1.0),),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.85.5468",
        implemented_from=_CALLAWAY, url="https://arxiv.org/abs/cond-mat/0007300", read="full",
        locations="uniform bond occupation, Eq. (7) with H_1 from Eq. (5)",
        notes="The paper prints no separate threshold for bonds; q_c = 1/G_1'(1) follows from its "
              "Eqs. (5), (7) and (11) and is used only in the verification test.",
    ),
    analytic=("poisson_bond_percolation",),
    verification=(
        "tests/verification/test_e10.py::test_percolation_components_match_scipy[bond-percolation]",
        "tests/verification/test_e10.py::test_bond_percolation_matches_generating_function",
    ),
)

K_CORE = ModelSpec(
    id="PM-076", name="k-core percolation", engine="E10",
    summary="Nodes with fewer than k remaining neighbours are removed again and again; what is left is the k-core.",
    rule=StructuralRule(process="k-core", occupation="occupation", k="k"),
    params=(
        ParamSpec(name="k", symbol="k", meaning="minimum number of neighbours inside the core", lower=1.0),
        ParamSpec(name="occupation", symbol="p", meaning="probability that a node survives the initial random damage",
                  lower=0.0, upper=1.0, default=1.0, default_origin="chosen",
                  default_reason="no damage: the k-core of the graph as given (the source's p = 1 case)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.96.040601",
        implemented_from="Dorogovtsev, Goltsev, Mendes, 'k-core organization of complex networks', "
                         "Phys. Rev. Lett. 96, 040601 (2006) (arXiv:cond-mat/0509102v3)",
        url="https://arxiv.org/abs/cond-mat/0509102", read="full",
        locations="pruning rule (Introduction); Eqs. (1)-(4); Erdős–Rényi case, Eq. (11)",
    ),
    analytic=("poisson_k_core",),
    verification=(
        "tests/verification/test_e10.py::test_k_core_matches_igraph_coreness",
        "tests/verification/test_e10.py::test_k_core_matches_theory_on_poisson_graphs",
    ),
)

INTERDEPENDENT = ModelSpec(
    id="PM-080", name="Interdependent network failure", engine="E10",
    summary="Two networks whose nodes depend on each other: a failure in one cuts links in the other, back and forth.",
    rule=StructuralRule(process="mutual-percolation", occupation="p"),
    params=(ParamSpec(name="p", symbol="p", meaning="fraction of nodes that survive the initial attack "
                      "(1 - p is the registry's initial removal fraction)", lower=0.0, upper=1.0),),
    substrates=("multilayer",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nature08932",
        implemented_from="Buldyrev, Parshani, Paul, Stanley, Havlin, 'Catastrophic cascade of failures in "
                         "interdependent networks', Nature 464, 1025 (2010) (arXiv:0907.1182v1)",
        url="https://arxiv.org/abs/0907.1182", read="full",
        locations="Sec. II: one-to-one dependency and the stage-by-stage removal of edges joining "
                  "different clusters of the other network; Sec. IV Eqs. (15)-(22): Erdős–Rényi solution, "
                  "p_c = 2.4554/<k>, P_inf(p_c) = 1.2564/<k>",
        notes="Read as the arXiv v1 preprint, not the Nature text. Its abstract gives 2.445 where the body "
              "gives 2.4554; the body value is used (docs/REGISTRY_ISSUES.md). Node i of one layer depends "
              "on node i of the other, which is a random pairing when the layers are independent. The "
              "paper's general case of unequal dependencies is not solved there and not implemented.",
    ),
    analytic=("mutual_percolation_er", "mutual_percolation_er_threshold"),
    verification=(
        "tests/verification/test_e10.py::test_mutual_percolation_matches_brute_force",
        "tests/verification/test_e10.py::test_mutual_percolation_matches_er_theory",
        "tests/verification/test_e10.py::test_mutual_percolation_threshold",
    ),
)

ECHO_CHAMBERS = ModelSpec(
    id="PM-112", name="Echo-chamber radicalization", engine="E4",
    summary="Opinions on a two-sided issue: people who agree push each other to stronger views, people "
            "who disagree pull each other back, and everyone mostly talks to the like-minded.",
    rule=TemporalOdeRule(system="radicalization"),
    params=(
        ParamSpec(name="K", symbol="K", meaning="social interaction strength: how strongly one input moves an opinion",
                  lower=0.0),
        ParamSpec(name="alpha", symbol="α", meaning="controversialness of the issue: how steeply the influence "
                  "a person exerts grows with the strength of their opinion", lower=0.0),
        ParamSpec(name="beta", symbol="β", meaning="homophily: how strongly people prefer to contact others "
                  "with similar opinions (0 means no preference)", lower=0.0),
        ParamSpec(name="r", symbol="r", meaning="reciprocity: probability that a contacted person also "
                  "influences the one who contacted them", lower=0.0, upper=1.0,
                  default=0.5, default_origin="source",
                  default_reason="main text, p. 2: 'fix the reciprocity parameter to r = 0.5, where not "
                                 "differently indicated'"),
        ParamSpec(name="dt", symbol="dt", meaning="length of a time step: the contacts are redrawn after every step",
                  unit="time", lower=0.0, default=0.01, default_origin="source",
                  default_reason="main text, p. 2, and Supplemental Material, 'Numerical simulations': dt = 0.01"),
    ),
    substrates=("adaptive",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.124.048301",
        implemented_from="Baumann, Lorenz-Spreen, Sokolov, Starnini, 'Modeling echo chambers and polarization "
                         "dynamics in social networks', Phys. Rev. Lett. 124, 048301 (2020) (arXiv:1906.12325v2, "
                         "main text and Supplemental Material)",
        url="https://arxiv.org/abs/1906.12325", read="full",
        locations="Eq. (1): opinion dynamics; Eq. (2): homophily; p. 2: activity-driven network, parameters "
                  "and initial condition; Eq. (3) and Supplemental Material Eqs. (4)-(10): critical "
                  "controversialness; Supplemental Material, 'Numerical simulations': the five steps of the "
                  "algorithm, activity distribution, fourth-order Runge-Kutta with dt = 0.01; Fig. 1 caption",
        notes="Read as arXiv v2 (the version that carries the journal reference); text and captions were "
              "read, the figures themselves only through their captions and the text. The comparison with "
              "Twitter data (Figs. 3-4) is not part of the model. Points the source leaves open, and what "
              "was chosen: (1) how 'm distinct agents' are drawn from Eq. (2): one after another without "
              "replacement, each with probability proportional to its weight among those not yet chosen; "
              "(2) Eq. (2) is undefined when two opinions are exactly equal: such a peer is chosen before "
              "any peer at a finite distance, equal ones in random order (the limit of the formula); "
              "(3) which agent gets which of the 'uniformly spaced' initial opinions: node order, which is "
              "equivalent to any other assignment because activities are drawn independently; other initial "
              "opinions can be given as an explicit vector; (4) whether reciprocity is decided per contact "
              "or per active agent: per contact (step 3 of the algorithm speaks of 'the directed link'); "
              "(5) a pair linked twice in the same direction in one step counts once (A_ij is 0 or 1). "
              "K = 0 and alpha = 0 are allowed as limiting cases although the source states K, alpha > 0. "
              "Eq. (3) is a mean-field estimate that replaces all activities by their mean: the simulation "
              "agrees with it when activities are equal, and for the source's power-law activities the "
              "consensus becomes unstable at a lower alpha (see the verification tests).",
    ),
    analytic=("power_law_activity_mean", "radicalization_mean_field_rate", "radicalization_alpha_c",
              "radicalization_rate_from_activities"),
    verification=(
        "tests/verification/test_e4_temporal.py::test_activity_distribution_matches_source",
        "tests/verification/test_e4_temporal.py::test_time_averaged_network_matches_eq5",
        "tests/verification/test_e4_temporal.py::test_homophily_choice_follows_eq2",
        "tests/verification/test_e4_temporal.py::test_integration_matches_scipy_on_the_recorded_network",
        "tests/verification/test_e4_temporal.py::test_consensus_threshold_with_equal_activities_matches_eq3[1.0]",
        "tests/verification/test_e4_temporal.py::test_consensus_threshold_with_equal_activities_matches_eq3[2.0]",
        "tests/verification/test_e4_temporal.py::test_consensus_threshold_with_power_law_activities",
        "tests/verification/test_e4_temporal.py::test_figure_1_regimes",
        "tests/verification/test_e4_temporal.py::test_polarised_state_is_an_echo_chamber",
    ),
    notes="Runs on an activity-driven network (unde.graphs.activity_driven); its three parameters "
          "(contacts per activation m, activity exponent gamma, smallest activity epsilon) belong to the "
          "network. The source uses N = 1000, m = 10, gamma = 2.1, epsilon = 0.01.",
)

MAJORITY_RULE = ModelSpec(
    id="PM-107", name="Majority rule", engine="E1",
    summary="People meet in small groups, each group adopts the opinion of its majority, and a "
            "group split in half sides against the proposal.",
    rule=GroupUpdateRule(update="majority", states=("against", "in favour"), tie="against"),
    params=(),
    substrates=("higher-order",),
    source=SourceRef(
        registry_source="https://doi.org/10.1140/epjb/e20020045",
        implemented_from="Galam, 'Minority opinion spreading in random geometry', Eur. Phys. J. B 25, "
                         "403-406 (2002); read as the author's preprint arXiv:cond-mat/0203553v1 "
                         "(same paper, same DOI)",
        url="https://arxiv.org/abs/cond-mat/0203553", read="full",
        locations="model definition pp. 3-4 (Eqs. 1-3, local majority, tie against the proposal); "
                  "update map Eq. 4; worked series pp. 5, 7, 9; Table 1; Eqs. 6-7; Figs. 1-2",
        notes="The registry's parameter 'group size distribution' is the substrate here: the sizes of "
              "the hyperedges. The paper analyses an infinite population through the map of Eq. 4 and "
              "reports no simulation; the finite process run here is its verbal definition. Left open "
              "by the paper and chosen here: (1) how a finite population is divided: the set of group "
              "sizes is fixed (the paper: people meet again 'in the same cluster configuration') and "
              "people are reassigned to seats uniformly at random at every cycle; (2) a_i is read as the "
              "probability that a person, not a group, has size i, as the text before Eq. 4 says. "
              "Errors in the paper, not followed: Eq. 5 as printed (lower limit N[k/2]) counts minority "
              "outcomes for odd group sizes, so Eqs. 4 and 5 do not sum to 1; P- = 1 - P+ is used. "
              "'P+(t+m) = P+Y = 0' on p. 5 should read 1. Three printed series values (0.41, 0.41, "
              "0.30) differ from exact iteration of Eq. 4 (0.405, 0.415, 0.305) by up to 0.005 beyond "
              "rounding. The statement that the stable fixed points are always 0 and 1 fails when "
              "a_1 + 2 a_2 > 1 with larger groups present (unanimity is then unstable). The registry "
              "also claims static networks; the paper has none and that is not implemented.",
    ),
    analytic=("majority_rule_map", "majority_rule_faith_point", "majority_rule_unanimity_is_stable"),
    verification=(
        "tests/verification/test_e1_group.py::test_map_reproduces_printed_series",
        "tests/verification/test_e1_group.py::test_map_is_a_probability_and_symmetric_for_odd_groups",
        "tests/verification/test_e1_group.py::test_faith_points_match_table_and_text",
        "tests/verification/test_e1_group.py::test_unanimity_can_be_unstable",
        "tests/verification/test_e1_group.py::test_exact_small_case_matches_markov_chain",
        "tests/verification/test_e1_group.py::test_one_cycle_matches_eq4",
        "tests/verification/test_e1_group.py::test_large_population_follows_printed_series",
        "tests/verification/test_e1_group.py::test_faith_point_separates_outcomes",
    ),
    notes="Runs on a hypergraph in which every node belongs to exactly one group. The run ends when "
          "everyone holds the same opinion. There are no rate parameters: the outcome depends only on "
          "the group sizes and the initial number in favour.",
)

VICSEK = ModelSpec(
    id="PM-064", name="Vicsek", engine="E12",
    summary="Particles move at constant speed and keep turning to the average heading of the "
            "particles near them, with some random error.",
    rule=AgentRule(model="vicsek"),
    params=(
        ParamSpec(name="eta", symbol="η", meaning="noise: every new heading is off by a random angle "
                  "between -η/2 and +η/2", unit="radians", lower=0.0, upper=6.283185307179586),
        ParamSpec(name="L", symbol="L", meaning="side of the square the particles move in "
                  "(what leaves on one side re-enters on the opposite side)", unit="length", lower=0.0),
        ParamSpec(name="v", symbol="v", meaning="distance a particle travels per time step", unit="length",
                  lower=0.0, default=0.03, default_origin="source",
                  default_reason="'We used v = 0.03 in the simulations we report on' (text after Eq. 2; Fig. 1 caption)"),
        ParamSpec(name="r", symbol="r", meaning="interaction radius: a particle averages over the particles "
                  "at most this far away", unit="length", lower=0.0, default=1.0, default_origin="source",
                  default_reason="the source uses the interaction radius as its unit of length, r = 1"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.75.1226",
        implemented_from="Vicsek, Czirók, Ben-Jacob, Cohen, Shochet, 'Novel type of phase transition in a system "
                         "of self-driven particles', Phys. Rev. Lett. 75, 1226 (1995) (arXiv:cond-mat/0611743v1)",
        url="https://arxiv.org/abs/cond-mat/0611743", read="full",
        locations="Eq. (1): position update with the velocity of time t; Eq. (2) and the sentence after it: "
                  "new heading = direction of the mean of sin and cos over the particles within r (the particle "
                  "itself included) plus a uniform random angle in [-η/2, η/2]; Eq. (3): order parameter v_a; "
                  "initial condition (random positions and headings), r = 1, Δt = 1, v = 0.03: the paragraph "
                  "around Eqs. (1)-(2); Fig. 2a and its caption (N and L of each curve)",
        notes="Read as the arXiv v1 text, which is the authors' copy of the PRL paper. The source gives no "
              "values for η, N or L that could serve as defaults (they are what it varies), so η and L have "
              "none and N is the run's count. The text states its critical-noise estimate 'for ρ = 0.4' while "
              "the systems of Fig. 2a all have ρ = N/L² = 4; the engine does not use that estimate. The numbers "
              "of Fig. 2a are not reproduced: at ρ = 4 this implementation of Eq. (2) gives higher v_a than "
              "the figure (N = 40, η = 2.7: 0.71 against 0.60) and matches it only with noise 1.2 times wider "
              "than the figure's axis says; see test_vicsek_order_falls_with_noise. The source "
              "does not say what the mean heading is when the summed vector is exactly zero (it cannot be for "
              "a particle alone and has probability zero otherwise): the code then uses heading 0. The source "
              "does not say over which time steps v_a was averaged; 'late_mean_order_parameter' averages over "
              "the second half of the run, which is our choice.",
    ),
    analytic=("vicsek_random_headings_order", "vicsek_order_upper_bound"),
    verification=(
        "tests/verification/test_e12.py::test_cell_list_neighbours_equal_brute_force",
        "tests/verification/test_e12.py::test_vicsek_trajectory_identical_with_brute_force_search",
        "tests/verification/test_e12.py::test_vicsek_matches_independent_implementation",
        "tests/verification/test_e12.py::test_vicsek_two_particles_by_hand",
        "tests/verification/test_e12.py::test_vicsek_zero_noise_aligns",
        "tests/verification/test_e12.py::test_vicsek_maximal_noise_is_random_headings",
        "tests/verification/test_e12.py::test_vicsek_noise_is_uniform_on_the_stated_interval",
        "tests/verification/test_e12.py::test_vicsek_order_falls_with_noise",
    ),
)

HEGSELMANN_KRAUSE = ModelSpec(
    id="PM-049", name="Hegselmann–Krause", engine="E12",
    summary="Everyone repeatedly replaces their opinion by the average of all opinions close enough to their own.",
    rule=AgentRule(model="hegselmann-krause"),
    params=(ParamSpec(name="epsilon", symbol="ε", meaning="confidence bound: an agent takes into account "
                      "exactly the opinions that differ from its own by at most ε", lower=0.0),),
    substrates=("none",),
    source=SourceRef(
        registry_source="Hegselmann & Krause 2002 (JASSS, no DOI)",
        implemented_from="Hegselmann, Krause, 'Opinion dynamics and bounded confidence: models, analysis and "
                         "simulation', Journal of Artificial Societies and Social Simulation 5(3), paper 2 (2002)",
        url="https://www.jasss.org/5/3/2.html", read="sections",
        locations="Sec. 2, Eq. (2.3) and model (BC): equal-weight average over I(i, x) = {j : |x_i - x_j| ≤ ε}, "
                  "simultaneous updating; Sec. 3 D: Properties I-IV and the remarks on five and six agents, "
                  "Result 6 (stabilisation in finite time); Sec. 4.1: random start profile on [0, 1], runs "
                  "'until the dynamics becomes stable', Figs. 4, 5, 7, 8 (regular start profiles)",
        notes="Read: Secs. 1, 2, 3 D and 4.1 of the journal's own PDF. Not read closely: Secs. 3 A-C (the "
              "linear models), 4.2-4.3 and the appendix. Only the uniform, symmetric confidence bound of "
              "Secs. 2-3 is implemented; the asymmetric (ε_l, ε_r) and opinion-dependent bounds of "
              "Secs. 4.2-4.3 are not. The registry row claims network substrates and speaks of 'neighbours'; "
              "in the source every agent can hear every other and the only restriction is the confidence "
              "bound, so the model runs without a network. The source prints no value of ε that could serve "
              "as a default. A 'regular' start profile is not defined by formula in the source; the tests "
              "use equally spaced opinions from 0 to 1 inclusive. Whether two opinions exactly ε apart hear "
              "each other ('≤' in Eq. 2.3) is decided in floating point: it is exact for numbers that are "
              "exact in binary, and can go either way for decimal fractions such as 0.3 - 0.1 against 0.2.",
    ),
    verification=(
        "tests/verification/test_e12.py::test_hk_matches_exact_rational_reference",
        "tests/verification/test_e12.py::test_hk_two_agents_by_hand",
        "tests/verification/test_e12.py::test_hk_small_groups_property_iv",
        "tests/verification/test_e12.py::test_hk_order_and_splits_properties_i_ii",
        "tests/verification/test_e12.py::test_hk_regular_profiles_of_the_source",
        "tests/verification/test_e12.py::test_hk_random_start_examples_of_fig_2",
    ),
)

DC_POWER_FLOW = ModelSpec(
    id="PM-149", name="DC power flow", engine="E13",
    summary="Power fed in and drawn at the nodes spreads over the lines in proportion to how "
            "easily each line carries it.",
    rule=NetworkSolveRule(problem="dc-power-flow"),
    params=(
        ParamSpec(name="injections", symbol="P", kind="vector",
                  meaning="power fed in at each node, one value per node in node order: positive "
                          "for supply, negative for demand, 0 for neither; they must sum to zero "
                          "within every connected part of the network",
                  source_symbol="P_i"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/3199524.3199559",
        implemented_from="Cetinay, Soltan, Kuipers, Zussman, Van Mieghem, 'Analyzing cascading failures in "
                         "power grids under the AC and DC power flow models', ACM SIGMETRICS Perform. Eval. "
                         "Rev. 45(3), 198-203 (2018), accepted author manuscript from the TU Delft repository",
        url="https://repository.tudelft.nl/file/File_ed8a6bea-6338-4781-b54e-73366ff1d50d", read="full",
        locations="Sec. 2.2: the three linearisation conditions and the DC power flow equations "
                  "P_i = sum_k B_ik (theta_i - theta_k) (Eq. 4); Sec. 3.2: the flow on line {i, k} is "
                  "|P_ik|, the flows do not depend on the slack node, and a solution exists for a "
                  "connected network with balanced supply and demand; Sec. 3: each connected "
                  "component operates on its own",
        notes="The line susceptances B_ik are the edge weights (1 on an unweighted network, the library's "
              "convention). Only the power flow equations are implemented, not the paper's cascade model "
              "(line capacities, load shedding, outage rules) and not its AC equations. The paper prints "
              "no worked DC example: its numbers are for IEEE test networks solved with MATPOWER, whose "
              "data were not read. Supply and demand that do not balance are refused; the paper's "
              "balancing rules belong to its cascade model. The reference node (angle 0) is the "
              "lowest-numbered node of each connected part; the flows do not depend on it.",
    ),
    verification=(
        "tests/verification/test_e13.py::test_dc_flow_matches_independent_dense_solve",
        "tests/verification/test_e13.py::test_dc_flow_obeys_kirchhoff_laws",
        "tests/verification/test_e13.py::test_dc_flow_on_hand_worked_networks",
        "tests/verification/test_e13.py::test_dc_flow_is_slack_independent_and_linear",
        "tests/verification/test_e13.py::test_dc_flow_large_networks_iterative_path",
    ),
)

_FUSE_OPEN = (
    "Points the paper leaves open and what is done here. (1) The paper says 'L x L' without saying "
    "whether L counts nodes or bonds; here the network and the two bars are whatever you supply, and "
    "the system length used to normalise the voltage is the smallest number of links between the "
    "bars. (2) When several fuses are equally hot (always the case in an undiluted lattice) the "
    "paper does not say which burns; here the first in link order (links sorted by their lower and "
    "then their higher node number). (3) The paper solves the voltages by Gauss-Seidel relaxation on "
    "the conducting backbone; here by a direct sparse solve on every part connected to a bar, which "
    "gives the same voltages."
)

RANDOM_FUSE = ModelSpec(
    id="PM-188", name="Random fuse network", engine="E13",
    summary="A network of identical fuses between two bars: the fuse under the highest voltage burns "
            "out, the current finds new routes, and this repeats until the network is cut in two.",
    rule=NetworkSolveRule(problem="fuse", occupation="p"),
    params=(
        ParamSpec(name="p", symbol="p", lower=0.0, upper=1.0,
                  meaning="probability that a link is a fuse to begin with; otherwise it is an insulator"),
        ParamSpec(name="positive", symbol="", kind="vector", lower=0.0,
                  meaning="node numbers that form the bar held at the applied voltage"),
        ParamSpec(name="negative", symbol="", kind="vector", lower=0.0,
                  meaning="node numbers that form the bar held at voltage zero"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1051/jphyslet:019850046013058500",
        implemented_from="de Arcangelis, Redner, Herrmann, 'A random fuse model for breaking processes', "
                         "J. Physique Lett. 46, L-585 - L-590 (1985), the journal's pages as hosted by S. Redner",
        url="https://sites.santafe.edu/~redner/pubs/pdf/jpl46-L585.pdf", read="full",
        locations="p. L-586: the model (square lattice, a fuse with probability p, resistance 1 and "
                  "critical voltage 1, irreversible burning) and the procedure (solve the node voltages, "
                  "find the hottest bond, set the external voltage so that it just burns, divide that "
                  "voltage by the system length, remove the bond, solve again, until the network is in "
                  "two pieces); Fig. 2 caption (bars on two opposite sides, free sides); p. L-588: V_in, "
                  "V_fin, G_in, G_fin and the statements about p = 1; Fig. 3 (values read off the plot)",
        notes="The registry lists a 'threshold distribution' as a key parameter. The paper has none: all "
              "fuses are identical (threshold 1) and the disorder is which links are fuses. A weighted "
              "network is therefore refused. The registry's 'applied voltage' is not a free parameter "
              "either: the paper adjusts it after every burning. The paper prints 'At p = 1, V_fin equals "
              "unity' with a reason (equal drop across every bond) that applies to the intact network, "
              "and says two sentences later that V_fin is considerably smaller than V_in near p = 1; "
              "V_in = 1 is what is verified. The exponents z, x, t, v were not reproduced (no attempt). "
              "The six voltages printed in the caption of Fig. 2 (about 0.1 on a 20 x 20 lattice at "
              "p = 0.7) could not be reproduced with the normalisation the text defines and Fig. 3 uses "
              "(which gives about 0.3 to 0.6 here); they are not asserted. " + _FUSE_OPEN,
    ),
    analytic=("uniform_lattice_conductance",),
    verification=(
        "tests/verification/test_e13.py::test_fuse_series_and_parallel_by_hand",
        "tests/verification/test_e13.py::test_fuse_voltages_match_independent_dense_solve",
        "tests/verification/test_e13.py::test_fuse_undiluted_lattice_statements",
        "tests/verification/test_e13.py::test_fuse_last_fuse_carries_the_whole_current",
        "tests/verification/test_e13.py::test_fuse_matches_independent_reference_implementation",
        "tests/verification/test_e13.py::test_fuse_voltages_match_figure_3",
    ),
    notes=_FUSE_OPEN,
)

_AUCTION_OPEN = (
    "Points the paper leaves open and what is done here. (1) Starting point: the paper allows any "
    "prices with an empty assignment; here all prices start at 0, as in the paper's own example "
    "(Fig. 6). (2) Ties: of equally good objects a person bids for the first in its list; of equal "
    "highest bids the lowest-numbered person wins. (3) A person with a single admissible object has "
    "no second-best value; the paper allows any bid from the current price plus epsilon upwards, and "
    "here it bids exactly the price plus epsilon. (4) The paper assumes whole-number values; other "
    "values are accepted, and then only the bound N x epsilon holds."
)

AUCTION = ModelSpec(
    id="PM-296", name="Auction algorithm", engine="E8",
    summary="Persons bid for objects. Each unassigned person bids for the object it values most at "
            "current prices; the highest bidder takes the object and its price rises, until everyone has one.",
    rule=AssignmentRule(method="auction", increment="epsilon"),
    params=(
        ParamSpec(name="epsilon", symbol="ε", lower=0.0,
                  meaning="bid increment: the least amount by which a bid raises a price. The final "
                          "assignment is within N × ε of the best total value, and is the best one when "
                          "the values are whole numbers and ε < 1/N (N persons)",
                  source_symbol="epsilon"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/bf02186476",
        implemented_from="Bertsekas, 'The auction algorithm: a distributed relaxation method for the "
                         "assignment problem', Annals of Operations Research 14, 105-123 (1988), the "
                         "journal's pages as hosted by the author",
        url="https://web.mit.edu/dimitrib/www/TheAuctionAP.pdf", read="full",
        locations="Sec. 2: the assignment problem, profit margin (Eq. 1), epsilon-complementary slackness "
                  "(Eq. 4), bidding phase (Eqs. 5-7) and assignment phase (Eq. 8); Sec. 3: Proposition 1 "
                  "(within N epsilon of optimal; optimal for integer values if epsilon < 1/N), Proposition 2 "
                  "(termination if a complete assignment exists), facts a) and b), and the example of Fig. 6",
        notes="Implemented: the synchronous (Jacobi) algorithm of Sec. 2 with a fixed epsilon. Not "
              "implemented: epsilon-scaling (end of Sec. 3; its formula is not legible in the copy read), "
              "the Gauss-Seidel and asynchronous variants, and the asymmetric problem. The computing times "
              "of Sec. 5 (NETGEN problems on a VAX) were not reproduced. The network is read as persons "
              "(nodes 0 to N-1) and objects (nodes N to 2N-1) with the value of a pair as the weight of "
              "the link between them; a link of value exactly 0 cannot be stored as a link, so add the "
              "same constant to every value, which does not change which assignment is best. "
              + _AUCTION_OPEN,
    ),
    analytic=("auction_value_bound",),
    verification=(
        "tests/verification/test_e8.py::test_auction_is_optimal_for_integer_values",
        "tests/verification/test_e8.py::test_auction_on_sparse_problems",
        "tests/verification/test_e8.py::test_auction_within_n_epsilon_for_any_epsilon",
        "tests/verification/test_e8.py::test_epsilon_complementary_slackness_every_round",
        "tests/verification/test_e8.py::test_figure_6_rounds_grow_like_c_over_epsilon",
        "tests/verification/test_e8.py::test_engine_run_matches_kernel_and_scipy",
    ),
    notes=_AUCTION_OPEN,
)

_OWES = ("The network is a network of obligations: an edge u -> v of weight w means that u owes v "
         "the amount w (an unweighted edge is an obligation of 1; an undirected edge is a pair of "
         "equal obligations in both directions).")

_EN_OPEN = ("The paper's algorithm section assumes a unique clearing vector (guaranteed for 'regular' "
            "systems, Theorem 2). Here the iteration is run for any system; started from full payment "
            "it then ends at the greatest clearing vector (checked in the tests against a linear "
            "program). The paper does not discuss rounding: a node counts as defaulting when what it "
            "has is below what it owes by more than 1e-12 of what it owes.")

EISENBERG_NOE = ModelSpec(
    id="PM-088", name="Eisenberg–Noe", engine="E11",
    summary="Firms owe each other money; each pays what it owes if it can and everything it has if it "
            "cannot. The payments that are consistent with each other are found round by round.",
    rule=ClearingRule(process="payments", external="external_assets"),
    params=(
        ParamSpec(name="external_assets", symbol="e", kind="scalar-or-node-vector", lower=0.0,
                  meaning="cash each node receives from outside the network (the paper's operating "
                          "cash flow; the registry's external assets): one number for all nodes or one per node"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1287/mnsc.47.2.236.9835",
        implemented_from="Eisenberg & Noe, 'Systemic Risk in Financial Systems', Management Science 47(2), "
                         "236-249 (2001), the published article",
        url="https://ms.mcmaster.ca/tom/Research%20Papers/EiseNoe01.pdf", read="sections",
        locations="Sec. 2.2: liabilities matrix, Eqs. (1)-(2), Definition 1 (limited liability, absolute "
                  "priority, proportionality); Sec. 2.3: the map Phi and Theorem 1; Sec. 2.4: Definitions 2-5 "
                  "and Theorem 2 (statements); Sec. 3.1: default set, the map FF, the sequence (FDS) and "
                  "Lemma 3; Sec. 3.2: programming problem and Lemma 4; Appendix 2 (example)",
        notes="Read as a scanned copy of the published article (JSTOR scan) on a university web page; the "
              "text layer is an OCR, so formulas were reconstructed from the surrounding definitions and "
              "cross-checked against the restatement in Rogers & Veraart (2013). Not read: Sec. 4 "
              "(comparative statics), Sec. 5 and the proofs in Appendix 1. " + _OWES + " " + _EN_OPEN,
    ),
    verification=(
        "tests/verification/test_e11.py::test_eisenberg_noe_appendix_example",
        "tests/verification/test_e11.py::test_eisenberg_noe_hand_worked_chain",
        "tests/verification/test_e11.py::test_eisenberg_noe_matches_linear_program",
        "tests/verification/test_e11.py::test_eisenberg_noe_satisfies_definition_and_lemma_3",
        "tests/verification/test_e11.py::test_eisenberg_noe_matches_picard_iteration",
    ),
    notes=_OWES + " " + _EN_OPEN,
)

_RV_OPEN = ("Of the clearing vectors that may exist, the greatest is computed (the paper's algorithm GA; "
            "the paper argues it is the one of practical interest). The paper does not discuss rounding: "
            "a bank counts as insolvent when its assets are below its obligations by more than 1e-12 of "
            "its obligations.")

ROGERS_VERAART = ModelSpec(
    id="PM-134", name="Rogers–Veraart", engine="E11",
    summary="Clearing of interbank payments when default is costly: a bank that cannot pay recovers "
            "only part of its assets, so losses are amplified as they spread.",
    rule=ClearingRule(process="payments", external="external_assets", recovery_external="alpha",
                      recovery_interbank="beta"),
    params=(
        ParamSpec(name="external_assets", symbol="e", kind="scalar-or-node-vector", lower=0.0,
                  meaning="net assets of each bank from outside the network: one number for all banks "
                          "or one per bank"),
        ParamSpec(name="alpha", symbol="α", lower=0.0, upper=1.0,
                  meaning="share of its outside assets a defaulting bank recovers (above 0, at most 1)"),
        ParamSpec(name="beta", symbol="β", lower=0.0, upper=1.0,
                  meaning="share of the payments it receives from other banks a defaulting bank recovers "
                          "(above 0, at most 1)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1287/mnsc.1120.1569",
        implemented_from="Rogers & Veraart, 'Failure and Rescue in an Interbank Network', working-paper "
                         "version dated 23 September 2011 (SSRN 1932911) of Management Science 59(4), 882-898 (2013)",
        url="https://typeset.io/pdf/failure-and-rescue-in-an-interbank-network-3zqqfoh4pv.pdf", read="sections",
        locations="Sec. 2: Definitions 2.1-2.6 (clearing vector, Eq. 1), Definition 2.9 (value of a bank); "
                  "Sec. 3: Theorem 3.1, Example 3.3, Definition 3.6 (algorithm GA), Theorem 3.8, "
                  "Definition 3.9; Lemma 4.8; Sec. 5.1-5.3: Lemmas 5.2 and 5.6, Eq. (21)",
        notes="Read as the authors' 2011 working paper (the submitted version listed as the open copy of "
              "this article; fetched from a mirror of the SSRN file), not the published text. Not read: "
              "Sec. 4 on rescue consortia beyond Lemma 4.8, Sec. 6, the appendices except the proofs of "
              "Lemmas 5.2 and 5.6. Rescue consortia and mergers are not implemented. In this version "
              "Eq. (14) prints the payment of the defaulting bank as a + αγ(1+ε); Definition 2.6 and the "
              "proof of Lemma 5.2 give βa + αγ(1+ε), which is what the implementation produces (the two "
              "agree for β = 1). " + _OWES + " " + _RV_OPEN,
    ),
    analytic=("rogers_veraart_circular", "rogers_veraart_star", "minimum_outside_assets"),
    verification=(
        "tests/verification/test_e11.py::test_rogers_veraart_example_3_3",
        "tests/verification/test_e11.py::test_rogers_veraart_circular_lemma_5_2",
        "tests/verification/test_e11.py::test_rogers_veraart_star_lemma_5_6",
        "tests/verification/test_e11.py::test_rogers_veraart_asymmetric_example_minimum_assets",
        "tests/verification/test_e11.py::test_rogers_veraart_loss_identity_lemma_4_8",
        "tests/verification/test_e11.py::test_rogers_veraart_is_greatest_clearing_vector",
        "tests/verification/test_e11.py::test_rogers_veraart_without_costs_is_eisenberg_noe",
    ),
    notes=_OWES + " " + _RV_OPEN,
)

_DR_OPEN = ("The paper writes A_ij for the amount i has invested in j; here that amount is the weight of "
            "the edge j -> i, so that distress travels along the edges. Eq. (4) lists overlapping cases; "
            "following the text, a distressed node becomes inactive one step later and an undistressed "
            "node whose distress becomes positive becomes distressed. Every node, inactive ones included, "
            "keeps receiving distress (stated in the Supplementary Information). The run starts at the "
            "paper's time 1, shown as round 0. The rescaled impact matrix of the paper's empirical "
            "application (its factor α and the capitalisation ratio) is a proxy for missing exposure "
            "data and is not implemented.")

DEBTRANK = ModelSpec(
    id="PM-089", name="DebtRank", engine="E11",
    summary="A bank in distress passes a share of its distress to each bank that has lent to it, once; "
            "DebtRank is the share of the system's economic value that ends up affected.",
    rule=ClearingRule(process="debtrank", equity="equity", shock="psi", value="economic_value"),
    params=(
        ParamSpec(name="equity", symbol="E", kind="scalar-or-node-vector", lower=0.0,
                  meaning="capital buffer of each node (must be positive): one number for all nodes or one per node"),
        ParamSpec(name="psi", symbol="ψ", lower=0.0, upper=1.0, default=1.0, default_origin="source",
                  default_reason="Methods: for a single starting node 'it is of interest to set ψ = 1', a default "
                                 "of that node; also used in the worked example of the Supplementary Information",
                  meaning="initial distress of the starting nodes, between 0 and 1 (1 means default)"),
        ParamSpec(name="economic_value", symbol="v", kind="choice", choices=("lending", "equal"),
                  default="lending", default_origin="source",
                  default_reason="Methods: v_j = A_j / Σ A_l, a node's share of all amounts lent; the paper "
                                 "allows other proxies and its worked example uses equal values",
                  meaning="how much each node counts when distress is added up: its share of all amounts "
                          "lent, or the same for every node"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/srep00541",
        implemented_from="Battiston, Puliga, Kaushik, Tasca, Caldarelli, 'DebtRank: Too Central to Fail? "
                         "Financial Networks, the FED and Systemic Risk', Scientific Reports 2, 541 (2012), "
                         "open access, with its Supplementary Information",
        url="https://www.nature.com/articles/srep00541", read="sections",
        locations="Methods, 'DebtRank. Methodology': impact W_ij = min{1, A_ji/E_j}, economic value v_j, "
                  "Eqs. (3)-(5); 'DebtRank. Empirical application' (read, not implemented); Supplementary "
                  "Information Sec. 3.2.1 (worked example, Fig. 5) and Sec. 3.2.2 (impact matrix, Fig. 6)",
        notes="Not read closely: the Results on the FED data set and the other Methods subsections. " + _DR_OPEN,
    ),
    verification=(
        "tests/verification/test_e11.py::test_debtrank_supplementary_worked_example",
        "tests/verification/test_e11.py::test_debtrank_impact_matrix_example",
        "tests/verification/test_e11.py::test_debtrank_hand_worked_cases",
        "tests/verification/test_e11.py::test_debtrank_matches_independent_reference",
        "tests/verification/test_e11.py::test_debtrank_on_a_tree_is_a_product_of_impacts",
    ),
    notes=_OWES + " " + _DR_OPEN,
)

SUPERMARKET = ModelSpec(
    id="PM-283", name="Supermarket model (power of two choices)", engine="E9",
    summary="Each arriving customer looks at a few servers chosen at random and joins the "
            "shortest of those queues.",
    rule=QueueRule(process="supermarket"),
    params=(
        ParamSpec(name="servers", symbol="n", meaning="number of servers, each with its own queue",
                  lower=1.0),
        ParamSpec(name="arrival_rate", symbol="λ", meaning="arrival rate per server, in units of the "
                  "service rate (customers arrive at rate λ × n in total); must be below 1",
                  unit="1/time", lower=0.0, upper=1.0),
        ParamSpec(name="choices", symbol="d", meaning="number of servers each arriving customer samples",
                  lower=1.0),
        ParamSpec(name="sampling", symbol="", kind="choice",
                  choices=("with-replacement", "without-replacement"),
                  meaning="whether a customer may sample the same server more than once",
                  default="with-replacement", default_origin="source",
                  default_reason="Secs. 1 and 2.1 define the model with replacement; the paper's own "
                                 "simulations (Sec. 4) sample without replacement"),
        ParamSpec(name="warmup", symbol="", meaning="time at the start of the run left out of the "
                  "reported averages (customers who arrive before it are not counted)", unit="time",
                  lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="no warm-up: the averages cover the whole run from the empty system, "
                                 "the quantity bounded in Theorem 5; the paper's simulations discard "
                                 "the first 10,000 of 100,000 'time steps'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/71.963420",
        implemented_from="Mitzenmacher, 'The power of two choices in randomized load balancing', IEEE "
                         "Trans. Parallel Distrib. Syst. 12(10), 1094-1104 (2001), the author's copy of "
                         "the published article",
        url="https://www.eecs.harvard.edu/~michaelm/postscripts/tpds2001.pdf", read="sections",
        locations="model definition (Secs. 1, 2.1); limiting equations, Eq. (1); fixed point, Lemma 2; "
                  "expected time, Corollary 2 and T_1 = 1/(1 - lambda); Theorems 5-6; Sec. 4 with "
                  "Tables 1-2 (simulation settings and printed values)",
        notes="Read in full except the proofs of Theorems 2-4 and the appendix on Kurtz's theorem, which "
              "were skimmed. The service rate is 1, as in the paper, and fixes the unit of time. The "
              "paper breaks ties 'arbitrarily'; here the first sampled of the tied servers is taken, "
              "which is a uniformly random one of them. Runs start empty, as in the paper. The paper does "
              "not say whether its simulation 'time steps' are units of time or events; the tests read "
              "them as units of time, and its Tables 1 and 3 are reproduced on that reading. Table 1 "
              "prints the prediction for d = 2, lambda = 0.80 as 1.9475; Corollary 2 gives 1.9474 (a "
              "misprint: the table's own relative error matches 1.9473). The registry lists a static network as substrate; the paper has "
              "no network (any customer may sample any server), so the model runs without one.",
    ),
    analytic=("supermarket_tail", "supermarket_expected_time"),
    verification=(
        "tests/verification/test_e9.py::test_supermarket_one_choice_is_mm1",
        "tests/verification/test_e9.py::test_supermarket_small_system_matches_markov_chain[with-replacement]",
        "tests/verification/test_e9.py::test_supermarket_small_system_matches_markov_chain[without-replacement]",
        "tests/verification/test_e9.py::test_supermarket_fixed_point_formulas",
        "tests/verification/test_e9.py::test_supermarket_reproduces_table_1[2]",
        "tests/verification/test_e9.py::test_supermarket_reproduces_table_1[3]",
        "tests/verification/test_e9.py::test_supermarket_reproduces_table_1[5]",
        "tests/verification/test_e9.py::test_supermarket_approaches_fixed_point_with_more_servers",
    ),
)

PRIORITY_LIST = ModelSpec(
    id="PM-214", name="Priority-queue burst model", engine="E9",
    summary="Someone with a fixed-length to-do list always does the most urgent task next; most "
            "tasks are done at once and a few wait a very long time.",
    rule=QueueRule(process="priority-list"),
    params=(
        ParamSpec(name="list_length", symbol="L", meaning="number of tasks on the list (constant)",
                  lower=1.0),
        ParamSpec(name="p", symbol="p", meaning="probability that the highest-priority task is executed; "
                  "otherwise a task chosen uniformly from the list is executed", lower=0.0, upper=1.0),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nature03459",
        implemented_from="Barabási, 'The origin of bursts and heavy tails in human dynamics', Nature 435, "
                         "207 (2005) (arXiv:cond-mat/0505371v1)",
        url="https://arxiv.org/abs/cond-mat/0505371", read="full",
        locations="model definition (the two paragraphs before Eq. (1)); Eqs. (1)-(2); Fig. 3 caption: "
                  "uniform priorities, L = 100, T = 10^6, p = 0.99999 and p = 0.00001",
        notes="Read as the arXiv v1 preprint, not the Nature text; the Supplementary Information was not "
              "read. Priorities are uniform on [0, 1], as in the paper's simulations; with p = 1 only "
              "their order matters. The list starts with L new tasks. A task's waiting time is the "
              "number of steps from the step at which it was added to the step at which it is executed, "
              "so the shortest possible wait is 1 (the convention of the paper's f(x, t), t = 1, 2, ...). "
              "Tasks still on the list when the run ends have no waiting time and are not counted. "
              "With probability 1 - p the task is chosen from the whole list, the highest-priority one "
              "included. The paper's variable-length variant (Cobham's queue) is not implemented.",
    ),
    analytic=("priority_list_random_wait", "priority_list_at_once"),
    verification=(
        "tests/verification/test_e9.py::test_priority_list_random_choice_is_geometric",
        "tests/verification/test_e9.py::test_priority_list_strict_priority_exact_transient",
        "tests/verification/test_e9.py::test_priority_list_matches_reference_implementation",
        "tests/verification/test_e9.py::test_priority_list_heavy_tail",
    ),
)

# ---------------------------------------------- batch 6: differential equations
SWING = ModelSpec(
    id="PM-117", name="Second-order Kuramoto (swing equation)", engine="E4",
    summary="A power grid as coupled rotating machines: generators feed power in, consumers take "
            "it out, and lines carry power between machines whose phases differ. Inertia lets a "
            "short fault throw the grid out of step for good.",
    rule=OdeRule(system="swing", variables=("theta", "velocity")),
    params=(
        ParamSpec(name="power", symbol="P", kind="scalar-or-node-vector",
                  meaning="power fed in at each node: positive for a generator, negative for a "
                          "consumer; one number for all nodes or one per node",
                  source_symbol="P_i (Eq. 21), W_i (Eq. 20)"),
        ParamSpec(name="coupling", symbol="K", lower=0.0,
                  meaning="largest power a line can carry; multiplied by the weight of the line "
                          "if lines have weights",
                  source_symbol="K (Eq. 16), P^MAX (Eq. 21)"),
        ParamSpec(name="damping", symbol="α", kind="scalar-or-node-vector", lower=0.0,
                  meaning="dissipation: one number for all nodes or one per node", unit="1/time",
                  default=0.1, default_origin="source",
                  default_reason="captions of Figs. 4, 5 and 6: 'Dissipation is α = 0.1'"),
        ParamSpec(name="start", symbol="start", kind="choice", choices=("locked", "random"),
                  meaning="where a run starts when no initial values are given: in the "
                          "phase-locked state (all nodes turning together), or from random "
                          "phases at zero velocity",
                  default="locked", default_origin="source",
                  default_reason="Fig. 4b and 4c: the grid is in steady operation before the "
                                 "fault. How that state is computed (Newton's method from equal "
                                 "phases) is ours"),
        ParamSpec(name="fault_node", symbol="f", lower=0.0,
                  meaning="index of the node where the fault occurs; its received power is "
                          "recorded over time",
                  default=0.0, default_origin="chosen",
                  default_reason="a node has to be named; the source perturbs its consumers "
                                 "one at a time (Figs. 4-7)"),
        ParamSpec(name="fault_power", symbol="ΔP",
                  meaning="extra power the faulty node absorbs while the fault lasts (0: no fault)",
                  default=0.0, default_origin="chosen",
                  default_reason="no fault unless asked for; the source uses ΔP = 1 and 1.5 "
                                 "(Fig. 4) and searches for the smallest ΔP that breaks the "
                                 "grid (Figs. 5-7)",
                  source_symbol="ΔP, ΔP_1"),
        ParamSpec(name="fault_start", symbol="t_f", lower=0.0, meaning="time at which the fault begins",
                  unit="time", default=50.0, default_origin="source",
                  default_reason="Fig. 4a: the pulse is drawn starting at time 50"),
        ParamSpec(name="fault_duration", symbol="Δt", lower=0.0, meaning="how long the fault lasts",
                  unit="time", default=2.0, default_origin="source",
                  default_reason="Fig. 4 caption: 'The duration is Δt = 2 units'"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1140/epjb/e2008-00098-8",
        implemented_from="Filatrella, Nielsen, Pedersen, 'Analysis of a power grid using a "
                         "Kuramoto-like model', Eur. Phys. J. B 61, 485 (2008); read as the authors' "
                         "arXiv version arXiv:0705.1305v2 (the resubmitted manuscript)",
        url="https://arxiv.org/abs/0705.1305", read="full",
        locations="Eqs. (16) and (20): the model on a network with adjacency a_ij; Eq. (21): the "
                  "circuit of Fig. 3a; Eq. (22) and Fig. 3c: lines with different P^MAX; Fig. 4 and "
                  "its caption: the fault (ΔP for a time Δt) and α = 0.1; Figs. 5-7: thresholds",
        notes="The registry row lists inertia as a parameter. The source's equation is written in "
              "normalised units in which the inertia does not appear: it is absorbed into α "
              "(Eq. 17), K (Eq. 18) and the powers (Eq. 19). The model is implemented in those "
              "units. Edge weights multiply the coupling, so that every line can have its own "
              "P^MAX (Eq. 22). The fault lowers the power of one node by ΔP during "
              "[t_f, t_f + Δt): Fig. 4a plots the absorbed power of the consumer rising from 2 to "
              "3. The source gives no value of P^MAX for Fig. 4 and does not say how 'unstable' "
              "is decided in Figs. 5-7. power_received is K sum_j a_ij sin(θ_j − θ_i) at the "
              "fault node, positive when power flows in; Fig. 4 plots the same quantity with the "
              "opposite sign. The source assumes the same dissipation everywhere in Eq. (15) but "
              "varies it between generators and consumers in Fig. 7, hence one value per node is "
              "accepted. The phase-locked start exists only if the lines can carry the power; "
              "otherwise the run is refused and initial values or start = 'random' are needed.",
    ),
    analytic=("swing_synchronous_frequency", "swing_mean_frequency", "swing_free_rotor",
              "swing_star_locked_difference"),
    verification=(
        "tests/verification/test_e4_swing.py::test_swing_matches_independent_integration",
        "tests/verification/test_e4_swing.py::test_swing_uncoupled_rotors_closed_form",
        "tests/verification/test_e4_swing.py::test_swing_mean_frequency_closed_form",
        "tests/verification/test_e4_swing.py::test_swing_locked_state_of_fig_3a",
        "tests/verification/test_e4_swing.py::test_swing_fig_4_fault_outcomes",
        "tests/verification/test_e4_swing.py::test_swing_fig_5a_thresholds",
    ),
)

REPLICATOR = ModelSpec(
    id="PM-053", name="Replicator dynamics", engine="E4",
    summary="Shares of competing strategies in a large population: a strategy's share grows when "
            "it earns more than the population average and shrinks when it earns less.",
    rule=OdeRule(system="replicator", variables=("s",)),
    params=(
        ParamSpec(name="payoff", symbol="A", kind="vector",
                  meaning="payoff matrix, row by row: entry (i, j) is the payoff to strategy i "
                          "against strategy j; n × n numbers for n strategies",
                  default=(2.0, 1.0, 5.0, 5.0, 1.0, 0.0, 1.0, 4.0, 3.0), default_origin="source",
                  default_reason="Sec. 3, p. 151: the matrix with rows (2, 1, 5), (5, α, 0), "
                                 "(1, 4, 3), with α = 1, the case worked through on p. 153"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/0025-5564(78)90077-9",
        implemented_from="Taylor, Jonker, 'Evolutionarily stable strategies and game dynamics', "
                         "Mathematical Biosciences 40, 145-156 (1978)",
        url="http://www.dklevine.com/archive/refs4457.pdf", read="full",
        locations="Eq. (2): ds_i/dt = s_i [F(i|s) − F(s|s)]; Sec. 2, p. 148: linear games, "
                  "F(i|p) = a_i p and F(q|p) = qAp; Sec. 3, pp. 150-153: the two example matrices, "
                  "their equilibria and eigenvalues; Sec. 4: the linearisation and its matrix G",
        notes="Read from a scan of the published article with an OCR text layer; the matrices and "
              "displayed formulas were read from the page images. The source defines the dynamic "
              "for any fitness function F(i|s); implemented is the linear game, fitness = A s, "
              "which is what the registry's parameter (a payoff matrix) describes. The source's "
              "discrete-generation dynamic (Eqs. 3-4) is not implemented. The source gives no "
              "initial shares: by default they are drawn uniformly from all possible mixes, "
              "afresh in every realisation, unless given. The equations are integrated for "
              "the logarithms of the shares, which is the same dynamic and keeps shares positive "
              "and accurate when they become very small. A strategy with share 0 stays at 0. "
              "The model is aggregate: it has no network.",
    ),
    analytic=("replicator_interior_equilibrium", "replicator_stability_eigenvalues",
              "replicator_is_regular_ess", "replicator_constant_advantage"),
    verification=(
        "tests/verification/test_e4_replicator.py::test_replicator_matches_independent_integration",
        "tests/verification/test_e4_replicator.py::test_replicator_two_strategies_closed_form",
        "tests/verification/test_e4_replicator.py::test_replicator_taylor_jonker_equilibria",
        "tests/verification/test_e4_replicator.py::test_replicator_stable_below_alpha_3_unstable_above",
        "tests/verification/test_e4_replicator.py::test_replicator_spiral_rate_of_cyclic_game",
    ),
)

CORE_PERCOLATION = ModelSpec(
    id="PM-243", name="Core percolation", engine="E10",
    summary="A node with a single neighbour is removed together with that neighbour, again and again; "
            "what is left when no such node remains is the core.",
    rule=StructuralRule(process="leaf-removal"),
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.109.205703",
        implemented_from="Liu, Csóka, Zhou, Pósfai, 'Core percolation on complex networks', "
                         "Phys. Rev. Lett. 109, 205703 (2012) (arXiv:1206.2550v2)",
        url="https://arxiv.org/abs/1206.2550", read="full",
        locations="greedy leaf removal: second paragraph of the introduction; Eqs. (1)-(5): alpha, beta, "
                  "core size n_core and core edges l_core; Sec. II: Erdős–Rényi case, f(x) = "
                  "exp(-c exp(-c x)) - x and threshold c* = e; Fig. 5 caption: N = 10^5, 20 realisations",
        notes="Read as the arXiv v2 preprint, not the journal text. The model has no parameter: the "
              "network is the only input. The paper states that the core does not depend on the order in "
              "which leaves are removed; the order used here (leaves in order of node number, one pass "
              "per stage) is one such order, so the node states 'leaf or isolated' and 'neighbour of a "
              "leaf' say how a node went in this order and are not the paper's alpha- and beta-removable "
              "categories. The paper's core of a directed network (leaf removal on the bipartite graph "
              "of out-copies and in-copies, Eqs. 6-10) is not implemented as a mode; it can be computed "
              "by building that bipartite graph and running this model on it.",
    ),
    analytic=("core_percolation", "core_percolation_poisson"),
    verification=(
        "tests/verification/test_e10_core.py::test_core_does_not_depend_on_removal_order[2.0]",
        "tests/verification/test_e10_core.py::test_core_does_not_depend_on_removal_order[3.2]",
        "tests/verification/test_e10_core.py::test_core_does_not_depend_on_removal_order[4.5]",
        "tests/verification/test_e10_core.py::test_trees_have_no_core_and_leafless_graphs_are_all_core",
        "tests/verification/test_e10_core.py::test_core_matches_theory_on_poisson_graphs[3.0]",
        "tests/verification/test_e10_core.py::test_core_matches_theory_on_poisson_graphs[4.0]",
        "tests/verification/test_e10_core.py::test_core_matches_theory_on_poisson_graphs[6.0]",
        "tests/verification/test_e10_core.py::test_core_appears_at_mean_degree_e",
    ),
)

_HINRICHSEN = ("Hinrichsen, 'Non-equilibrium critical phenomena and phase transitions into absorbing "
               "states', Adv. Phys. 49, 815 (2000) (arXiv:cond-mat/0001070v2)")

DIRECTED_PERCOLATION = ModelSpec(
    id="PM-075", name="Directed percolation", engine="E10",
    summary="Every arrow of a directed network is open with a fixed probability; what matters is how far "
            "one can get from the starting nodes by following open arrows.",
    rule=DirectedPercolationRule(element="bond", occupation="p"),
    variants={"site": DirectedPercolationRule(element="site", occupation="p")},
    params=(ParamSpec(name="p", symbol="p", meaning="probability that an arrow is open (variant 'site': "
                      "that a node is open)", lower=0.0, upper=1.0),),
    source=SourceRef(
        registry_source="https://doi.org/10.1080/00018730050198152",
        implemented_from=_HINRICHSEN, url="https://arxiv.org/abs/cond-mat/0001070", read="sections",
        locations="Sec. 3.1: geometric definition, the dynamic interpretation and the update rule Eq. (80) "
                  "of directed bond percolation on the diagonal square lattice, Figs. 10-12; Sec. 3.2 up "
                  "to the contact process: Domany–Kinzel automaton Eqs. (82)-(84), bond and site "
                  "directed percolation as its special cases, Table 1 (critical points); Sec. 3.3: "
                  "Eqs. (93)-(94) and (118)-(120); Sec. 3.4: seed simulations Eqs. (125)-(128), Table 2 "
                  "(exponents, d = 1 column)",
        notes="Read as the arXiv v2 preprint of the review the registry cites; of its 153 pages only the "
              "sections listed were read. The review defines the model on the diagonal square lattice "
              "(build it with the 'directed_lattice' generator: one row per time step); here the same "
              "rule runs on any directed graph. On a graph with directed cycles a node that has been "
              "reached stays in the cluster and is not activated again (the geometric definition: the "
              "cluster is the set of nodes joined to the start by an open directed path). In the site "
              "variant the starting nodes are active whatever their own state. The other lattice models "
              "of the review (contact process, Ziff–Gulari–Barshad, the general Domany–Kinzel "
              "automaton with two free probabilities) are not implemented.",
    ),
    analytic=("directed_percolation_critical_points", "directed_percolation_exponents",
              "domany_kinzel_probabilities"),
    verification=(
        "tests/verification/test_e10_directed.py::test_cluster_is_what_open_arcs_reach[bond]",
        "tests/verification/test_e10_directed.py::test_cluster_is_what_open_arcs_reach[site]",
        "tests/verification/test_e10_directed.py::test_one_step_follows_the_domany_kinzel_probabilities[bond]",
        "tests/verification/test_e10_directed.py::test_one_step_follows_the_domany_kinzel_probabilities[site]",
        "tests/verification/test_e10_directed.py::test_survival_matches_exact_enumeration[bond-3]",
        "tests/verification/test_e10_directed.py::test_survival_matches_exact_enumeration[site-4]",
        "tests/verification/test_e10_directed.py::test_critical_point_and_exponents[bond]",
        "tests/verification/test_e10_directed.py::test_critical_point_and_exponents[site]",
    ),
)

_INVASION_NOTE = (
    "The sink is the set of nodes through which the displaced defender leaves (the paper's exit face); "
    "the paper leaves its choice to the problem at hand, so it has no default. 'Breakthrough' is the "
    "first move that takes a sink node (the paper's point where 'the invader first percolates'). With "
    "stop_at = 'end' the invader goes on, sink nodes included, until nothing on its boundary can be "
    "taken: the paper does not say whether exit-face sites are themselves invaded, and that they are "
    "is a choice made here. With trapping, a defender node is trapped once no path of defender nodes "
    "joins it to a sink node that is still defender. The paper's measurements over the central part of "
    "an L x 2L lattice are not built in: a run reports the whole network, and the per-node output "
    "(order of invasion, random number) allows any region to be measured. Variant 'bond' puts the "
    "random numbers on the edges and takes the boundary edge with the smallest one, the node at its far "
    "end becoming invaded (the paper's second version, described in its introduction); the paper says "
    "trapping is then a correlated site-bond problem and gives no rule for it, so the bond variant "
    "runs without trapping only. Random numbers are drawn afresh in every realisation; resistances "
    "supplied by the user are not supported."
)

INVASION_PERCOLATION = ModelSpec(
    id="PM-077", name="Invasion percolation", engine="E10",
    summary="An invader grows from its starting nodes one node at a time, always taking the node on its "
            "boundary that offers the least resistance.",
    rule=InvasionRule(element="site", sink="sink", stop_at="stop_at", trapping="trapping"),
    variants={"bond": InvasionRule(element="bond", sink="sink", stop_at="stop_at", trapping="trapping")},
    params=(
        ParamSpec(name="sink", symbol="sink", kind="vector", lower=0.0,
                  meaning="numbers of the nodes through which the defender escapes (the exit face)"),
        ParamSpec(name="stop_at", symbol="stop", kind="choice", choices=("breakthrough", "end"),
                  meaning="where the run ends: when the invader first reaches the sink, or when it can "
                          "take nothing more",
                  default="breakthrough", default_origin="chosen",
                  default_reason="the configuration the paper studies first (Sec. 2: 'the point in time "
                                 "when the invader first percolates'); the paper also studies the end "
                                 "point, with trapping"),
        ParamSpec(name="trapping", symbol="trapping", kind="choice", choices=("off", "on"),
                  meaning="whether defender nodes cut off from the sink can no longer be invaded",
                  default="off", default_origin="chosen",
                  default_reason="the paper treats both; without trapping is the case it presents first "
                                 "and relates to ordinary percolation"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1088/0305-4470/16/14/028",
        implemented_from="Wilkinson, Willemsen, 'Invasion percolation: a new form of percolation theory', "
                         "J. Phys. A: Math. Gen. 16, 3365 (1983)",
        url="https://www.physics.purdue.edu/flow/MMproject/Wilkinson1983.pdf", read="full",
        locations="Sec. 1: site and bond versions, trapping; Sec. 2: the rule (uniform random numbers, "
                  "smallest number on the interface), the L x 2L geometry with periodic sides, "
                  "Eqs. (2.1)-(2.2) and (2.9), Table 1 (thresholds), Table 2 (exponents); Sec. 3: relation to "
                  "ordinary percolation (the cluster of numbers up to p*)",
        notes="Read as a copy of the published article hosted on a university course page (the "
              "publisher's page refused automated access); the text layer of the scan is OCR and the "
              "curves of Figs. 1-5 could not be read as numbers. " + _INVASION_NOTE,
    ),
    analytic=("invasion_percolation_reported",),
    verification=(
        "tests/verification/test_e10_invasion.py::test_matches_reference_implementation[off]",
        "tests/verification/test_e10_invasion.py::test_matches_reference_implementation[on]",
        "tests/verification/test_e10_invasion.py::test_breakthrough_is_at_the_spanning_threshold",
        "tests/verification/test_e10_invasion.py::test_bond_version_grows_the_minimum_spanning_tree",
        "tests/verification/test_e10_invasion.py::test_invader_fraction_exponent_without_trapping",
        "tests/verification/test_e10_invasion.py::test_invader_fraction_exponent_with_trapping",
    ),
)

DEFFUANT_WEISBUCH = ModelSpec(
    id="PM-048", name="Deffuant–Weisbuch", engine="E12",
    summary="Two people meet at random; if their opinions are close enough, each moves part of the "
            "way towards the other.",
    rule=AgentRule(model="deffuant-weisbuch"),
    params=(
        ParamSpec(name="epsilon", symbol="ε", source_symbol="d",
                  meaning="confidence bound (the source's threshold d): two agents who meet adjust "
                          "their opinions only if these differ by less than ε", lower=0.0),
        ParamSpec(name="mu", symbol="μ", meaning="convergence parameter: the fraction of the difference "
                  "by which each of the two moves towards the other (0.5: both take the midpoint)",
                  lower=0.0, upper=0.5, default=0.5, default_origin="source",
                  default_reason="every complete-mixing result shown uses μ = 0.5 (captions of Figs. 1-4); "
                                 "the source takes μ 'between 0 and 0.5' (Sec. 2.1) and uses 0.3 on the "
                                 "lattice (Figs. 5-6)"),
    ),
    substrates=("none", "static"),
    source=SourceRef(
        registry_source="https://doi.org/10.1142/s0219525900000078",
        implemented_from="Deffuant, Neau, Amblard, Weisbuch, 'Mixing beliefs among interacting agents', "
                         "Advances in Complex Systems 3, 87-98 (2000); read as the authors' manuscript "
                         "deposited at HAL (hal-02580278v1, same title, authors and DOI)",
        url="https://hal.inrae.fr/hal-02580278v1/file/Deffuant2001.pdf", read="full",
        locations="Sec. 2.1: a random pair meets and, if |x - x'| < d, x becomes x + μ(x' - x) and x' becomes "
                  "x' + μ(x - x') (the two unnumbered equations, called equations 1 and 2 in Sec. 2.2), μ "
                  "between 0 and 0.5; Sec. 2.2: N = 1000, opinions start uniform on [0, 1], one random pair "
                  "per time step, Figs. 1-4 and the estimate of at most 1/(2d) peaks; Sec. 3: on a network a "
                  "pair is drawn at random among connected agents, square lattice, Figs. 5-7",
        notes="The mathematics of the deposited PDF is typeset in fonts that carry no text layer; the "
              "equations and all symbols were read from the rendered pages. Implemented: Secs. 2 and 3. Not "
              "implemented: the binary opinion vectors of Sec. 4 (a different state space and rule). The "
              "source states no stopping rule; its runs last a fixed number of meetings. Chosen here: a run "
              "ends ('absorbed') when no pair that can meet has opinions more than 1e-9 and less than ε "
              "apart; small groups left behind converge slowly (their members seldom meet), so many runs "
              "end at the step limit instead. One step of the engine is N meetings (our choice; it only "
              "sets how often the series is recorded) and the time axis counts meetings. 'Opinion groups' "
              "are sets of opinions separated by gaps of at least ε; the source counts 'peaks' and leaves "
              "out 'wings' of a few percent without defining either by formula. A pair 'randomly selected "
              "among connected agents' is read as a uniformly random link. The source gives no value of d "
              "that could serve as a default (it is what Figs. 1-6 vary). The captions of Figs. 1 and 2 say "
              "that one time unit is 1000 sampled pairs, with an axis running to 50,000; the convergence "
              "shown (near 20,000 for N = 2000, d = 0.5) is what this implementation gives if the axis "
              "counts single pairs. Fig. 1's caption has N = 2000 where the text says N = 1000. The "
              "registry row names higher-order and adaptive substrates; the source has neither and they "
              "are not implemented.",
    ),
    analytic=("deffuant_variance_factor", "deffuant_peak_estimate"),
    verification=(
        "tests/verification/test_batch6_opinion.py::test_deffuant_two_agents_by_hand",
        "tests/verification/test_batch6_opinion.py::test_deffuant_matches_independent_implementation",
        "tests/verification/test_batch6_opinion.py::test_deffuant_mean_is_kept_and_variance_decays_as_derived",
        "tests/verification/test_batch6_opinion.py::test_deffuant_number_of_peaks_of_fig_4",
        "tests/verification/test_batch6_opinion.py::test_deffuant_on_a_network_only_linked_agents_meet",
        "tests/verification/test_batch6_opinion.py::test_deffuant_lattice_of_figs_5_and_6",
    ),
    notes="Without a network any two agents can meet and the number of agents is the run's count. On a "
          "network the agents are the nodes (the count is not used) and only linked agents meet.",
)

NAMING_GAME = ModelSpec(
    id="PM-111", name="Naming game", engine="E12",
    summary="Agents invent words for an object and, by talking in pairs, end up all using the same word.",
    rule=AgentRule(model="naming-game"),
    params=(),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1088/1742-5468/2006/06/p06014",
        implemented_from="Baronchelli, Felici, Loreto, Caglioti, Steels, 'Sharp transition towards shared "
                         "vocabularies in multi-agent systems', J. Stat. Mech. (2006) P06014; read as the "
                         "authors' arXiv version physics/0509075v2 (26 June 2006, same paper)",
        url="https://arxiv.org/abs/physics/0509075", read="full",
        locations="Sec. 2: the rules of a game (speaker and hearer picked at random, invention when the "
                  "inventory is empty, success and failure) and the reduction to one object, M = 1; "
                  "Sec. 3: observables N_w, N_d, S, Fig. 2 and its caption (N = 1000, 3000 runs), the "
                  "absorbing state, the early behaviour N_w = 2t, N_d = t, S ≈ 3t/N²; Fig. 3 and Eq. (1) "
                  "(exponents 3/2; a specific word is played with probability one over the inventory size)",
        notes="The model has no parameters; the number of agents is the run's count. The rule list says the "
              "speaker 'retrieves a word from its inventory' without saying how; the text after Eq. (1) "
              "gives the probability of playing a specific word as one over the inventory size, 'following "
              "the model rules', so the word is drawn uniformly. 'Two players are picked at random and one "
              "of them plays as speaker' is read as a uniformly random ordered pair of different agents. "
              "One step of the engine is N games (our choice; it only sets how often the series is "
              "recorded); the time axis counts games, as in the source, and the run ends at the game in "
              "which every agent is left with the same single word. The 'success rate' series is the share "
              "of successful games within each step of one run; the source's S(t) is the same quantity "
              "averaged over runs. The registry row claims a static network and 'no parameters beyond "
              "topology'; in the source every agent can play with every other ('no specific underlying "
              "topology'), so the model runs without a network. S(t) ≈ 3t/N² is stated without derivation "
              "('details will be reported elsewhere'); here it holds within 8 % up to "
              "t = 10 N and the measured rate is 11 to 18 % below it at t = 15 N to 20 N (N = 1000), where "
              "the inset of Fig. 2c shows the curves still together. Not checked: the Weibull form of "
              "the time distributions, Eqs. (2)-(4) (β ≈ 7/6, word ranking), the collapse of Fig. 3d.",
    ),
    analytic=("naming_game_words_invented", "naming_game_early_success_rate"),
    verification=(
        "tests/verification/test_batch6_opinion.py::test_naming_game_two_agents_by_hand",
        "tests/verification/test_batch6_opinion.py::test_naming_game_matches_exact_enumeration",
        "tests/verification/test_batch6_opinion.py::test_naming_game_matches_independent_implementation",
        "tests/verification/test_batch6_opinion.py::test_naming_game_half_the_agents_invent_a_word",
        "tests/verification/test_batch6_opinion.py::test_naming_game_curves_of_fig_2",
        "tests/verification/test_batch6_opinion.py::test_naming_game_scaling_of_fig_3",
    ),
)

SZNAJD = ModelSpec(
    id="PM-106", name="Sznajd", engine="E1",
    summary="On a chain of people with two possible opinions, a pair of neighbours who agree "
            "convinces the people next to them; a pair who disagree makes them disagree too.",
    rule=PairInfluenceRule(states=("A", "B"), disagreement="oppose"),
    variants={"agreement-only": PairInfluenceRule(states=("A", "B"), disagreement="nothing")},
    params=(),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1142/s0129183100000936",
        implemented_from="Sznajd-Weron, Sznajd, 'Opinion evolution in closed community', Int. J. Mod. Phys. C "
                         "11, 1157-1165 (2000); read as the authors' arXiv version cond-mat/0101130v2 "
                         "(17 January 2001, same paper)",
        url="https://arxiv.org/abs/cond-mat/0101130", read="full",
        locations="Sec. 2: rules (r1) and (r2) on a chain of Ising spins and the three steady states; Sec. 3: "
                  "'standard Monte Carlo simulation with random updating', free boundary conditions, "
                  "N = 1000, random start, final states with probability 0.25, 0.25 and 0.5, relaxation in "
                  "about 10^4 MCS, Eq. (1), the random and cluster starts with concentration c_B, Fig. 5; "
                  "Sec. 5: the variant that keeps (r1) and skips (r2)",
        notes="Implemented: the isolated system of Secs. 2-3 and, as the variant 'agreement-only', the rule "
              "of Sec. 5 that keeps (r1) and drops (r2). Not implemented: the information noise p of "
              "Sec. 4; the source says an individual 'instead of following the dynamic rules, will make a "
              "random decision' with probability p, but not when that is decided or what a random "
              "decision is. Left open by the source and chosen here: (1) 'random updating' is "
              "read as drawing one of the N - 1 neighbouring pairs uniformly at random for every update; "
              "(2) at a free end the neighbour that does not exist is skipped; (3) one Monte Carlo step "
              "(MCS) is N updates. The source defines the rules on a chain only, so the network must be a "
              "chain with free ends; the registry row claims static networks in general, which the "
              "source does not define (on a network with triangles a node next to both members of a "
              "disagreeing pair would get two contradictory instructions). The registry files the model "
              "under 'group' interactions; in the source a pair acts on its two outer neighbours. The "
              "'mean opinion' series is the m of the source's Eq. (1) with A counted as +1 and B as -1 "
              "(the source does not say which opinion is which spin). Rules "
              "(r1) and (r2) together say that the left outer neighbour copies the right member of the "
              "pair and the right outer neighbour copies the left member whether the pair agrees or "
              "not: every other site of the chain forms a voter model of its own (our observation, used "
              "in the tests; not stated in the source). The statistics of single opinion changes "
              "(decision time τ, exponent 3/2, Fig. 4) and the autocorrelation of Fig. 3 were not checked.",
    ),
    analytic=("sznajd_half_chain_consensus", "sznajd_final_state_estimate"),
    verification=(
        "tests/verification/test_batch6_opinion.py::test_sznajd_updates_by_hand",
        "tests/verification/test_batch6_opinion.py::test_sznajd_matches_exact_markov_chain[oppose]",
        "tests/verification/test_batch6_opinion.py::test_sznajd_matches_exact_markov_chain[nothing]",
        "tests/verification/test_batch6_opinion.py::test_sznajd_half_chains_are_voter_models",
        "tests/verification/test_batch6_opinion.py::test_sznajd_random_start_ends_as_the_source_reports",
        "tests/verification/test_batch6_opinion.py::test_sznajd_final_states_of_fig_5",
    ),
    notes="Runs on a chain: a path graph, or a one-dimensional lattice that is not periodic. The initially "
          "chosen nodes hold opinion B. The run ends when nothing can change: everyone agrees, or, in the "
          "main rule, neighbours disagree all along the chain.",
)

_IMITATION_NOTE = (
    "A node's neighbours are chosen uniformly at random, so networks with link weights are refused, "
    "and the network must be undirected. A node without neighbours never copies. The run is cut "
    "into steps of one unit of time and the counts are recorded at the end of each."
)

NOISY_VOTER = ModelSpec(
    id="PM-109", name="Noisy voter", engine="E1",
    summary="Everyone keeps copying the opinion of a random neighbour, and now and then changes "
            "opinion for no reason, so the population never settles for good.",
    rule=ImitationRule(states=("0", "1"), clock="continuous", copy_rate="copy_rate", noise="noise_rate"),
    params=(
        ParamSpec(name="copy_rate", symbol="h", unit="1/time", lower=0.0,
                  meaning="rate at which each node copies the opinion of one neighbour chosen at random",
                  default=1.0, default_origin="source",
                  default_reason="Sec. V.A.2.d: the imitation term of the rates w± is n(N − n)/N, that is, "
                                 "one imitation per agent per unit of time (Table II writes the same model "
                                 "with copy rate 1 − 2Q and noise rate Q)"),
        ParamSpec(name="noise_rate", symbol="ε", unit="1/time", lower=0.0,
                  meaning="rate at which each node changes to the other opinion spontaneously",
                  source_symbol="ε (Sec. V.A.2.d); Q in Table II"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.48550/arXiv.2507.11521",
        implemented_from="Starnini, Baumann, Galla, Garcia, Iñiguez, Karsai, Lorenz, Sznajd-Weron, "
                         "'Opinion dynamics: Statistical physics and beyond', arXiv:2507.11521v2 "
                         "(20 May 2026)",
        url="https://arxiv.org/abs/2507.11521", read="sections",
        locations="Sec. IV.A.1 (voter model, the paragraphs on the noisy voter and on update order); "
                  "Sec. IV.B.2 'Independent behavior as spontaneous opinion change: the noisy voter "
                  "model' with Fig. 9 and its caption (N = 500, ε = 1/2000 and ε = 1/50); Sec. V.A.2.d "
                  "'An example: the noisy voter model' (rates w±, Eqs. 18-19); Sec. V.B.1 with Table II "
                  "(rates F and R of the noisy voter on networks)",
        notes="The registry's source is this review (83 pages), not a paper that introduces the model; "
              "only the sections listed were read. It defines the model twice, consistently: with "
              "all-to-all interaction by the rates w+ = n(N − n)/N + ε(N − n) and w− = n(N − n)/N + εn "
              "for the number n of agents in opinion 1 (Sec. V.A.2.d), and on a network by the rates at "
              "which a node of degree k with m neighbours in opinion 1 changes, F = Q + (1 − 2Q) m/k and "
              "R = Q + (1 − 2Q)(k − m)/k (Table II). Both are 'copy a random neighbour at rate h, change "
              "spontaneously at rate ε' (h = 1 and h = 1 − 2Q, ε = Q), which is what runs here; 'noise' "
              "means a change to the other opinion, not a fresh random choice. On a complete network of "
              "N nodes a node has N − 1 neighbours, so the copying term is n(N − n)/(N − 1); the all-to-all "
              "rates of Sec. V.A.2.d, which divide by N, are obtained exactly with copy_rate = (N − 1)/N. "
              "Eq. 18 is a Fokker-Planck approximation: it gives the shape of the exact stationary "
              "distribution away from the two ends, not its normalisation when εN < 1 (REGISTRY_ISSUES 9.D.2). "
              "Not implemented: more than two opinions, nonlinear copying, zealots, ageing (other "
              "sections of the review).",
    ),
    analytic=("noisy_voter_mean_fraction", "noisy_voter_stationary_density",
              "noisy_voter_stationary_counts", "voter_mean_opinion"),
    verification=(
        "tests/verification/test_e1_imitation.py::test_noisy_voter_small_network_matches_exact_markov_chain",
        "tests/verification/test_e1_imitation.py::test_noisy_voter_mean_follows_eq19",
        "tests/verification/test_e1_imitation.py::test_noisy_voter_stationary_distribution_formulas",
        "tests/verification/test_e1_imitation.py::test_noisy_voter_two_regimes_of_fig9",
    ),
    notes=_IMITATION_NOTE + " With noise there is no end state: a run needs a time limit.",
)

ZEALOT_VOTER = ModelSpec(
    id="PM-174", name="Zealot voter", engine="E1",
    summary="Everyone copies the opinion of a random neighbour, except that one individual, the "
            "zealot, also keeps returning to the opinion it favours.",
    rule=ImitationRule(states=("-1", "+1"), clock="continuous", copy_rate="copy_rate",
                       biased_nodes="zealots", bias_rate="zealot_rate"),
    params=(
        ParamSpec(name="copy_rate", symbol="c", unit="1/time", lower=0.0,
                  meaning="rate at which each node, the zealot included, copies the opinion of one "
                          "neighbour chosen at random",
                  default=1.0, default_origin="chosen", default_reason=_TIME_UNIT,
                  source_symbol="2/τ = 2dβ on the d-dimensional lattice (Eq. 1)"),
        ParamSpec(name="zealot_rate", symbol="γ", unit="1/time", lower=0.0,
                  meaning="rate at which a zealot holding −1 switches to +1, whatever its neighbours think"),
        ParamSpec(name="zealots", symbol="", kind="vector", lower=0.0,
                  meaning="node numbers of the zealots",
                  default=(0.0,), default_origin="source",
                  default_reason="one zealot, at the site labelled 0 (text before Eq. 1); on a periodic "
                                 "lattice every site is equivalent, on other networks node 0 is whichever "
                                 "node carries that number"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.91.028701",
        implemented_from="Mobilia, 'Does a single zealot affect an infinite group of voters?', Phys. Rev. "
                         "Lett. 91, 028701 (2003); read as the author's preprint arXiv:cond-mat/0304670v2 "
                         "(same paper)",
        url="https://arxiv.org/abs/cond-mat/0304670", read="full",
        locations="model definition and spin-flip rate, Eq. 1; equation for the local magnetisation, "
                  "Eq. 3; one dimension, Eqs. 8-11; two dimensions, Eqs. 12-16; three dimensions, "
                  "Eqs. 17-19 with the printed values at r = (3,1,0) and (3,1,1); total magnetisation, Eq. 20",
        notes="The registry describes zealots as 'nodes that never change opinion' and lists 'number and "
              "placement of zealots' as parameters. The paper's zealot is different: it takes part in the "
              "voter dynamics like everyone else and can be talked into −1, and in addition switches from "
              "−1 back to +1 at rate γ. That is what is implemented; a zealot that never changes is the "
              "limit of large γ. The paper has one zealot on a hypercubic lattice and remarks that the "
              "method covers several inhomogeneities; a list of zealots, all favouring +1 at the same "
              "rate, on any undirected network is allowed here. On a lattice the paper's rate (Eq. 1) is "
              "β for each neighbour that disagrees, which equals copying a random neighbour at rate "
              "2dβ; on a network whose nodes differ in degree the two readings differ, and the paper's "
              "verbal definition (choose an individual, give it the opinion of a randomly chosen "
              "neighbour) is followed. The paper's results are for an infinite lattice; on a finite "
              "connected network every run ends with everyone at +1.",
    ),
    analytic=("voter_mean_opinion", "zealot_magnetization_1d", "zealot_stationary_magnetization_3d",
              "zealot_stationary_magnetization_3d_continuum", "cubic_lattice_green"),
    verification=(
        "tests/verification/test_e1_imitation.py::test_zealot_small_network_matches_exact_markov_chain",
        "tests/verification/test_e1_imitation.py::test_zealot_local_magnetisation_follows_eq3",
        "tests/verification/test_e1_imitation.py::test_zealot_one_dimensional_asymptotics_eq9_eq11",
        "tests/verification/test_e1_imitation.py::test_zealot_three_dimensional_values_printed_in_the_paper",
    ),
    notes=_IMITATION_NOTE,
)

Q_VOTER = ModelSpec(
    id="PM-105", name="q-voter", engine="E1",
    summary="A voter asks q neighbours: if they all agree it adopts their opinion, and if they "
            "disagree among themselves it may still change its mind, with a small probability.",
    rule=ImitationRule(states=("-1", "+1"), clock="random-sequential", panel="q", flip_on_split="epsilon"),
    params=(
        ParamSpec(name="q", symbol="q", lower=0.0,
                  meaning="number of neighbours consulted, drawn at random with repetition; a value "
                          "that is not a whole number is allowed and uses the flip probability of Eq. 1"),
        ParamSpec(name="epsilon", symbol="ε", lower=0.0, upper=1.0,
                  meaning="probability that the voter changes opinion when the consulted neighbours "
                          "do not all agree"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.80.041129",
        implemented_from="Castellano, Muñoz, Pastor-Satorras, 'Nonlinear q-voter model', Phys. Rev. E 80, "
                         "041129 (2009), the published article from the UPC repository",
        url="https://upcommons.upc.edu/bitstream/2117/7723/1/e041129%20nonlinear%20q-voter%20model.pdf",
        read="full",
        locations="Sec. II: update rule (i)-(v) and Eq. 1; Sec. III.A: Eqs. 2-14; Sec. III.B: Eqs. 15-23 and "
                  "Fig. 2; Sec. III.C: Eqs. 24-28, Figs. 3-4; Sec. IV: Eq. 29, Figs. 5-7; Sec. V",
        notes="One elementary step: a node chosen at random changes opinion with probability f(x, q) = "
              "x^q + ε[1 − x^q − (1 − x)^q], x being the fraction of its neighbours that disagree (Eq. 1); "
              "N elementary steps are one unit of time (rule v). For a whole number q this is exactly the "
              "paper's rule of drawing q neighbours with repetition; the paper states that Eq. 1 'can be "
              "considered as the definition of the q-voter model for real values of q', and that is how "
              "other values of q run. The variant without repetition (Sec. V) is not implemented. The "
              "paper's mean-field formulas take x = n/N, 'a simplification which provides valid results in "
              "the limit of large N'; on a complete network a node has N − 1 neighbours. Misprints in the "
              "paper, not followed: Sec. III.B says the directed-percolation transition appears 'at ε1' "
              "where ε2 is meant; Sec. IV.B calls the two-dimensional critical point for q = 4 'ε = ε1 = "
              "1/4', while Eq. 24 gives ε1 = 3/14 and ε2 = 1/4. Not reproduced as printed: the exit "
              "probability of Fig. 4 and Eq. 28 at small N. Eq. 28 matches the chain of the paper's "
              "mean-field probabilities (x = n/N) to four decimals, but on a complete network of 100 nodes "
              "the model gives 0.188 where Eq. 28 gives 0.219 (from x = 0.3); the gap shrinks slowly with N "
              "(REGISTRY_ISSUES 9.D.3). The tests compare the simulation with the exact chain for N − 1 "
              "neighbours. Figs. 2-5 were looked at as images, Figs. 1, 6 and 7 through their captions and "
              "the text only; the two-dimensional results were not checked. The registry also claims "
              "multilayer networks; the paper has none and that is not implemented.",
    ),
    analytic=("imitation_flip_probability", "q_voter_drift", "q_voter_diffusion",
              "q_voter_langevin_coefficients", "q_voter_transition_points",
              "q_voter_exit_probability", "q_voter_exit_probability_q4"),
    verification=(
        "tests/verification/test_e1_imitation.py::test_flip_probability_is_the_rule_of_drawing_q_neighbours",
        "tests/verification/test_e1_imitation.py::test_q_voter_small_network_matches_exact_markov_chain",
        "tests/verification/test_e1_imitation.py::test_q_voter_mean_field_formulas_match_the_paper",
        "tests/verification/test_e1_imitation.py::test_q_voter_exit_probability_formula_eq28",
        "tests/verification/test_e1_imitation.py::test_q_voter_on_complete_network_matches_exact_chain",
        "tests/verification/test_e1_imitation.py::test_q_voter_consensus_time_growth_of_fig3",
        "tests/verification/test_e1_imitation.py::test_q_equal_to_one_is_the_voter_model",
    ),
    notes=_IMITATION_NOTE,
)

_CO_A = ("A", "AB", "Ab")  # states that pass on disease A
_CO_B = ("B", "AB", "aB")  # states that pass on disease B

COOPERATIVE_EPIDEMIC = ModelSpec(
    id="PM-013", name="Cooperative epidemic", engine="E1",
    summary="Two diseases spread at once; having or having had one makes a node catch the other "
            "more easily (or less), which can turn a gradual outbreak into an abrupt one.",
    rule=CompartmentalRule(
        states=("S", "A", "B", "AB", "a", "b", "aB", "Ab", "ab"),
        transitions=(
            *(Contact(src="S", dst="A", by=by, rate="beta") for by in _CO_A),
            *(Contact(src="S", dst="B", by=by, rate="beta") for by in _CO_B),
            *(Contact(src="B", dst="AB", by=by, rate="beta*cooperativity") for by in _CO_A),
            *(Contact(src="b", dst="Ab", by=by, rate="beta*cooperativity") for by in _CO_A),
            *(Contact(src="A", dst="AB", by=by, rate="beta*cooperativity") for by in _CO_B),
            *(Contact(src="a", dst="aB", by=by, rate="beta*cooperativity") for by in _CO_B),
            Spontaneous(src="A", dst="a", rate="gamma"),
            Spontaneous(src="B", dst="b", rate="gamma"),
            Spontaneous(src="AB", dst="aB", rate="gamma"),
            Spontaneous(src="AB", dst="Ab", rate="gamma"),
            Spontaneous(src="aB", dst="ab", rate="gamma"),
            Spontaneous(src="Ab", dst="ab", rate="gamma"),
        ),
        seed_state="A", seed_states=("A", "B"), activation_state="AB",
    ),
    params=(
        ParamSpec(name="beta", symbol="β", unit="1/time", lower=0.0, source_symbol="α",
                  meaning="rate at which a node that has had neither disease catches a disease from "
                          "each neighbour that carries it"),
        ParamSpec(name="cooperativity", symbol="C", lower=0.0, source_symbol="C = β/α",
                  meaning="factor by which that rate is multiplied for a node that has, or has had, "
                          "the other disease (1: the diseases do not interact)"),
        ParamSpec(name="gamma", symbol="γ", unit="1/time", lower=0.0, default=1.0,
                  default_origin="source", source_symbol="1",
                  default_reason="assumption (2) of the Model section: 'All infected states have the "
                                 "same recovery rate, which we set equal to one'",
                  meaning="rate at which a node recovers from each disease it carries"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1209/0295-5075/104/50001",
        implemented_from="Chen, Ghanbarnejad, Cai, Grassberger, 'Outbreaks of coinfections: the critical "
                         "role of cooperativity', EPL 104, 50001 (2013); read as the authors' preprint "
                         "arXiv:1307.2404v2 (same paper)",
        url="https://arxiv.org/abs/1307.2404", read="full",
        locations="Model section: the nine states, assumptions (1)-(3), Fig. 1 (flow chart with the "
                  "rates), Eqs. (2)-(4); Numerical Results (a)-(f) and Fig. 2",
        notes="The paper treats a well-mixed population by rate equations only (its Eq. 4) and reports "
              "no stochastic simulation. What is run here is the individual-level Markov process with "
              "the paper's nine states and rates, with infection passing along the links of a network "
              "at the stated rate per infectious neighbour: the same reading as for the other "
              "compartmental models of this engine, and the registry row's (stochastic, on a network). "
              "On a complete graph of N nodes with beta = alpha/N it tends to the paper's Eq. 4 as N "
              "grows, which is tested. Read from Fig. 1 and Eq. 4, not stated in words: a node with "
              "both diseases recovers from each at rate 1, so it leaves state AB at total rate 2. "
              "Eq. (1) as printed is schematic (its loss and gain terms are not a balance equation); "
              "Fig. 1 and Eq. (4) were followed. Only the symmetric case the paper analyses is "
              "implemented (equal rates for A and B; the same factor for present and past infection); "
              "the general case of its Fig. 4 is not. The registry's 'β' is the paper's α, and the "
              "paper's β is beta times cooperativity here.",
    ),
    analytic=("coinfection_final_size",),
    verification=(
        "tests/verification/test_e1_coinfection.py::test_matches_exact_markov_chain",
        "tests/verification/test_e1_coinfection.py::test_without_cooperation_each_disease_is_an_sir",
        "tests/verification/test_e1_coinfection.py::test_rate_equations_reproduce_the_papers_statements",
        "tests/verification/test_e1_coinfection.py::test_complete_graph_follows_rate_equations",
    ),
    notes="The initial nodes carry A and B in turn (first A, second B, third A, ...); with a single "
          "initial node only disease A is present and the model is an SIR epidemic. Capital letters "
          "are current infections, lower-case letters past ones. The paper's order parameter, the "
          "share that has had at least one disease, is 1 - final_S / N; 'cascade size' counts the "
          "nodes that ever carried both diseases at the same time. On weighted graphs the edge "
          "weight multiplies both infection rates.",
)

_KN_OPEN = (
    "Left open by the paper and chosen here: which disease a susceptible node takes when both reach "
    "it at the same instant (possible whenever a multiple of alpha is a whole number, as for every "
    "value used in the paper's figures). The parameter 'tie' decides: a fair draw between the two "
    "(default), or always red, or always blue. "
)

COMPETITIVE_SIR = ModelSpec(
    id="PM-012", name="Competitive SIR", engine="E1",
    summary="Two diseases spread over the same network at the same time; a node that has had either "
            "is immune to both, so the faster-growing disease can shut the other out.",
    rule=StepContagionRule(
        susceptible="susceptible",
        contagions=(
            StepContagion(name="red", after="recovered from red", strength="T_red", period="alpha"),
            StepContagion(name="blue", after="recovered from blue", strength="T_blue"),
        ),
        tie="tie",
    ),
    params=(
        ParamSpec(name="T_red", symbol="T_r", lower=0.0, upper=1.0,
                  meaning="transmissibility of the red disease: the probability that a red node "
                          "infects a given susceptible neighbour during its one time step"),
        ParamSpec(name="T_blue", symbol="T_b", lower=0.0, upper=1.0,
                  meaning="transmissibility of the blue disease"),
        ParamSpec(name="alpha", symbol="α", unit="time", lower=0.0, upper=1.0,
                  meaning="length of the red disease's time step; the blue disease's time step is 1, "
                          "so red moves 1/α times as often"),
        ParamSpec(name="tie", symbol="tie", kind="choice", choices=("random", "red", "blue"),
                  default="random", default_origin="chosen",
                  default_reason="the paper does not say which disease wins a simultaneous infection; "
                                 "a fair draw favours neither",
                  meaning="which disease a susceptible node takes when both reach it at the same instant"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.84.036106",
        implemented_from="Karrer, Newman, 'Competing epidemics on complex networks', Phys. Rev. E 84, "
                         "036106 (2011); read as the authors' preprint arXiv:1105.3424v1 (same paper)",
        url="https://arxiv.org/abs/1105.3424", read="full",
        locations="Sec. I (two-disease Reed-Frost model: transmissibilities T_r, T_b, time steps α and "
                  "1, one initial carrier each, started at the same instant); Sec. III Eqs. (5)-(10); "
                  "Sec. IV Eqs. (11)-(26); Sec. V and Figs. 2-4; Sec. VI Eq. (29) and Fig. 5",
        notes="The registry row describes a continuous-time model with rates β1, β2, γ1, γ2. The paper "
              "does not use one: it sets aside the continuous-time (Kermack-McKendrick) dynamics and "
              "uses a two-disease Reed-Frost model in discrete time with the three parameters T_r, "
              "T_b and α. The paper was implemented. " + _KN_OPEN +
              "The paper's simulations start each disease in the giant percolation cluster and "
              "discard runs in which a disease dies out (its note 24); that is a way of collecting "
              "statistics, not part of the model, and is left to the user (give the initial nodes, or "
              "select runs by size). Not reproduced here: the finite-size scaling exponents of Fig. 2 "
              "and the scatter plots of Fig. 5 (networks of up to 10^6 nodes, 1000 networks per point).",
    ),
    analytic=("competing_growth_ratio", "competing_sizes_poisson", "competing_size_relation_poisson",
              "competing_coexistence_threshold_poisson", "competing_alpha_max_poisson"),
    verification=(
        "tests/verification/test_e1_step.py::test_competing_matches_exact_enumeration[random-0.5]",
        "tests/verification/test_e1_step.py::test_competing_matches_exact_enumeration[red-1.0]",
        "tests/verification/test_e1_step.py::test_competing_matches_exact_enumeration[blue-1.0]",
        "tests/verification/test_e1_step.py::test_competing_matches_exact_enumeration[random-1.0]",
        "tests/verification/test_e1_step.py::test_competing_matches_exact_enumeration[random-0.7]",
        "tests/verification/test_e1_step.py::test_tie_rule_matters_only_when_ticks_coincide",
        "tests/verification/test_e1_step.py::test_single_disease_is_bond_percolation",
        "tests/verification/test_e1_step.py::test_growth_ratio_reproduces_printed_slopes",
        "tests/verification/test_e1_step.py::test_coexistence_formulas_of_the_paper",
        "tests/verification/test_e1_step.py::test_final_sizes_obey_the_papers_relation",
        "tests/verification/test_e1_step.py::test_faster_disease_takes_its_single_disease_share",
    ),
    notes="The initial nodes carry red and blue in turn (first red, second blue, ...): start with two "
          "nodes for the paper's setting of one carrier each. A node infected at one of its disease's "
          "ticks infects at the next tick and then recovers. Edge weights are ignored. The run ends "
          "when nobody is infected.",
)

_KC_OPEN = (
    "Left open by the paper and chosen here: how a run without stimulus is started (the initial "
    "nodes are excited at time 0, all others resting), and the mean degree used for p_max on a "
    "given network (the network's own mean degree, which is the paper's K for its random graph)."
)

KINOUCHI_COPELLI = ModelSpec(
    id="PM-122", name="Kinouchi–Copelli excitable network", engine="E1",
    summary="Excitable elements fire when stimulated from outside or by a firing neighbour, then "
            "rest for a fixed time; the network distinguishes the widest range of stimulus "
            "strengths when each firing causes one further firing on average.",
    rule=StepContagionRule(
        susceptible="resting",
        contagions=(StepContagion(name="excited", after="refractory", strength="sigma"),),
        strength_is="branching-ratio", links="link_probabilities", cycle="n_states", drive="r",
    ),
    params=(
        ParamSpec(name="sigma", symbol="σ", lower=0.0,
                  meaning="branching ratio: the average number of neighbours an excited element "
                          "would excite if all of them were resting"),
        ParamSpec(name="n_states", symbol="n", lower=2.0, default=5.0, default_origin="source",
                  default_reason="Fig. 2 caption: 'n = 5 states' (Fig. 1 uses n = 10)",
                  meaning="number of states of an element: resting, excited, and n − 2 refractory "
                          "states passed through one per time step"),
        ParamSpec(name="r", symbol="r", unit="1/time step", lower=0.0, default=0.0,
                  default_origin="source",
                  default_reason="'in the absence of stimulus (r = 0)', Fig. 1B; Fig. 2 scans r from "
                                 "10^-5 to 10 per ms",
                  meaning="rate of the external stimulus: a resting element is excited from outside "
                          "with probability 1 − exp(−r) per time step"),
        ParamSpec(name="link_probabilities", symbol="p_ij", kind="choice",
                  choices=("uniform-random", "equal"), default="uniform-random",
                  default_origin="source",
                  default_reason="'p_ij, a random variable with uniform distribution in the interval "
                                 "[0, p_max]', p_max = 2σ/K, symmetric and fixed during a run",
                  meaning="probability that an excited element excites a given resting neighbour: "
                          "drawn once per link between 0 and 2σ/K, or σ/K on every link (the paper's "
                          "mean-field simplification)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nphys289",
        implemented_from="Kinouchi, Copelli, 'Optimal dynamical range of excitable networks at "
                         "criticality', Nature Physics 2, 348 (2006); read as the authors' preprint "
                         "arXiv:q-bio/0601037v2 (same paper)",
        url="https://arxiv.org/abs/q-bio/0601037", read="full",
        locations="model definition (the two paragraphs starting 'In the present model'); definitions "
                  "of σ, ρ_t, F and the dynamic range Δ; Eqs. (1)-(3) and the critical behaviour that "
                  "follows them; Fig. 1 and Fig. 2 with captions",
        notes="The registry's 'number of refractory states' is n − 2 in the paper's notation; the "
              "paper's n is used. One time step is the paper's Δt = 1 ms, so rates are per time step. "
              + _KC_OPEN + " The preprint was read, not the Nature Physics text. Not reproduced: the "
              "collective oscillations of Fig. 1C-D and the avalanche-size exponent 3/2, which the "
              "paper mentions without showing.",
    ),
    analytic=("excitable_response", "excitable_stimulus", "excitable_dynamic_range",
              "excitable_critical_constant"),
    verification=(
        "tests/verification/test_e1_step.py::test_excitable_matches_exact_markov_chain",
        "tests/verification/test_e1_step.py::test_excitable_link_probabilities_are_fixed_and_symmetric",
        "tests/verification/test_e1_step.py::test_uncoupled_elements_follow_exact_response",
        "tests/verification/test_e1_step.py::test_mean_field_reproduces_printed_dynamic_range",
        "tests/verification/test_e1_step.py::test_response_follows_mean_field_curve",
        "tests/verification/test_e1_step.py::test_activity_survives_only_above_branching_ratio_one",
    ),
    notes="The initial nodes are excited at time 0. Without stimulus the run ends when every element "
          "is resting; with a stimulus it has no end and stops at the step limit (10 000 steps unless "
          "you set one; the paper averages over 1000). 'mean_activity' is the paper's F: the "
          "fraction of excited elements averaged over the steps of the run. σ may not exceed half "
          "the network's mean degree (the largest link probability 2σ/K cannot exceed 1). Edge "
          "weights are ignored.",
)

_GK_OPEN = (
    "What is implemented is the paper's benchmark: full price for outside assets (q = 1) and nothing recovered "
    "from a defaulted debtor. With q = 1 a bank's outside assets and deposits cancel out of the solvency "
    "condition, which is why they are not parameters. Not implemented: falling asset prices when defaulted "
    "banks' assets are sold (Sec. 4, Eq. 19) and the variant with partial recovery (Chart 7). "
    "A link u -> v means that u owes v, as in the paper (a bank's incoming links are its interbank assets); on an "
    "undirected network every link is a pair of claims, one each way. Link weights are not used: the paper "
    "spreads a bank's interbank assets evenly over the banks that owe it. "
    "A bank whose loss equals its buffer exactly is treated in two ways by the paper: Eq. 1 (solvent only if "
    "assets exceed liabilities strictly) makes it default, while Eq. 3 (vulnerable only if the buffer is "
    "strictly smaller than the loss) and the description of the simulations ('default if their capital "
    "buffer is insufficient to cover their loss') let it survive. This is not a detail: in the paper's "
    "benchmark every bank with five debtors is in this position when one of them defaults (0.2 / 5 = 0.04), "
    "and with a 5% buffer every bank with four. The parameter 'loss_equal_to_buffer' selects the reading. "
    "Measured here on 1,000 banks: the paper's curve for a 3% buffer (Chart 5), where no bank can be in this "
    "position, is reproduced; its curves for 4% and 5% buffers (Charts 3 and 5) lie between the results of "
    "the two readings, close to 'survive' at low connectivity and well above it at high connectivity "
    "(benchmark, average degree 6: paper 0.37, 'survive' 0.19, 'default' 0.73). Neither reading reproduces "
    "those two curves. "
    "The banks chosen at the start default whatever their balance sheet."
)

GAI_KAPADIA = ModelSpec(
    id="PM-090", name="Gai–Kapadia", engine="E2",
    summary="A bank defaults when its losses on debtors that have defaulted exceed its capital buffer; "
            "its own default then hits the banks it owes.",
    rule=ActivationRule(mechanism="threshold", influence="inverse-in-degree", thresholds="parameter",
                        threshold_param="capital_buffer", threshold_denominator_param="interbank_assets",
                        threshold_tie_param="loss_equal_to_buffer", threshold_tie_activates="default"),
    params=(
        ParamSpec(name="capital_buffer", symbol="K", kind="scalar-or-node-vector", lower=0.0,
                  meaning="capital buffer of a bank, in the same unit as its interbank assets (the paper "
                          "uses shares of the bank's total assets); one number for all banks or one per bank",
                  default=0.04, default_origin="source", source_symbol="K_i",
                  default_reason="Gai & Kapadia, Sec. 3.1: 'capital buffers are set at 4% of total assets'"),
        ParamSpec(name="interbank_assets", symbol="A", kind="scalar-or-node-vector", lower=0.0,
                  meaning="what the other banks owe a bank in total, spread evenly over its debtors; one "
                          "number for all banks or one per bank",
                  default=0.2, default_origin="source", source_symbol="A_i^IB",
                  default_reason="Gai & Kapadia, Sec. 3.1: assets 'comprise 80% external (non-bank) assets "
                                 "and 20% interbank assets'"),
        ParamSpec(name="loss_equal_to_buffer", symbol="", kind="choice", choices=("survive", "default"),
                  meaning="what happens to a bank whose loss is exactly equal to its capital buffer; with the "
                          "default values this is every bank with five debtors of which one has defaulted",
                  default="survive", default_origin="chosen",
                  default_reason="the paper is not consistent (Eq. 1 against Eq. 3 and Sec. 3.1). 'survive' "
                                 "follows Eq. 3 and the description of its simulations, and is the reading "
                                 "closer to its Charts 3 and 5; see the notes"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1098/rspa.2009.0410",
        implemented_from="Gai & Kapadia, 'Contagion in financial networks', Proc. R. Soc. A 466, 2401 (2010), "
                         "read as Bank of England Working Paper No. 383 (March 2010), the authors' working-paper "
                         "version of the same article",
        url="https://www.bankofengland.co.uk/-/media/boe/files/working-paper/2010/contagion-in-financial-networks.pdf",
        read="sections",
        locations="Summary and Secs. 1-6 in full: Sec. 2.1 (network, balance sheet, solvency condition Eqs. 1-2, "
                  "vulnerable banks Eqs. 3-4), Sec. 2.3 (Eq. 18, the contagion window), Sec. 3.1 (simulation "
                  "set-up and all numerical values), Sec. 3.2 with Charts 3, 4 and 5 read as images; the appendix "
                  "on generating functions only in part",
        notes="The Royal Society page refused the request (HTTP 403); the working paper states that it is "
              "'forthcoming in Proceedings of the Royal Society A'. Not checked against the printed article. "
              + _GK_OPEN,
    ),
    analytic=("gai_kapadia_window_poisson",),
    verification=(
        "tests/verification/test_e2_gai_kapadia.py::test_defaults_on_hand_worked_networks",
        "tests/verification/test_e2_gai_kapadia.py::test_matches_balance_sheet_reference",
        "tests/verification/test_e2_gai_kapadia.py::test_benchmark_chart_3",
        "tests/verification/test_e2_gai_kapadia.py::test_capital_buffers_chart_5",
        "tests/verification/test_e2_gai_kapadia.py::test_contagion_window_condition",
    ),
    notes=_GK_OPEN,
)

_FB_OPEN = (
    "The registry's source is a review; what is implemented is the bundle under a fixed load with the step-by-step "
    "breaking of its Sec. III.A.1 (equal sharing) and the local sharing rule on a network of its Sec. V.D.1. "
    "Not implemented: raising the load slowly and the statistics of burst sizes (Sec. III.B), thresholds with a "
    "lower cutoff (III.A.6), sharing that decays with distance or mixes local and equal sharing (IV.A end, IV.B), "
    "elastic clamps (IV.C) and the time-dependent variants of Sec. V. "
    "Points the review leaves open, and what is done here. (1) A fibre breaks when its stress reaches its "
    "threshold (stress >= threshold), as the cumulative distribution in Eq. 6 implies; Sec. V.D.1 writes "
    "'strength < stress'; the two differ only when they are exactly equal. (2) Under local sharing all fibres at "
    "or above their threshold break together in one step and the stresses are then worked out again. The review "
    "says only that fibres 'break iteratively until no more fibers break'. With local sharing the order can "
    "matter, because the stress on a fibre can fall when a broken cluster next to it gains more intact "
    "neighbours. (3) A broken cluster with no intact fibre next to it hands its load to nobody; on a connected "
    "network this happens only when everything has broken. (4) With equal sharing the links of the network play "
    "no part; the network only fixes the number of fibres."
)

FIBER_BUNDLE = ModelSpec(
    id="PM-079", name="Fiber bundle", engine="E7",
    summary="Fibres with random strengths share a fixed load; each one that breaks hands its load to the "
            "others, equally or to its neighbours, which may break in turn.",
    rule=FiberBundleRule(stress="stress", sharing="sharing", thresholds="thresholds",
                         scale="threshold_scale", index="weibull_index"),
    params=(
        ParamSpec(name="stress", symbol="σ", lower=0.0, source_symbol="σ = F/N",
                  meaning="applied load per fibre: the total load divided by the number of fibres",
                  default=0.2, default_origin="chosen",
                  default_reason="the source gives no single value. 0.2 is below the critical load 1/4 of the "
                                 "default thresholds with equal sharing (its Eq. 14), so the bundle loses "
                                 "about 28% of its fibres and holds"),
        ParamSpec(name="sharing", symbol="", kind="choice", choices=("equal", "local"),
                  meaning="who takes over the load of a broken fibre: all intact fibres in equal parts, or "
                          "the intact fibres next to it on the network",
                  default="equal", default_origin="chosen",
                  default_reason="the source treats both; equal sharing is its first case (Sec. III) and has "
                                 "exact results to compare with"),
        ParamSpec(name="thresholds", symbol="P", kind="choice", choices=("uniform", "weibull"),
                  meaning="distribution of the breaking thresholds: uniform between 0 and x_r, or Weibull, "
                          "P(x) = 1 − exp(−(x / x_r)^ρ)",
                  default="uniform", default_origin="source", source_symbol="P(x)",
                  default_reason="Pradhan et al., Eq. 1; the distribution used for the solved case, Sec. III.A.2"),
        ParamSpec(name="threshold_scale", symbol="x_r", lower=0.0, source_symbol="x_r",
                  meaning="upper end of the uniform thresholds, or reference threshold of the Weibull distribution",
                  default=1.0, default_origin="source",
                  default_reason="Pradhan et al., Sec. III.A.2: 'up to the cutoff x_r = 1'"),
        ParamSpec(name="weibull_index", symbol="ρ", lower=0.0, source_symbol="ρ",
                  meaning="Weibull index: larger values mean thresholds that differ less from fibre to fibre; "
                          "not used with uniform thresholds",
                  default=5.0, default_origin="source",
                  default_reason="Pradhan et al., Fig. 2: the Weibull distribution is drawn for ρ = 5 and "
                                 "ρ = 10; taking the first of the two is our choice"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.82.499",
        implemented_from="Pradhan, Hansen, Chakrabarti, 'Failure processes in elastic fiber bundles', "
                         "Rev. Mod. Phys. 82, 499 (2010) (arXiv:0808.1375v3)",
        url="https://arxiv.org/abs/0808.1375", read="sections",
        locations="Secs. I and II; Sec. III opening (Eqs. 1-5) and III.A.1-2 (Eqs. 6-19: recursion, fixed point "
                  "U* = 1/2 + (1/4 - sigma)^(1/2), sigma_c = 1/4); III.A.6; III.B opening and III.B.1 to Eq. 142; "
                  "Sec. IV opening and IV.A (Eqs. 229-243); Sec. V.D opening and V.D.1 (local sharing on a "
                  "network, load concentration factor K_i, Eqs. 323-324, Fig. 65 caption). Not read: III.A.3-5, "
                  "the rest of III.B, IV.B-C, V.A-C, V.D.2-3, VI",
        notes="Read as the arXiv v3 text; of the figures only the captions. " + _FB_OPEN,
    ),
    analytic=("fiber_bundle_surviving_fraction", "fiber_bundle_critical_stress"),
    verification=(
        "tests/verification/test_e7_fiber_bundle.py::test_equal_sharing_follows_the_recursion_exactly",
        "tests/verification/test_e7_fiber_bundle.py::test_equal_sharing_fixed_point_uniform",
        "tests/verification/test_e7_fiber_bundle.py::test_equal_sharing_critical_stress",
        "tests/verification/test_e7_fiber_bundle.py::test_equal_sharing_weibull",
        "tests/verification/test_e7_fiber_bundle.py::test_local_sharing_on_a_ring_matches_eq_229",
        "tests/verification/test_e7_fiber_bundle.py::test_local_sharing_worked_by_hand",
        "tests/verification/test_e7_fiber_bundle.py::test_local_sharing_matches_reference_implementation",
        "tests/verification/test_e7_fiber_bundle.py::test_local_sharing_is_weaker_than_equal_sharing_on_a_ring",
    ),
    notes=_FB_OPEN,
)

_CLM_OPEN = (
    "Points the paper leaves open, and what is done here. (1) When a pair of nodes has several most efficient "
    "paths its unit of traffic is split equally over them, as for Motter–Lai. (2) Whether a path counts towards "
    "the load of its own two end nodes is the parameter 'endpoints'. (3) Eq. 3 gives the efficiency of a link "
    "from the state of one of its ends and does not say what a link between two congested nodes gets. Here "
    "each congested end reduces the link by its own factor C/L, so such a link gets the product of the two "
    "factors. (4) The removed node stays in the count N of Eq. 1, and pairs with no path add nothing, so "
    "removing a node lowers the efficiency a little by itself. (5) The 'final' efficiency: Eq. 3 restores a "
    "link as soon as its ends are no longer over capacity, so a run often ends in a cycle (usually of two "
    "states) and not at rest; the paper's Fig. 1 shows such an oscillation. A run stops at the first exact "
    "repetition of the link efficiencies and reports the mean efficiency over the cycle, with its lowest and "
    "highest value. (6) A node counts as congested when its load exceeds its capacity by more than a relative "
    "1e-9, so that rounding cannot congest a node whose load is unchanged. "
    "Choices (2) and (3) were settled by the paper's own numbers for a scale-free network of 2000 nodes and "
    "10000 links (Figs. 1 and 2b: efficiency about 0.33 before, about 0.2 after a collapse, 'lost the 40%'): "
    "with end nodes not counted and the product rule this implementation gives 0.324 before and 0.195 to 0.213 "
    "after removal of the highest-load node for tolerances 1.01 to 1.2 (a loss of 34 to 40%); with end nodes "
    "counted the loss is 24% at tolerance 1.01 and 19% at 1.1 and there is no collapse at 1.2; with the smaller "
    "of the two factors in place of their product (end nodes not counted) the loss is about 32% at 1.01. "
    "The paper's critical tolerance for this removal, 1.3 +- 0.05, is not reproduced exactly: on the network "
    "generated here the collapse occurs up to 1.2 and not from 1.25. "
    "Link weights, if the network has them, are the initial link efficiencies and must lie in (0, 1]; the "
    "paper sets all of them to 1."
)

CRUCITTI_LATORA_MARCHIORI = ModelSpec(
    id="PM-125", name="Crucitti–Latora–Marchiori", engine="E7",
    summary="After a node is removed, nodes pushed above their capacity are not removed but pass traffic "
            "less efficiently, so traffic reroutes and the efficiency of the whole network can collapse.",
    rule=EfficiencyRule(tolerance="alpha"),
    params=(
        ParamSpec(name="alpha", symbol="α", lower=1.0, source_symbol="α",
                  meaning="tolerance: a node's capacity is α times its load in the intact network"),
        ParamSpec(name="removal", symbol="", kind="choice", choices=("random", "load-based"),
                  meaning="how the node(s) removed at the start are chosen: at random (or as listed), or "
                          "those with the largest initial load",
                  default="random", default_origin="chosen",
                  default_reason="the paper studies both; a random removal is its 'breakdown of the average node'"),
        ParamSpec(name="endpoints", symbol="", kind="choice", choices=("not-counted", "counted"),
                  meaning="whether a path counts towards the load of its own two end nodes",
                  default="not-counted", default_origin="chosen",
                  default_reason="the paper is silent; with end nodes not counted its Figs. 1 and 2b are "
                                 "reproduced (a collapsed scale-free network keeps about 60% of its "
                                 "efficiency), with end nodes counted it keeps about 82%"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.69.045104",
        implemented_from="Crucitti, Latora, Marchiori, 'Model for cascading failures in complex networks', "
                         "Phys. Rev. E 69, 045104(R) (2004) (arXiv:cond-mat/0309141v2)",
        url="https://arxiv.org/abs/cond-mat/0309141", read="full",
        locations="Eq. 1 (average efficiency), the definition of load, Eq. 2 (capacity C_i = alpha L_i(0)), "
                  "Eq. 3 (link efficiencies of congested nodes), footnotes 19-26 and 29; Figs. 1-2 with "
                  "their captions and the values of alpha_c in the text (figures read as images)",
        notes="Read as the arXiv v2 text, four pages, with the figures. " + _CLM_OPEN,
    ),
    verification=(
        "tests/verification/test_e7_efficiency.py::test_load_and_efficiency_match_networkx",
        "tests/verification/test_e7_efficiency.py::test_cascade_worked_by_hand",
        "tests/verification/test_e7_efficiency.py::test_matches_independent_reference_implementation",
        "tests/verification/test_e7_efficiency.py::test_high_tolerance_leaves_the_network_unaffected",
        "tests/verification/test_e7_efficiency.py::test_scale_free_network_figures",
    ),
    notes=_CLM_OPEN,
)

COMMUNICABILITY = ModelSpec(
    id="PM-169", name="Communicability", engine="E3",
    summary="How strongly each node is reached from a start node through walks of all lengths, "
            "longer walks counting less: the matrix exponential of the adjacency matrix.",
    rule=LinearRule(operator="A-left", mode="flow", rate="beta", growth=True, horizon=1.0,
                    simple_graph=True),
    params=(
        ParamSpec(name="beta", symbol="β", meaning="inverse temperature: a walk of k links counts "
                                                   "with weight β^k / k!",
                  lower=0.0, default=1.0, default_origin="source",
                  default_reason="Estrada & Hatano 2008, end of the section 'Communicability as the "
                                 "Green's function of networks': 'We also restrict ourselves to the "
                                 "case β = 1 in what follows'",
                  source_symbol="β"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.77.036111",
        implemented_from="Estrada & Hatano, 'Communicability in complex networks', Phys. Rev. E 77, "
                         "036111 (2008); read as the authors' preprint arXiv:0707.0756v1",
        url="https://arxiv.org/abs/0707.0756", read="full",
        locations="Eqs. [1]-[3]: G_pq = sum_k (A^k)_pq / k! = (e^A)_pq and its spectral form; "
                  "Eq. [10]: G_pq(β) = sum_j φ_j(p) φ_j(q) e^(β λ_j) = sum_k β^k W_pq(k) / k!; "
                  "Eq. [12] and the karate-club paragraph for the published values",
        notes="The journal version was not accessible; the arXiv preprint (v1, the only version "
              "there) has the same title and authors, and it is the copy listed as open for this "
              "DOI. The source defines a matrix, not a process in time. It is "
              "computed here as the flow dx/ds = β A x from s = 0 to s = 1, started from one unit "
              "on node p, whose end state is the row G_pq(β) of all q (the source itself reads "
              "G_pq as 'how many particles end up at the qth node if we put particles at the pth "
              "node'); the state at an intermediate s is G_pq(s β). With several start nodes the "
              "result is the average of their rows. The source's Eq. [10] also carries a spring "
              "constant K, which its Eq. [2] sets to 1; it is not a separate parameter here. "
              "The source considers simple graphs, so directed or weighted networks are refused.",
    ),
    analytic=("communicability", "communicability_without_leading_mode"),
    verification=(
        "tests/verification/test_e3_walks.py::test_communicability_is_the_weighted_walk_count",
        "tests/verification/test_e3_walks.py::test_communicability_closed_forms",
        "tests/verification/test_e3_walks.py::test_communicability_karate_club_published_values",
    ),
)

MAXIMAL_ENTROPY_WALK = ModelSpec(
    id="PM-166", name="Maximal entropy random walk", engine="E3",
    summary="A walker whose steps are biased by the leading eigenvector of the adjacency matrix so "
            "that all walks of equal length between two nodes are equally likely; it settles on "
            "the best-connected region.",
    rule=LinearRule(operator="T-left", mode="walker", reweight="leading-eigenvector",
                    simple_graph=True),
    variants={"distribution": LinearRule(operator="T-left", mode="iterate", conserves_sum=True,
                                         reweight="leading-eigenvector", simple_graph=True)},
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.102.160602",
        implemented_from="Burda, Duda, Luck, Waclaw, 'Localization of the maximal entropy random "
                         "walk', Phys. Rev. Lett. 102, 160602 (2009); read as the authors' preprint "
                         "arXiv:0810.4113v2",
        url="https://arxiv.org/abs/0810.4113", read="full",
        locations="Eq. (6): A ψ = λ ψ for the largest eigenvalue; Eq. (7): P_ij = (A_ij / λ) ψ_j / ψ_i; "
                  "Eq. (8): equal probability of walks with the same length and end points; "
                  "Eq. (9): stationary density ψ_i^2; Eqs. (11)-(14): entropy rates",
        notes="The open copy listed for this DOI (a university repository) refused automated "
              "access; the arXiv preprint v2 of the same paper was read instead. The transition "
              "probabilities of Eq. (7) are those of an ordinary random walk on the same links "
              "with weight ψ_i ψ_j on link i-j, which is how they are built. The source defines "
              "the walk for a connected graph with a symmetric 0/1 adjacency matrix, so directed, "
              "weighted or disconnected networks are refused. The 'distribution' variant iterates "
              "the master equation, Eq. (1), instead of sampling a walker; on a bipartite network "
              "it oscillates and does not converge. The preprint's sentence after Eq. (6) lists "
              "k_min and k_max in the wrong order ('the maximal and minimal node degrees').",
    ),
    analytic=("maximal_entropy_walk_stationary", "maximal_entropy_walk_entropy_rate",
              "generic_walk_entropy_rate"),
    verification=(
        "tests/verification/test_e3_walks.py::test_maximal_entropy_walk_transition_matrix",
        "tests/verification/test_e3_walks.py::test_maximal_entropy_walk_entropy_rate",
        "tests/verification/test_e3_walks.py::test_maximal_entropy_walk_localises_in_the_longest_well",
        "tests/verification/test_e3_walks.py::test_maximal_entropy_walk_sampled_walker",
    ),
)

LEVY_WALK = ModelSpec(
    id="PM-030", name="Lévy random walk", engine="E3",
    summary="A walker that can hop to any node, with probability falling off as a power of the "
            "shortest-path distance.",
    rule=LinearRule(operator="T-left", mode="walker", reweight="distance-power",
                    reweight_param="alpha", simple_graph=True),
    variants={"distribution": LinearRule(operator="T-left", mode="iterate", conserves_sum=True,
                                         reweight="distance-power", reweight_param="alpha",
                                         simple_graph=True)},
    params=(
        ParamSpec(name="alpha", symbol="α", meaning="exponent of the power law: a hop to a node at "
                                                    "distance d has weight d^-α (0: all nodes "
                                                    "equally likely; large: neighbours only)",
                  lower=0.0, source_symbol="α"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.86.056110",
        implemented_from="Riascos & Mateos, 'Long-range navigation on complex networks using Lévy "
                         "random walks', Phys. Rev. E 86, 056110 (2012); read as the authors' "
                         "preprint arXiv:1206.2898v2",
        url="https://arxiv.org/abs/1206.2898", read="full",
        locations="Eq. (1): master equation; Eq. (2): w_(i->j) = d_ij^-α / sum_(l != i) d_il^-α; "
                  "Eqs. (5)-(6): stationary density proportional to the long-range degree; "
                  "Eqs. (10), (16), (18) and the end of Sec. II: first-passage times and "
                  "τ = (N - 1)^2 / N at α = 0",
        notes="The source gives no preferred value of α (its figures use 0, 1, 2, 3, 5 and 10), "
              "so α has no default. The walk is built as an ordinary random walk on the complete "
              "graph with weight d_ij^-α on the pair i, j; this stores N(N - 1) weights and is "
              "limited to 5000 nodes, the size of the source's own networks. The source defines "
              "the walk for a connected undirected network with a 0/1 adjacency matrix, so "
              "directed, weighted or disconnected networks are refused. The 'distribution' "
              "variant iterates the master equation, Eq. (1), instead of sampling a walker.",
    ),
    analytic=("long_range_degree", "levy_walk_stationary", "levy_walk_reach_times",
              "levy_walk_uniform_global_time"),
    verification=(
        "tests/verification/test_e3_walks.py::test_levy_walk_transition_matrix_and_limits",
        "tests/verification/test_e3_walks.py::test_levy_walk_stationary_is_long_range_degree",
        "tests/verification/test_e3_walks.py::test_levy_walk_reach_times",
        "tests/verification/test_e3_walks.py::test_levy_walk_uniform_hops_global_time",
    ),
)

_RFIM_OPEN = (
    "Points the paper leaves open, and what is done here. (1) The paper calls R the 'half-width' of the "
    "Gaussian distribution of the random fields. It is taken to be the standard deviation: with that reading "
    "the paper's condition rho(0) >= 1/(2J) for an infinite avalanche in mean-field theory and the constants "
    "of its cubic equation for the scaling function agree with each other (both give R_c = (2/pi)^(1/2) J). "
    "(2) The paper says a spin flips when the direction of its local field changes and that the field is "
    "changed adiabatically. Here the field moves to the value at which the next spin flips and stays there "
    "while the avalanche runs; spins destabilised together flip together (in shells), and the number of "
    "shells is reported as the avalanche's duration. With couplings that are not negative the set of spins "
    "that flip does not depend on that order, so only the duration is affected by it. A spin whose local "
    "field is exactly zero after a neighbour's flip is flipped (with continuous random fields this has "
    "probability zero). (3) Negative couplings are refused: the paper writes general J_ij in Eq. 1 but its "
    "simulations, its mean-field theory and the proof of the no-passing rule are for ferromagnetic coupling. "
    "(4) Boundary conditions of the paper's cubic lattices are not stated; the lattice is whatever network "
    "is supplied. (5) The paper's mean-field theory couples every spin 'to all N other spins with coupling "
    "J/N'; this is reproduced on a complete network with the coupling parameter set to J/N. "
    "The avalanches of a run are in the result's events (field, size, duration, direction); an ensemble "
    "reports per run the number of avalanches and the largest. "
    "Not from the paper: the turning fields of the 'path' sweep have no default in the paper (its Fig. 1 "
    "shows inner loops without giving their fields). "
    "The paper's own numerical values (critical disorder R_c = 2.21 J and the avalanche exponent 1.7 on "
    "cubic lattices of 60^3 spins, both called preliminary there) were not re-measured; the test on a cubic "
    "lattice checks only the qualitative statement of Fig. 2, that a system-spanning avalanche is present at "
    "R = 2 and absent at R = 2.6."
)

RFIM_AVALANCHES = ModelSpec(
    id="PM-181", name="Random-field Ising avalanches", engine="E1",
    summary="Spins that prefer to agree with their neighbours, each with its own random bias, flip in "
            "avalanches of all sizes as an external field is slowly raised or lowered.",
    rule=FieldSweepRule(states=("down", "up"), coupling="coupling", disorder="disorder", sweep="sweep",
                        turning_fields="turning_fields"),
    params=(
        ParamSpec(name="disorder", symbol="R", lower=0.0, source_symbol="R",
                  meaning="width of the random fields: each node's own field is drawn from a normal "
                          "distribution with mean 0 and standard deviation R",
                  default=2.3, default_origin="source",
                  default_reason="Sethna et al., Fig. 2: the avalanche-size distribution is shown for R = 2.3 "
                                 "(with J = 1, cubic lattice), close to the critical disorder. The paper also "
                                 "uses 2, 2.6 and 3.5; taking 2.3 is our choice among them"),
        ParamSpec(name="coupling", symbol="J", lower=0.0, source_symbol="J",
                  meaning="coupling between linked nodes (multiplied by the link weight on a weighted network)",
                  default=1.0, default_origin="source",
                  default_reason="Sethna et al., p. 3 ('nearest-neighbor bond strength J = 1') and Fig. 2 "
                                 "caption ('we set J = 1')"),
        ParamSpec(name="sweep", symbol="", kind="choice", choices=("up", "loop", "path"),
                  meaning="history of the external field, starting with every node down: raised until every "
                          "node is up; raised and then lowered until every node is down again; or taken "
                          "through the listed turning fields",
                  default="up", default_origin="source",
                  default_reason="Sethna et al., Fig. 2 and the phase diagram: the field is raised 'starting "
                                 "from the state with all spins down'. Fig. 1 shows the loop"),
        ParamSpec(name="turning_fields", symbol="H", kind="vector", source_symbol="H",
                  meaning="used with sweep = path only: the fields the sweep visits in order (it turns "
                          "round at each and ends at the last)",
                  default=(0.0,), default_origin="chosen",
                  default_reason="the paper gives no values for the turning points of its Fig. 1; a single "
                                 "field of 0 stops the rising sweep at zero external field"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.70.3347",
        implemented_from="Sethna, Dahmen, Kartha, Krumhansl, Roberts, Shore, 'Hysteresis and hierarchies: "
                         "dynamics of disorder-driven first-order phase transformations', Phys. Rev. Lett. "
                         "70, 3347 (1993); read as the authors' arXiv version cond-mat/9210018v1 "
                         "(20 October 1992, same paper)",
        url="https://arxiv.org/abs/cond-mat/9210018", read="full",
        locations="Eqs. 1-2 (energy, local field, flip rule); p. 3 (30^3 system, J = 1, Gaussian random "
                  "fields of half-width R, outer loop and inner loops); the no-passing rule and the "
                  "return-point memory theorem with their proofs; mean-field theory: Eq. 3 (magnetization), "
                  "the condition rho(0) >= 1/(2J), Eq. 4 (avalanche-size distribution) and Eqs. 5-6; "
                  "captions of Figs. 1 and 2",
        notes="Read as the arXiv v1 text (12 pages); that file has the figure captions but not the figures, "
              "so no value was read off a figure. " + _RFIM_OPEN,
    ),
    analytic=("rfim_mean_field_magnetization", "rfim_mean_field_critical_disorder",
              "rfim_mean_field_avalanche_sizes"),
    verification=(
        "tests/verification/test_e1_local_field.py::test_field_sweep_matches_independent_reference_implementation[lattice-up-fields0]",
        "tests/verification/test_e1_local_field.py::test_field_sweep_matches_independent_reference_implementation[lattice-loop-fields1]",
        "tests/verification/test_e1_local_field.py::test_field_sweep_matches_independent_reference_implementation[lattice-path-fields2]",
        "tests/verification/test_e1_local_field.py::test_field_sweep_matches_independent_reference_implementation[weighted-up-fields0]",
        "tests/verification/test_e1_local_field.py::test_field_sweep_matches_independent_reference_implementation[weighted-loop-fields1]",
        "tests/verification/test_e1_local_field.py::test_field_sweep_matches_independent_reference_implementation[weighted-path-fields2]",
        "tests/verification/test_e1_local_field.py::test_field_sweep_worked_by_hand",
        "tests/verification/test_e1_local_field.py::test_return_point_memory",
        "tests/verification/test_e1_local_field.py::test_mean_field_magnetization_follows_eq_3",
        "tests/verification/test_e1_local_field.py::test_mean_field_avalanche_sizes_follow_eq_4",
        "tests/verification/test_e1_local_field.py::test_cubic_lattice_has_an_infinite_avalanche_below_the_critical_disorder",
    ),
    notes="Every run starts with all nodes down and draws fresh random fields. One step is one avalanche "
          "(or the arrival at a turning field). The registry row lists the model as deterministic: it is, "
          "once the random fields are drawn. " + _RFIM_OPEN,
)

_HOPFIELD_OPEN = (
    "Points the paper leaves open, and what is done here. (1) Eq. 1 sets a unit to 1 when its input is above "
    "the threshold and to 0 when below, and says nothing about an input exactly equal to it; the unit is then "
    "left as it is. With the storage prescription and threshold 0 this happens often, because the "
    "strengths are whole numbers. (2) 'Each neuron readjusts its state randomly in time but with a mean "
    "attempt rate W' is read as an independent Poisson stream of rate W per unit. The paper gives no value "
    "of W; 1 sets the unit of time. (3) The stored states are random 0/1 words, as in the paper's "
    "simulations; they are fixed by 'memory_seed', so that an ensemble repeats runs on one matrix and "
    "different matrices are obtained by changing that seed. (4) The paper's simulations connect every pair "
    "of units, which is a complete network here. On another network Eq. 2 is applied to the linked pairs and "
    "all other strengths are 0, the paper's definition for unconnected units; on a directed network a link "
    "j -> i carries T_ij, which covers the paper's runs with only one of T_ij, T_ji present. Those "
    "combinations are stated in the paper but none of its numbers for them was checked. "
    "(5) Without stored states (memories = 0) the link weights are the strengths; the paper's random "
    "strengths between -1 and 1 are then a weighted directed network supplied by the user. "
    "Not implemented: clipped strengths, strengths limited to 0, +-1, +-2, +-3, partial storage (Eq. 11) and "
    "the sequence terms of Eq. 13. The registry row lists a temperature; the paper has none (it only "
    "remarks that asymmetric strengths act like one). "
    "The energy reported is Eq. 7; it can only fall when the strengths are symmetric and the threshold is 0."
)

HOPFIELD = ModelSpec(
    id="PM-120", name="Hopfield network", engine="E1",
    summary="On/off units, re-examined one at a time at random moments, switch on when the input from "
            "the other units is above a threshold; with connections built from stored patterns the "
            "network settles into the stored pattern nearest to where it started.",
    rule=ThresholdUnitRule(states=("not firing", "firing"), threshold="threshold", rate="attempt_rate",
                           memories="memories", memory_seed="memory_seed", start="start",
                           start_errors="start_errors"),
    params=(
        ParamSpec(name="memories", symbol="n", lower=0.0, source_symbol="n",
                  meaning="number of stored states (random on/off patterns) from which the connection "
                          "strengths are built; 0 uses the link weights of the network as strengths",
                  default=5.0, default_origin="source",
                  default_reason="Hopfield, p. 2556-2557: n = 5 is used with N = 30 and with N = 100 "
                                 "(Fig. 2); the paper also uses n = 10 and 15"),
        ParamSpec(name="threshold", symbol="U", source_symbol="U_i",
                  meaning="threshold of every unit: a unit examined is switched on if its input is above "
                          "it and off if below",
                  default=0.0, default_origin="source",
                  default_reason="Hopfield, p. 2555, below Eq. 1: 'Unless otherwise stated, we choose U_i = 0'"),
        ParamSpec(name="attempt_rate", symbol="W", lower=0.0, source_symbol="W", unit="1/time",
                  meaning="mean number of times per unit of time that each unit is examined",
                  default=1.0, default_origin="chosen", default_reason=_TIME_UNIT),
        ParamSpec(name="start", symbol="", kind="choice", choices=("memory", "random"),
                  meaning="starting state: one of the stored states (picked at random in each run), "
                          "or every unit on or off with equal probability",
                  default="memory", default_origin="source",
                  default_reason="Hopfield, p. 2556 (Fig. 2): 'The system was started at each assigned "
                                 "nominal memory state'; random starts are used on p. 2557"),
        ParamSpec(name="start_errors", symbol="", lower=0.0,
                  meaning="with a start at a stored state: the number of units, chosen at random, that "
                          "start inverted (the distance of the start from the stored state)",
                  default=0.0, default_origin="source",
                  default_reason="Hopfield, p. 2556 (Fig. 2): the runs start at the stored state itself; "
                                 "p. 2557 uses starts at a distance of up to 12 for N = 30"),
        ParamSpec(name="memory_seed", symbol="", lower=0.0,
                  meaning="seed that fixes the stored states (the same in every run of an ensemble)",
                  default=0.0, default_origin="chosen",
                  default_reason="not a quantity of the source: it only selects which random patterns are stored"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.79.8.2554",
        implemented_from="Hopfield, 'Neural networks and physical systems with emergent collective "
                         "computational abilities', Proc. Natl. Acad. Sci. USA 79, 2554-2558 (1982); the "
                         "published article, read from the copy in the California Institute of "
                         "Technology's repository (CaltechAUTHORS)",
        url="https://authors.library.caltech.edu/7427/", read="full",
        locations="p. 2554-2555 'The model system': Eq. 1 (update rule), U_i = 0, attempt rate W; 'The "
                  "information storage algorithm': Eq. 2 (T_ij from the stored states, T_ii = 0), Eqs. 3-4; "
                  "p. 2556: Eqs. 7-8 (energy and its monotone decrease for symmetric T), the simulations "
                  "with N = 30 and N = 100, Eq. 10 and the numbers quoted with it; p. 2557: Fig. 2, random "
                  "starts and starts near a memory for N = 30, n = 5, the uniform threshold; p. 2558",
        notes="The file is a scan of the journal pages with a text layer; the equations were read from the "
              "page images. " + _HOPFIELD_OPEN,
    ),
    analytic=("hopfield_bit_error_probability",),
    verification=(
        "tests/verification/test_e1_local_field.py::test_threshold_units_match_exact_markov_chain[False-0.0-1.0]",
        "tests/verification/test_e1_local_field.py::test_threshold_units_match_exact_markov_chain[False-0.2-2.5]",
        "tests/verification/test_e1_local_field.py::test_threshold_units_match_exact_markov_chain[True-0.0-1.0]",
        "tests/verification/test_e1_local_field.py::test_stored_states_are_stable_exactly_when_eq_1_says_so",
        "tests/verification/test_e1_local_field.py::test_energy_never_rises_with_symmetric_strengths",
        "tests/verification/test_e1_local_field.py::test_recall_of_stored_states_as_in_fig_2",
    ),
    notes="Build a complete network for the paper's setting (every pair of units connected). "
          "The 'errors' series is the number of units that differ from the stored state the run is "
          "compared with: the one it started from, or with a random start the stored state nearest to "
          "the start; without stored states it is the number of units that differ from the start. "
          + _HOPFIELD_OPEN,
)

_WARMUP = ParamSpec(
    name="warmup", symbol="", meaning="time at the start of the run left out of the reported averages",
    unit="time", lower=0.0, default=0.0, default_origin="chosen",
    default_reason="no warm-up: the averages cover the whole run; the source gives steady-state "
                   "results and no simulation settings")

TASEP = ModelSpec(
    id="PM-040", name="TASEP (totally asymmetric simple exclusion process)", engine="E9",
    summary="Particles on a line hop one site to the right at random moments, but only into an "
            "empty site; with particles fed in at one end and taken out at the other, the line "
            "settles into a low-density, a high-density or a maximal-current state.",
    rule=TransportRule(process="exclusion"),
    params=(
        ParamSpec(name="sites", symbol="N", meaning="number of sites on the line", lower=1.0,
                  default=61.0, default_origin="source",
                  default_reason="Fig. 2 (N = 61 and N = 121)"),
        ParamSpec(name="boundary", symbol="", kind="choice", choices=("open", "ring"),
                  meaning="open: particles enter at the first site and leave from the last; ring: "
                          "the last site is followed by the first and the number of particles is fixed",
                  default="open", default_origin="chosen",
                  default_reason="Sec. 3 (open boundaries) is the case with the entry and exit rates "
                                 "the registry lists; the ring is Sec. 2 of the source"),
        ParamSpec(name="alpha", symbol="α", meaning="rate at which a particle enters the first site "
                  "when it is empty (open boundaries only), in units of the hop rate", unit="1/time",
                  lower=0.0, default=0.8, default_origin="chosen",
                  default_reason="Fig. 2 varies α at β = 0.2 and gives no single value; 0.8 = 1 − β lies "
                                 "on the line α + β = 1 (Eq. 34), where the steady state is exactly a "
                                 "product of independent sites of density α (Eq. 35)"),
        ParamSpec(name="beta", symbol="β", meaning="rate at which the particle on the last site leaves "
                  "(open boundaries only), in units of the hop rate", unit="1/time", lower=0.0,
                  default=0.2, default_origin="source", default_reason="Fig. 2 (β = 0.2)"),
        ParamSpec(name="particles", symbol="P", meaning="number of particles (ring only)", lower=0.0,
                  default=30.0, default_origin="chosen",
                  default_reason="the source gives no numerical value for the ring; 30 is about half "
                                 "of the default 61 sites, where the current is largest"),
        _WARMUP,
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/s0370-1573(98)00006-4",
        implemented_from="Derrida, 'An exactly soluble non-equilibrium system: the asymmetric simple "
                         "exclusion process', Physics Reports 301, 65-83 (1998), the published article "
                         "as deposited by the author on HAL (hal-03282986)",
        url="https://hal.science/hal-03282986", read="full",
        locations="definition of the dynamics (Sec. 1, before Eq. 5); ring: Eq. 8 (all configurations "
                  "equally likely), Eq. 10 (velocity), Eq. 11 (diffusion constant); open boundaries: "
                  "definition (Sec. 3), Eqs. 14-15, matrix form Eqs. 16-20, 27, normalisation Eq. 30, "
                  "phases Eqs. 31-33, product line Eqs. 34-35, Fig. 2 caption",
        notes="Read in full (Secs. 1-7); Secs. 4-6 (Bethe ansatz, two species, shocks) are not "
              "implemented. The hop rate is 1, as in the source, and fixes the unit of time, so the "
              "registry's 'hop rate' is not a parameter. The source gives steady-state results only "
              "and no initial condition: runs with open boundaries start empty, and a ring starts with "
              "its particles on sites drawn uniformly, which by Eq. 8 is already the steady state. "
              "The registry lists a static network as substrate; the source defines the process on a "
              "one-dimensional line only, so the model runs without a network.",
    ),
    analytic=("tasep_ring_velocity", "tasep_ring_diffusion", "tasep_open_normalisation",
              "tasep_open_profile", "tasep_open_bulk_density"),
    verification=(
        "tests/verification/test_e9_transport.py::test_tasep_matrix_product_matches_master_equation",
        "tests/verification/test_e9_transport.py::test_tasep_open_chain_matches_master_equation",
        "tests/verification/test_e9_transport.py::test_tasep_ring_velocity_and_uniform_measure",
        "tests/verification/test_e9_transport.py::test_tasep_ring_diffusion_constant",
        "tests/verification/test_e9_transport.py::test_tasep_phases_of_figure_2",
    ),
    notes="Runs without a network: the source defines the process on a line. The hop rate is the "
          "unit of time. α and β are used with open boundaries only, 'particles' on a ring only.",
)

ZERO_RANGE = ModelSpec(
    id="PM-039", name="Zero-range process", engine="E9",
    summary="Particles sit on the nodes of a network, any number per node; a node sends particles "
            "away at a rate that depends only on how many it holds. If crowded nodes release "
            "particles slowly enough, one node ends up holding a finite share of all particles.",
    rule=TransportRule(process="zero-range"),
    params=(
        ParamSpec(name="density", symbol="ρ", meaning="particles per node; the number of particles is "
                  "ρ × (number of nodes), rounded", lower=0.0, default=4.0, default_origin="source",
                  default_reason="Fig. 4 (ρ = 4, the condensed phase; its other curve is ρ = 1/4, the "
                                 "fluid phase)"),
        ParamSpec(name="b", symbol="b", meaning="a node holding n particles sends one away at rate "
                  "u(n) = 1 + b/n; b = 0 is a constant rate", lower=0.0, default=5.0,
                  default_origin="source", default_reason="Fig. 4 (b = 5); the form u(n) = 1 + b/n is "
                                                          "Eq. 60 (Sec. 4.4.1 with β = 1)"),
        _WARMUP,
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1088/0305-4470/38/19/r01",
        implemented_from="Evans, Hanney, 'Nonequilibrium statistical mechanics of the zero-range process "
                         "and related models', J. Phys. A: Math. Gen. 38, R195 (2005) "
                         "(arXiv:cond-mat/0501338v2)",
        url="https://arxiv.org/abs/cond-mat/0501338", read="sections",
        locations="definition (Sec. 2.1); steady state, Eqs. 2-4, single-site distribution Eq. 10, mean "
                  "hop rate Eq. 11, recursion Eq. 12 (Sec. 2.2); arbitrary lattice, Eqs. 13-16 and the "
                  "body-centred cubic example Eqs. 21-24 (Sec. 2.3); condensation, Eqs. 38-40 and "
                  "Fig. 4 caption (Sec. 4.2); the rate u(n) = β(1 + b/n) and ρ_c = 1/(b − 2), "
                  "Eqs. 56-60 (Secs. 4.4.1, 4.5)",
        notes="Read: Secs. 1 to 4.5.1 (introduction, definition, applications, homogeneous system up "
              "to the start of the coarsening dynamics). Not read: the rest of Sec. 4.5, Secs. 5-7 "
              "(heterogeneous rates, generalisations, summary). The source allows any hop rate u(n) and "
              "any stochastic matrix W for where a particle goes; implemented are its explicitly solved "
              "rate u(n) = 1 + b/n and a move to a uniformly chosen (out-)neighbour, which is the "
              "'symmetric hopping' of its body-centred cubic example on an undirected network and the "
              "totally asymmetric model of Sec. 2.1 on a directed ring. Link weights are not used. "
              "Runs start from 'an initially random distribution of particles' (Sec. 4.5): every "
              "particle on a node drawn uniformly. The registry's description agrees with the source.",
    ),
    analytic=("zrp_single_site_weight", "zrp_occupation_distribution", "zrp_mean_hop_rate",
              "zrp_critical_density"),
    verification=(
        "tests/verification/test_e9_transport.py::test_zrp_factorised_state_matches_master_equation",
        "tests/verification/test_e9_transport.py::test_zrp_small_network_matches_master_equation",
        "tests/verification/test_e9_transport.py::test_zrp_directed_ring_matches_recursion",
        "tests/verification/test_e9_transport.py::test_zrp_occupation_follows_degree_on_a_network",
        "tests/verification/test_e9_transport.py::test_zrp_critical_density_and_figure_4",
        "tests/verification/test_e9_transport.py::test_zrp_condensate_forms_above_the_critical_density",
    ),
    notes="A particle goes to a uniformly chosen neighbour (out-neighbour on a directed network). "
          "Every node needs at least one (outgoing) link. Link weights are not used.",
)

LOSS_NETWORK = ModelSpec(
    id="PM-282", name="Loss network", engine="E9",
    summary="Calls arrive at random and each needs a free circuit on every link of its route for "
            "as long as it lasts; a call that finds any of those links full is lost.",
    rule=TransportRule(process="loss-network"),
    params=(
        ParamSpec(name="circuits", symbol="C", kind="vector",
                  meaning="number of circuits on a link: a list with one number for all links, or one "
                          "per link (links ordered by their smaller node, then their larger node)",
                  lower=0.0, source_symbol="C_j"),
        ParamSpec(name="arrival_rate", symbol="ν", kind="vector",
                  meaning="rate at which calls for a route arrive, in units of 1/(mean call length): a "
                          "list with one number for all routes, or one per route (in the order of the "
                          "routes)", unit="1/time", lower=0.0, source_symbol="ν_r"),
        ParamSpec(name="routes", symbol="", kind="choice", choices=("node-pairs", "listed"),
                  meaning="node-pairs: one route for every pair of connected nodes, along a shortest "
                          "path (pairs ordered by smaller node, then larger node); listed: the routes "
                          "given in 'route_nodes'",
                  default="node-pairs", default_origin="chosen",
                  default_reason="the source takes the set of routes as given; calls between every two "
                                 "stations over the section of cable between them is its example in "
                                 "Sec. 1.5, and a shortest path is that section on a line or a tree. "
                                 "Where several shortest paths exist the one found first by a "
                                 "breadth-first search in node order is used (chosen here)"),
        ParamSpec(name="route_nodes", symbol="", kind="vector",
                  meaning="used with routes = listed: the nodes along each route in order, routes "
                          "separated by -1 (for example 0, 1, 2, -1, 1, 2 is a route over the links "
                          "0-1 and 1-2 and a route over the link 1-2)",
                  default=(-1.0,), default_origin="chosen",
                  default_reason="an empty list; only used when routes = listed"),
        _WARMUP,
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1214/aoap/1177005872",
        implemented_from="Kelly, 'Loss networks', Annals of Applied Probability 1(3), 319-378 (1991); "
                         "read: Part 1 (Introduction, Secs. 1.1-1.6) in the author's own typeset copy "
                         "of the article",
        url="https://www.statslab.cam.ac.uk/~frank/PAPERS/loss.html", read="sections",
        locations="Erlang's formula, Eq. 1.1 (Sec. 1.1); the loss network with fixed routing: "
                  "definition, stationary distribution Eqs. 1.2-1.4, loss probability Eq. 1.5 "
                  "(Sec. 1.2); the Erlang fixed point, Eqs. 1.9-1.11 (Sec. 1.3); the cable example "
                  "(Sec. 1.5)",
        notes="Only Part 1 of the article was read: the author's page offers the introduction (eight "
              "pages, numbered 3-10) and the references, and the publisher's copy (Project Euclid, "
              "listed as open) refused automated access. Part 1 defines the model completely and "
              "states its exact stationary distribution; Parts 2-6 (limit theorems, accuracy of the "
              "fixed point, alternative routing, trunk reservation, lattice models, optimization) "
              "were not read and nothing from them is implemented. Implemented: fixed routing with "
              "a 0-1 matrix A (a route uses one circuit on each of its links) and exponential "
              "holding times of mean 1; the source also allows several circuits per link and call, "
              "and any holding-time distribution with mean 1 (the stationary distribution does not "
              "depend on it). Part 1 contains no numerical example, so the numbers of circuits and "
              "the arrival rates have no default. Runs start with no call in progress (chosen).",
    ),
    analytic=("erlang_b", "loss_network_exact", "erlang_fixed_point"),
    verification=(
        "tests/verification/test_e9_transport.py::test_loss_product_form_matches_master_equation",
        "tests/verification/test_e9_transport.py::test_loss_single_link_is_erlang",
        "tests/verification/test_e9_transport.py::test_loss_line_network_matches_product_form",
        "tests/verification/test_e9_transport.py::test_loss_listed_routes_match_product_form",
        "tests/verification/test_e9_transport.py::test_erlang_fixed_point",
    ),
    notes="Needs an undirected network: a link is a group of circuits. Link weights are not used. "
          "A route uses one circuit on each of its links.",
)

_V7A = "tests/verification/test_batch7_agents.py::"

MINORITY_GAME = ModelSpec(
    id="PM-116", name="Minority game", engine="E12",
    summary="An odd number of players each pick one of two sides, round after round; whoever is on "
            "the side picked by fewer players wins. Each player decides with the best of a few fixed rules "
            "of thumb that look at who won the last few rounds.",
    rule=AgentRule(model="minority-game"),
    params=(
        ParamSpec(name="M", symbol="M", meaning="memory: the number of past outcomes a player looks at "
                  "(a whole number from 1 to 16); a strategy is a table with 2^M entries",
                  lower=1.0, upper=16.0),
        ParamSpec(name="S", symbol="S", meaning="number of strategies each player holds (a whole number)",
                  lower=1.0, default=5.0, default_origin="source",
                  default_reason="S = 5 in every figure of the source that fixes S (captions of Figs. 2, 3, 4, 7 "
                                 "and 11); Fig. 5 varies it from 2 to 9"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/s0378-4371(97)00419-6",
        implemented_from="Challet, Zhang, 'Emergence of cooperation and organization in an evolutionary game', "
                         "Physica A 246, 407-418 (1997); read as the authors' arXiv version "
                         "adap-org/9708006v2 (3 September 1997, same title and authors)",
        url="https://arxiv.org/abs/adap-org/9708006", read="full",
        locations="The paper has no section or equation numbers. Paragraphs 3-4 of the text and Table 1: N (odd) "
                  "players, sides A and B, the minority side wins and its members collect a point, the signal "
                  "is 1 when A wins, a strategy maps the last M bits to a side, S strategies per player drawn "
                  "at random; paragraph before Fig. 1: the start (a random strategy each, an artificial "
                  "signal of M bits), virtual points of all strategies, the strategy with the most points is "
                  "used; Figs. 1, 3 and 5 and their captions; the paragraph on Fig. 5: 'a player switches "
                  "immediately if another strategy has one virtual point more than that in use'",
        notes="Implemented: the basic game, in which every winner collects one point. Not implemented: (1) "
              "the payoff N/x − 2 of Fig. 4. As stated ('nearest integer values', x the number of winners) "
              "it pays nothing while the minority has more than 400 of 1001 players, which is where the game "
              "starts, so no strategy ever scores and nothing evolves; the two peaks of Fig. 4 were not "
              "obtained with this or three other readings of the rounding (rounding up, rounding down, no "
              "rounding), and the source does not say what else was done. (2) The mixed population of "
              "Fig. 2 (players with different memories in one game). (3) The evolutionary versions (the "
              "worst player replaced by a copy of the best, with or without mutation of a strategy or of "
              "the memory, Figs. 9-11): the source gives neither the interval between replacements nor the "
              "mutation probabilities. Read from the source: a player keeps the strategy in use until "
              "another has strictly more points. Chosen here, the source being silent: when several other "
              "strategies share the highest score the player takes one of them at random; strategies and "
              "the artificial first signal are drawn uniformly, a player's strategies independently (so two "
              "can coincide, as the source allows). The source does not say over how many rounds its success "
              "rates were taken; the scalars named 'late' use the second half of the run, success and "
              "switching rates all rounds. The memory is limited to 16 here (a table has 2^M entries; the "
              "source goes up to 10). The series have no value before the first round. Fig. 1 does not state "
              "S; the test uses 5. Reproduced: the widths of Fig. 1, the histogram of Fig. 3 (standard "
              "deviation and shape) and the average success rates of Fig. 5; the best and worst players of "
              "Fig. 5 and Figs. 6-8 are not checked.",
    ),
    analytic=("minority_game_random_variance", "minority_game_success_bound"),
    verification=(
        _V7A + "test_minority_game_three_players_by_hand",
        _V7A + "test_minority_game_matches_independent_implementation",
        _V7A + "test_minority_game_first_round_is_binomial",
        _V7A + "test_minority_game_points_add_up",
        _V7A + "test_minority_game_fluctuations_of_fig_1",
        _V7A + "test_minority_game_histogram_of_fig_3",
        _V7A + "test_minority_game_success_rate_of_fig_5",
    ),
    notes="There is no network: every player reacts to the same public record of which side won. The "
          "number of players is the run's count and must be odd. One step is one round; the game has no "
          "end state, so a run stops at the step limit.",
)

CODA = ModelSpec(
    id="PM-173", name="Continuous opinions and discrete actions (CODA)", engine="E12",
    summary="Everyone holds a private degree of belief in one of two options but shows only which option "
            "they pick. Seeing a neighbour's pick shifts the observer's belief one step towards it, so "
            "agreement breeds certainty.",
    rule=AgentRule(model="coda"),
    params=(
        ParamSpec(name="alpha", symbol="α", meaning="how reliable an agent takes a neighbour's choice to be: "
                  "the probability that a neighbour picks the better option. Each observation moves the "
                  "log-odds by ν = ln(α/(1 − α)); below 0.5 the agent moves away from what it sees",
                  lower=0.0, upper=1.0, default=0.7, default_origin="source",
                  default_reason="'the update step was chosen as α = 0.7, meaning a change in the log-odds of "
                                 "ν = 0.8473' (Sec. 3, the run of Figs. 1 and 2)"),
        ParamSpec(name="interaction", symbol="", kind="choice", choices=("voter", "sznajd"),
                  meaning="who is influenced: one random agent by one random neighbour (voter), or all "
                          "other neighbours of a random pair of neighbours that agree (Sznajd)",
                  default="voter", default_origin="chosen",
                  default_reason="the source treats both and names neither as the standard; voter "
                                 "interactions come first (Sec. 3) and carry its analysis"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1142/s0129183108012339",
        implemented_from="Martins, 'Continuous opinions and discrete actions in opinion dynamics problems', "
                         "Int. J. Mod. Phys. C 19, 617-624 (2008); read as the author's arXiv version "
                         "0711.1199v2 (11 August 2008, same title and author)",
        url="https://arxiv.org/abs/0711.1199", read="full",
        locations="Sec. 2: Eqs. (1)-(3), the log-odds l = ln(p/(1 − p)) change by ν = ln(α/(1 − α)) towards the "
                  "observed choice, with α = β; the choice is the sign of l. Sec. 3: an agent and one of its "
                  "neighbours are drawn at random and the agent is influenced; initial p uniform on "
                  "[0.4, 0.49] or [0.51, 0.6]; α = 0.7; 50 × 50 square lattice with periodic boundaries; the "
                  "straight-wall argument (mean change ν/2, standard deviation (√3/2)ν per update); Figs. 1 "
                  "and 2. Sec. 4: a random pair of neighbours that agree influences all their other "
                  "neighbours (six agents on the square lattice); Figs. 3 and 4",
        notes="Chosen here, the source being silent: an agent with log-odds exactly 0 counts as choosing A "
              "('one action must be chosen'); the initial probability comes from the lower or the upper "
              "interval with probability 1/2 each; a pair for the Sznajd interaction is drawn like the "
              "voter pair (a random agent, then one of its neighbours), and a neighbour of both members is "
              "moved once. On networks where degrees differ this choice of pair matters; the source uses "
              "only the square lattice, where it does not. One step of the engine is N draws; the time "
              "axis counts draws (voter: agent updates, as in the source's Fig. 1; Sznajd: pairs drawn, "
              "whether they agree or not). Fig. 2 (voter interactions) is reproduced. For Sznajd "
              "interactions the shape of Fig. 4 is reproduced but not its scale: the figure shows opinions "
              "up to about 1000 steps after 300,000 updates, while six agents moved per agreeing pair give "
              "720 steps in 300,000 pairs for an agent inside a domain; the captions of Figs. 3 and 4 do "
              "not say what is counted. The model has no end state: log-odds grow without bound inside a "
              "domain, so a run stops at the step limit. α = β is assumed throughout, as in the source "
              "after Eq. (2). The registry's parameter 'likelihood ratio of observing agreement' is "
              "α/(1 − α) = exp(ν).",
    ),
    analytic=("coda_log_odds_step", "coda_probability_at", "coda_wall_drift"),
    verification=(
        _V7A + "test_coda_two_agents_by_hand",
        _V7A + "test_coda_matches_independent_implementation",
        _V7A + "test_coda_numbers_printed_in_the_source",
        _V7A + "test_coda_straight_wall_drift_of_sec_3",
        _V7A + "test_coda_extremists_of_fig_2",
        _V7A + "test_coda_sznajd_six_agents_and_faster_domains",
    ),
    notes="Runs on an undirected network; the agents are the nodes (the count is not used). 'Steps from "
          "the middle' is the log-odds divided by ν: how many observations against it an agent needs "
          "before it changes its choice.",
)

KINETIC_EXCHANGE = ModelSpec(
    id="PM-176", name="Kinetic exchange opinion model", engine="E12",
    summary="Two people meet at random and each shifts their opinion by the other's opinion times a random "
            "factor, which is negative in a fraction p of meetings. Few negative meetings leave a majority "
            "view; many leave none.",
    rule=AgentRule(model="kinetic-exchange"),
    params=(
        ParamSpec(name="p", symbol="p", meaning="fraction of meetings in which the influence is negative",
                  lower=0.0, upper=1.0),
        ParamSpec(name="interaction", symbol="μ", kind="choice", choices=("discrete", "continuous"),
                  meaning="the factor μ of a meeting: −1 or +1 (discrete), or a number drawn evenly "
                          "between 0 and 1 with a negative sign in a fraction p of meetings (continuous)",
                  default="discrete", default_origin="chosen",
                  default_reason="the source treats both; the discrete factors are the case it solves "
                                 "exactly (Eqs. 2-8, p_c = 1/4)"),
        ParamSpec(name="q", symbol="q", meaning="fraction of meetings without any influence (μ = 0), "
                  "discrete factors only; p + q is at most 1",
                  lower=0.0, upper=1.0, default=0.0, default_origin="source",
                  default_reason="Sec. 4: 'q = 0 limit is the unrestricted case studied in the previous "
                                 "section', the model of Secs. 2-3"),
        ParamSpec(name="start", symbol="", kind="choice", choices=("uniform", "all +1"),
                  meaning="opinions at the start: drawn evenly between −1 and 1, or all equal to +1",
                  default="uniform", default_origin="chosen",
                  default_reason="the source uses both starts (Fig. 1) and reports the same order parameter; "
                                 "the uniform start favours neither sign"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.physa.2012.01.046",
        implemented_from="Biswas, Chatterjee, Sen, 'Disorder induced phase transition in kinetic models of "
                         "opinion dynamics', Physica A 391, 3257-3265 (2012); read as the authors' arXiv "
                         "version 1102.0902v4 (1 March 2012, 'Preprint submitted to Physica A')",
        url="https://arxiv.org/abs/1102.0902", read="full",
        locations="Sec. 2: Eq. (1), o_i(t+1) = o_i(t) + μ_ij o_j(t) and 'a similar equation' for o_j, any pair "
                  "can meet, opinions kept within [−1, 1], order parameter O = |Σ o_i|/N; Sec. 3: μ annealed "
                  "(drawn anew at each meeting), negative with probability p, discrete (±1) or continuous "
                  "in [−1, 1]; condensate fraction f_c; Eqs. (2)-(8): f_0 = p/(1 − p), p_c = 1/4 and the "
                  "order parameter for discrete μ; f_c = 2/3 above p_c; p_c = 0.3404 ± 0.0002 and "
                  "U* = 0.284 ± 0.004 for continuous μ; Fig. 1 (N = 4096, both starts); Sec. 4: μ = 0 with "
                  "probability q, Eqs. (10)-(13), p_c = (1 − q_c)/4",
        notes="The registry row claims a static network. The source defines the model for unrestricted "
              "pairs only ('our model is defined on a fully connected graph') and leaves lattices and "
              "networks to future work, so the model runs without a network. Read from the source: one "
              "factor μ is drawn per meeting and both agents are updated with it from the opinions of "
              "before the meeting ('one considers a similar equation for o_j'); the source's exact "
              "calculation notes that updating one or both 'does not matter'. The continuous distribution "
              "is not written out; it is read as a magnitude uniform on [0, 1] with a negative sign with "
              "probability p; with it the Binder cumulant at the source's p_c = 0.3404 equals the source's "
              "U* = 0.284 for two sizes and the share at ±1 above p_c is 0.227 (source: about 0.22). Not "
              "implemented: "
              "quenched factors (one fixed μ per pair), for which the source reports the same critical "
              "behaviour, and the distributions mentioned in passing (μ = 1 or −1/2; μ = ±μ_0 with "
              "μ_0 ≥ 2). One step of the engine is N meetings (our choice; it only sets how often the "
              "series is recorded) and the time axis counts meetings; the source's Monte Carlo step, N "
              "updates of an opinion, is N/2 meetings. A run ends early only when nothing can change any "
              "more (everyone at 0, or p = 0 and everyone at the same extreme). The 'late' scalars "
              "average over the second half of the recorded steps (our choice; the source says only that "
              "'sufficient relaxation time was given'). Eq. (8) of the source is misprinted: its square "
              "root should hold 9x/4 + 6x² + 4x³, which is Eq. (7) rewritten; Eqs. (6)-(7) reduce to "
              "O = √(1 − 4p)/(1 − p).",
    ),
    analytic=("kinetic_exchange_critical_p", "kinetic_exchange_order_parameter",
              "kinetic_exchange_neutral_share", "kinetic_exchange_binder_cumulant"),
    verification=(
        _V7A + "test_kinetic_exchange_two_agents_by_hand",
        _V7A + "test_kinetic_exchange_matches_independent_implementation",
        _V7A + "test_kinetic_exchange_matches_exact_markov_chain",
        _V7A + "test_kinetic_exchange_formulas_of_the_source",
        _V7A + "test_kinetic_exchange_steady_state_of_eqs_4_and_7",
        _V7A + "test_kinetic_exchange_dilution_of_eq_11",
        _V7A + "test_kinetic_exchange_continuous_transition",
    ),
    notes="There is no network: any two agents can meet, and the number of agents is the run's count.",
)

_WC_FIG11 = "Fig. 11a caption (the limit cycle)"

WILSON_COWAN = ModelSpec(
    id="PM-072", name="Wilson–Cowan", engine="E4",
    summary="Activity of two linked groups of nerve cells, one that excites and one that inhibits: "
            "depending on the input the pair rests, switches between a low and a high level, or oscillates.",
    rule=OdeRule(system="wilson-cowan", variables=("E", "I")),
    params=(
        ParamSpec(name="c1", symbol="c₁", lower=0.0, default=16.0, default_origin="source",
                  default_reason=_WC_FIG11,
                  meaning="strength of the excitation the excitatory cells give each other "
                          "(average number of excitatory synapses per excitatory cell)"),
        ParamSpec(name="c2", symbol="c₂", lower=0.0, default=12.0, default_origin="source",
                  default_reason=_WC_FIG11,
                  meaning="strength of the inhibition the excitatory cells receive from the inhibitory cells"),
        ParamSpec(name="c3", symbol="c₃", lower=0.0, default=15.0, default_origin="source",
                  default_reason=_WC_FIG11,
                  meaning="strength of the excitation the inhibitory cells receive from the excitatory cells"),
        ParamSpec(name="c4", symbol="c₄", lower=0.0, default=3.0, default_origin="source",
                  default_reason=_WC_FIG11,
                  meaning="strength of the inhibition the inhibitory cells give each other"),
        ParamSpec(name="a_e", symbol="aₑ", default=1.3, default_origin="source", default_reason=_WC_FIG11,
                  meaning="steepness of the response curve of the excitatory cells (its largest slope is aₑ/4)"),
        ParamSpec(name="theta_e", symbol="θₑ", default=4.0, default_origin="source",
                  default_reason=_WC_FIG11,
                  meaning="threshold of the excitatory cells: the input at which their response curve is steepest"),
        ParamSpec(name="a_i", symbol="aᵢ", default=2.0, default_origin="source", default_reason=_WC_FIG11,
                  meaning="steepness of the response curve of the inhibitory cells"),
        ParamSpec(name="theta_i", symbol="θᵢ", default=3.7, default_origin="source",
                  default_reason=_WC_FIG11, meaning="threshold of the inhibitory cells"),
        ParamSpec(name="r_e", symbol="rₑ", lower=0.0, default=1.0, default_origin="source",
                  default_reason="Fig. 11a caption; p. 11: 'we shall adopt this value for r_e and r_i from now on'",
                  meaning="refractory period of the excitatory cells: how long a cell that has just fired "
                          "cannot fire again", unit="msec"),
        ParamSpec(name="r_i", symbol="rᵢ", lower=0.0, default=1.0, default_origin="source",
                  default_reason="Fig. 11a caption; p. 11", unit="msec",
                  meaning="refractory period of the inhibitory cells"),
        ParamSpec(name="P", symbol="P", default=1.25, default_origin="source",
                  default_reason="Fig. 11a caption: 'constant stimulation P = 1.25'",
                  meaning="constant outside input to the excitatory cells"),
        ParamSpec(name="Q", symbol="Q", default=0.0, default_origin="source",
                  default_reason="p. 17, on Figs. 11 and 12: 'Q being set equal to zero'",
                  meaning="constant outside input to the inhibitory cells"),
        ParamSpec(name="tau_e", symbol="τₑ", default=8.0, default_origin="source", unit="msec",
                  default_reason="Fig. 11b caption: 'τ = 8 msec' (one value, used for both groups)",
                  meaning="time constant of the excitatory cells: how fast their activity follows its input"),
        ParamSpec(name="tau_i", symbol="τᵢ", default=8.0, default_origin="source", unit="msec",
                  default_reason="Fig. 11b caption: 'τ = 8 msec' (one value, used for both groups)",
                  meaning="time constant of the inhibitory cells"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/s0006-3495(72)86068-5",
        implemented_from="Wilson, Cowan, 'Excitatory and inhibitory interactions in localized populations "
                         "of model neurons', Biophysical Journal 12, 1-24 (1972); read as a scan of the "
                         "published article (24 pages) kept on a university course page",
        url="https://case.edu/artsci/math/thomas/b378s08/WilsonCowan1972BiophysicalJournal.pdf",
        read="full",
        locations="Eqs. (11) and (12): the model; text before Eq. (11): k_e and k_i are the largest "
                  "values of the response functions; Eq. (15): the response function; Eqs. (13)-(14): "
                  "isoclines; conditions (17)-(22) and Theorems 1-4; captions of Figs. 4-8 and 10-12: "
                  "parameter values",
        notes="Read from the scan's text layer; Eqs. (11), (12), (15)-(17) and (20)-(22) and the figures "
              "were read from the page images. The source describes one localised population made of an "
              "excitatory and an inhibitory group and no network: 'we may neglect spatial interactions' "
              "(p. 2); the extension to space is announced as a later paper. The registry row asks for a "
              "network; none is implemented. The response function is the logistic curve of Eq. (15), "
              "which the source uses for all its figures. Inputs P and Q are constant during a run; the "
              "brief pulses of Figs. 9 and 10 are not available. A run starts at rest (E = I = 0) unless "
              "initial values are given. The delayed equations before the time averaging (Eqs. 3-4) and "
              "the appendix on relative refractoriness are not implemented. Time is in msec. With the "
              "caption's τ = 8 msec the cycle of Fig. 11 has a period of 40 msec (25 Hz); the time axis "
              "of Fig. 11b and the frequencies of Fig. 12b show 50 msec (20 Hz), which τ = 10 msec gives. "
              "The amplitude and the average of E do agree with Figs. 11b and 12a. The cycle exists for P "
              "between about 1.09 and 1.88; the curves of Fig. 12 run from about 1.07 to about 2.1.",
    ),
    analytic=("wilson_cowan_steady_states", "wilson_cowan_conditions"),
    verification=(
        "tests/verification/test_e4_wilson_cowan.py::test_wilson_cowan_matches_independent_integration",
        "tests/verification/test_e4_wilson_cowan.py::test_wilson_cowan_without_feedback_closed_form",
        "tests/verification/test_e4_wilson_cowan.py::test_wilson_cowan_steady_states_of_figs_4_and_8",
        "tests/verification/test_e4_wilson_cowan.py::test_wilson_cowan_hysteresis_of_figs_5_and_6",
        "tests/verification/test_e4_wilson_cowan.py::test_wilson_cowan_limit_cycle_of_figs_11_and_12",
        "tests/verification/test_e4_wilson_cowan.py::test_wilson_cowan_conditions_of_the_theorems",
    ),
)

_ML_FIG9 = "Fig. 9 caption"

MORRIS_LECAR = ModelSpec(
    id="PM-187", name="Morris–Lecar", engine="E4",
    summary="Voltage across a patch of muscle membrane with two kinds of channels, calcium and "
            "potassium, neither of which shuts off by itself: a steady current makes it rest, "
            "oscillate, or settle on a plateau.",
    rule=OdeRule(system="morris-lecar", variables=("V", "M", "N")),
    params=(
        ParamSpec(name="current", symbol="I", default=300.0, default_origin="source", unit="µA/cm²",
                  default_reason="Fig. 10 caption: the 'control' solution is 'that computed in Fig. 9 for "
                                 "I = 300'; Fig. 9 varies I between 100 and 500",
                  meaning="constant current applied to the membrane"),
        ParamSpec(name="g_L", symbol="g_L", lower=0.0, default=2.0, default_origin="source",
                  default_reason=_ML_FIG9, unit="mmho/cm²", meaning="leak conductance"),
        ParamSpec(name="g_Ca", symbol="g_Ca", lower=0.0, default=4.0, default_origin="source",
                  default_reason=_ML_FIG9, unit="mmho/cm²",
                  meaning="conductance of the calcium channels when all are open"),
        ParamSpec(name="g_K", symbol="g_K", lower=0.0, default=8.0, default_origin="source",
                  default_reason=_ML_FIG9, unit="mmho/cm²",
                  meaning="conductance of the potassium channels when all are open"),
        ParamSpec(name="V_L", symbol="V_L", default=-50.0, default_origin="source", default_reason=_ML_FIG9,
                  unit="mV", meaning="potential at which the leak current is zero"),
        ParamSpec(name="V_Ca", symbol="V_Ca", default=100.0, default_origin="source",
                  default_reason=_ML_FIG9, unit="mV", meaning="equilibrium potential of calcium"),
        ParamSpec(name="V_K", symbol="V_K", default=-70.0, default_origin="source", default_reason=_ML_FIG9,
                  unit="mV", meaning="equilibrium potential of potassium"),
        ParamSpec(name="lambda_M", symbol="λ̄_M", lower=0.0, default=0.1, default_origin="source",
                  default_reason=_ML_FIG9, unit="1/msec", source_symbol="λ̄_M",
                  meaning="rate constant of the calcium channels at their half-open potential; used "
                          "only when the calcium channels are followed in time"),
        ParamSpec(name="lambda_N", symbol="λ̄_N", lower=0.0, default=1.0 / 15.0, default_origin="source",
                  default_reason=_ML_FIG9 + ": 1/15", unit="1/msec", source_symbol="λ̄_N",
                  meaning="rate constant of the potassium channels at their half-open potential"),
        ParamSpec(name="V1", symbol="V₁", default=10.0, default_origin="source", default_reason=_ML_FIG9,
                  unit="mV", meaning="potential at which half the calcium channels are open at steady state"),
        ParamSpec(name="V2", symbol="V₂", default=15.0, default_origin="source", unit="mV",
                  default_reason="Fig. 9 caption prints 'V2 = −15'; the sign is taken as a misprint: with "
                                 "+15, as in the captions of Figs. 3, 6 and 11, the curves of Fig. 9 are "
                                 "reproduced, with −15 there is no oscillation at any of its currents",
                  meaning="how gradually the calcium channels open with potential (reciprocal slope)"),
        ParamSpec(name="V3", symbol="V₃", default=-1.0, default_origin="source", default_reason=_ML_FIG9,
                  unit="mV", meaning="potential at which half the potassium channels are open at steady state"),
        ParamSpec(name="V4", symbol="V₄", default=14.5, default_origin="source", default_reason=_ML_FIG9,
                  unit="mV",
                  meaning="how gradually the potassium channels open with potential (reciprocal slope)"),
        ParamSpec(name="C", symbol="C", default=20.0, default_origin="source", default_reason=_ML_FIG9,
                  unit="µF/cm²", meaning="membrane capacitance"),
        ParamSpec(name="calcium_activation", symbol="M", kind="choice",
                  choices=("instantaneous", "dynamic"), default="instantaneous", default_origin="source",
                  default_reason="Fig. 9 caption: computed 'from the V, N-reduced system (Eq. 9)', as are "
                                 "Figs. 7, 8, 10 and 12",
                  meaning="'instantaneous': the calcium channels are always at their steady state for the "
                          "present potential (two equations, Eq. 9); 'dynamic': they relax towards it "
                          "(three equations, Eq. 1)"),
        ParamSpec(name="initial_potential", symbol="V(0)", default=-50.0, default_origin="source", unit="mV",
                  default_reason="Fig. 6 caption: 'The resting potential was taken to be −50 mV'; the "
                                 "curves of Figs. 9a and 10 start at −50 mV. The channels start at their "
                                 "steady state for this potential, as in the captions of Figs. 2 and 3",
                  meaning="potential at the start of the run"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/s0006-3495(81)84782-0",
        implemented_from="Morris, Lecar, 'Voltage oscillations in the barnacle giant muscle fiber', "
                         "Biophysical Journal 35, 193-213 (1981); read as the page images of the "
                         "published article at PubMed Central (PMC1327511)",
        url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1327511/", read="full",
        locations="Eqs. (1) and (2): the model with V, M and N; Eq. (9): the V, N-reduced system; "
                  "Eqs. (10)-(17): bounds, singular point and its stability; captions of Figs. 2, 6, 9, "
                  "10, 11 and 12: parameter values",
        notes="Read from 21 page images (no text layer). The source models one patch of membrane held "
              "at a uniform potential and no network; the registry row asks for a network with "
              "coupling, and none is implemented. The registry's 'two-variable' model is the source's "
              "V, N-reduced system (Eq. 9), the default here; the source's full model has three variables "
              "(Eq. 1). Eq. (1) prints the leak current as g_L(V_L); Eqs. (3) and (9) give g_L(V − V_L), "
              "which is used. The nonlinear calcium current and the calcium accumulation of Eqs. (6)-(8) "
              "are not implemented. Units as in the source: mV, msec, µA/cm², mmho/cm², µF/cm². "
              "Figures: Fig. 2b and Fig. 9 are reproduced. Fig. 6 gives no current; with I = 50 both its "
              "curves are reproduced, but with the two pairs (g_Ca, g_K) the other way round than the "
              "caption says. Fig. 11 (caption: I = 50) is reproduced in shape and range, but its period "
              "of about 145 msec is obtained with I = 35; I = 50 gives 59 msec. In Fig. 12a the point "
              "g_Ca = 4, g_K = 8 lies in the region marked 'damped oscillation', while Fig. 9 shows a "
              "sustained oscillation there (computed: marginally unstable).",
    ),
    analytic=("morris_lecar_singular_points", "morris_lecar_voltage_bounds"),
    verification=(
        "tests/verification/test_e4_morris_lecar.py::test_morris_lecar_matches_independent_integration",
        "tests/verification/test_e4_morris_lecar.py::test_morris_lecar_passive_membrane_closed_form",
        "tests/verification/test_e4_morris_lecar.py::test_morris_lecar_fig_9_in_and_out_of_oscillation",
        "tests/verification/test_e4_morris_lecar.py::test_morris_lecar_fig_2b_potassium_plateaus",
        "tests/verification/test_e4_morris_lecar.py::test_morris_lecar_fig_10_parameter_changes",
        "tests/verification/test_e4_morris_lecar.py::test_morris_lecar_fig_12b_bistability",
        "tests/verification/test_e4_morris_lecar.py::test_morris_lecar_fig_6_full_system",
        "tests/verification/test_e4_morris_lecar.py::test_morris_lecar_fast_calcium_limit",
        "tests/verification/test_e4_morris_lecar.py::test_morris_lecar_singular_point_and_bounds",
    ),
)

_HH_TABLE3 = "Table 3, column 'value chosen'"

HODGKIN_HUXLEY = ModelSpec(
    id="PM-069", name="Hodgkin–Huxley", engine="E4",
    summary="Voltage across a patch of nerve membrane with sodium and potassium channels that open "
            "and close with the voltage: a large enough push sets off an action potential, a brief "
            "all-or-nothing swing of about a tenth of a volt.",
    rule=OdeRule(system="hodgkin-huxley", variables=("V", "m", "h", "n")),
    params=(
        ParamSpec(name="initial_depolarisation", symbol="−V(0)", default=15.0, default_origin="source",
                  unit="mV",
                  default_reason="Fig. 12 and p. 525: of the calculated membrane action potentials only the "
                                 "one for an initial displacement of 15 mV is complete; Figs. 13, 16 and 19 "
                                 "use it",
                  meaning="how far a short shock at time 0 lowers the membrane potential below rest "
                          "(negative: raises it)"),
        ParamSpec(name="temperature", symbol="T", default=6.3, default_origin="source", unit="°C",
                  default_reason="p. 519: the expressions for the rate constants 'are appropriate to a "
                                 "temperature of 6.3° C'; Table 4",
                  meaning="temperature: every rate constant is multiplied by 3 for each 10 °C above 6.3 °C"),
        ParamSpec(name="current", symbol="I", default=0.0, default_origin="source", unit="µA/cm²",
                  default_reason="p. 522: a membrane action potential after a short shock is the solution "
                                 "'with I = 0'",
                  meaning="constant current through the membrane, counted as in the source: positive is "
                          "inward and raises the membrane potential, negative depolarises"),
        ParamSpec(name="initial_gates", symbol="m, h, n at 0", kind="choice",
                  choices=("resting", "initial-potential"), default="resting", default_origin="source",
                  default_reason="p. 522: 'm, n and h have their resting steady state values, when t = 0'. "
                                 "'initial-potential' is the anode break of p. 536: steady state values "
                                 "for the potential held before time 0",
                  meaning="where m, h and n start: at their resting values (a short shock), or at their "
                          "steady values for the starting potential (the membrane was held there long before)"),
        ParamSpec(name="C_M", symbol="C_M", default=1.0, default_origin="source", default_reason=_HH_TABLE3,
                  unit="µF/cm²", meaning="membrane capacity per unit area"),
        ParamSpec(name="g_Na", symbol="ḡ_Na", lower=0.0, default=120.0, default_origin="source",
                  default_reason=_HH_TABLE3, unit="mmho/cm²",
                  meaning="sodium conductance when all sodium channels are open"),
        ParamSpec(name="g_K", symbol="ḡ_K", lower=0.0, default=36.0, default_origin="source",
                  default_reason=_HH_TABLE3, unit="mmho/cm²",
                  meaning="potassium conductance when all potassium channels are open"),
        ParamSpec(name="g_l", symbol="ḡ_l", lower=0.0, default=0.3, default_origin="source",
                  default_reason=_HH_TABLE3, unit="mmho/cm²", meaning="leak conductance"),
        ParamSpec(name="V_Na", symbol="V_Na", default=-115.0, default_origin="source",
                  default_reason=_HH_TABLE3, unit="mV",
                  meaning="sodium equilibrium potential, measured from rest with depolarisation negative"),
        ParamSpec(name="V_K", symbol="V_K", default=12.0, default_origin="source", default_reason=_HH_TABLE3,
                  unit="mV",
                  meaning="potassium equilibrium potential, measured from rest with depolarisation negative"),
        ParamSpec(name="V_l", symbol="V_l", default=-10.613, default_origin="source", unit="mV",
                  default_reason=_HH_TABLE3 + ": 'exact value chosen to make the total ionic current zero "
                                 "at the resting potential'",
                  meaning="potential at which the leak current is zero, measured from rest with "
                          "depolarisation negative"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1113/jphysiol.1952.sp004764",
        implemented_from="Hodgkin, Huxley, 'A quantitative description of membrane current and its "
                         "application to conduction and excitation in nerve', Journal of Physiology 117, "
                         "500-544 (1952); read as a scan of the published article (45 pages) kept on a "
                         "university course page",
        url="https://www.its.caltech.edu/~jkenny/nb250c/papers/Hodgkin-1952e.pdf", read="full",
        locations="p. 518-519: Eq. (26) with Eqs. (7), (15), (16) and the rate constants, Eqs. (12), "
                  "(13), (20), (21), (23), (24); p. 519: units and the temperature rule; Table 3: "
                  "constants; p. 522: starting state of a membrane action potential; Table 4: "
                  "calculated action potentials; p. 536: anode break",
        notes="Read from the scan's text layer; the equations of pp. 518-519 and Tables 3 and 4 were "
              "read from the page images; Tables 2 and 5 and the figures were not read as images. "
              "The source describes the membrane of one fibre and no network: the registry row asks for a "
              "network with synaptic weights, and none is implemented. Implemented is the 'membrane' "
              "action potential, in which the potential is the same along the whole fibre (Eq. 26). "
              "The propagated action potential (Eqs. 30-31) is not implemented: its equation has to be "
              "solved by guessing the conduction velocity. Potentials follow the source: V is measured "
              "from rest and depolarisation is negative; the recorded series 'depolarisation' is −V, "
              "which is what the source plots. Units as in the source: mV, msec, µA/cm², mmho/cm², "
              "µF/cm². With the printed V_l = −10.613 the ionic current at V = 0 is 0.004 µA/cm², not "
              "exactly zero: the value that makes it zero with the printed equations is −10.599.",
    ),
    analytic=("hodgkin_huxley_steady_gates", "hodgkin_huxley_leak_potential"),
    verification=(
        "tests/verification/test_e4_hodgkin_huxley.py::test_hodgkin_huxley_matches_independent_integration",
        "tests/verification/test_e4_hodgkin_huxley.py::test_hodgkin_huxley_table_4_action_potentials",
        "tests/verification/test_e4_hodgkin_huxley.py::test_hodgkin_huxley_threshold_of_fig_12",
        "tests/verification/test_e4_hodgkin_huxley.py::test_hodgkin_huxley_resting_state",
        "tests/verification/test_e4_hodgkin_huxley.py::test_hodgkin_huxley_passive_membrane_closed_form",
        "tests/verification/test_e4_hodgkin_huxley.py::test_hodgkin_huxley_clamped_gates_closed_form",
        "tests/verification/test_e4_hodgkin_huxley.py::test_hodgkin_huxley_temperature_rule",
    ),
)

# ----------------------------------------------------------------- batch 8: finance
_EGJ_READS = ("The network records who holds whom: an edge u -> v of weight w means that v holds the "
              "share w of u (the paper's C_vu = w), so that losses travel along the edges; an undirected "
              "edge is a pair of holdings, one each way.")

_EGJ_OPEN = ("Every organisation owns exactly one asset (the paper's D = I, used in all its simulations "
             "and in its Sec. V); several assets per organisation are not implemented. Of the consistent "
             "sets of failures, the one with the fewest failures is computed (the paper's best-case "
             "equilibrium, Sec. II.B). The paper does not discuss rounding: an organisation fails when "
             "its value is below its threshold by more than 1e-12 of the threshold. With failure costs "
             "that are a share of the asset, the asset value after the shock is used (the paper's "
             "beta_i(p) = lambda_i p_i, Sec. I.E). Sec. III.B of the paper says that in its simulations a "
             "failing organisation loses beta_i = its threshold. Applied to every organisation, the one "
             "whose asset was set to 0 included, that rule gives much larger cascades than the paper's "
             "Fig. 2 (about 94% failing at expected degree 4.3 for theta = 0.93, where the figure shows "
             "about 45%). The figure is reproduced when the organisation whose asset is already worthless "
             "loses nothing more: either with beta_i = p_i (Sec. III.A, the default here) or with the "
             "threshold rule and no cost for the starting organisation; the two cannot be told apart "
             "from the figure.")

ELLIOTT_GOLUB_JACKSON = ModelSpec(
    id="PM-091", name="Elliott–Golub–Jackson", engine="E11",
    summary="Organisations hold shares of each other. One whose value falls below a threshold fails "
            "and loses a further lump of value, which its holders share; failures are found wave by wave.",
    rule=ClearingRule(process="cross-holdings", asset="asset_value", shock="shock", holdings="holdings",
                      integration="integration", threshold="threshold", threshold_rule="threshold_rule",
                      failure_cost="failure_cost", failure_cost_rule="failure_cost_rule"),
    params=(
        ParamSpec(name="holdings", symbol="C", kind="choice", choices=("equal-shares", "edge-weights"),
                  default="equal-shares", default_origin="source",
                  default_reason="Sec. III.A and III.B: C_ij = c G_ij / d_j, the form used in all the paper's "
                                 "simulated networks; 'edge-weights' is the general matrix C of Sec. I.A",
                  meaning="where the cross-holdings come from: a share c of every organisation split evenly "
                          "among the organisations that hold it (link weights are ignored), or the link "
                          "weights themselves as shares"),
        ParamSpec(name="integration", symbol="c", lower=0.0, upper=1.0, default=0.5, default_origin="source",
                  default_reason="Fig. 2: 'c = 0.5'", source_symbol="c",
                  meaning="share of every organisation held by other organisations, at least 0 and below 1 "
                          "(used with equal shares only)"),
        ParamSpec(name="asset_value", symbol="p", kind="scalar-or-node-vector", lower=0.0, default=1.0,
                  default_origin="source", default_reason="Sec. III.B: 'we also start with asset values of p_i = 1'",
                  meaning="value of the asset each organisation owns: one number for all or one per node"),
        ParamSpec(name="shock", symbol="s", lower=0.0, upper=1.0, default=1.0, default_origin="source",
                  default_reason="Sec. III.B, Step 4: 'drop the value (p_i) of i's proprietary asset to 0'",
                  meaning="share of its asset value that each starting organisation loses (1: the asset "
                          "becomes worthless)"),
        ParamSpec(name="threshold_rule", symbol="rule for v̲", kind="choice",
                  choices=("share-of-initial-value", "amount"), default="share-of-initial-value",
                  default_origin="source", default_reason="Sec. III.B, Step 3: thresholds θ v_i, v_i being the "
                                                          "value before the shock",
                  meaning="whether the threshold is a share θ of the organisation's value before the shock, "
                          "or an amount"),
        ParamSpec(name="threshold", symbol="θ", kind="scalar-or-node-vector", lower=0.0, default=0.93,
                  default_origin="source",
                  default_reason="Fig. 2, panel A: θ = 0.93, 'for which the curves display their typical "
                                 "nonmonotonicities clearly'; the paper works with θ between 0.8 and 1",
                  source_symbol="θ, v̲_i",
                  meaning="failure threshold: an organisation fails when its value is below it (a share of "
                          "the value before the shock, or an amount; one number for all or one per node)"),
        ParamSpec(name="failure_cost_rule", symbol="rule for β", kind="choice",
                  choices=("share-of-threshold", "share-of-asset", "amount"), default="share-of-asset",
                  default_origin="source",
                  default_reason="Sec. III.A: 'β_i = p_i, so that a failing organization has its proprietary "
                                 "asset completely devalued' (and footnote 54). Sec. III.B instead prints "
                                 "β_i = v̲_i; taken literally, that rule does not reproduce Fig. 2, the "
                                 "default does (see the notes). Sec. V uses half the threshold, Sec. II.B "
                                 "an amount",
                  meaning="whether the failure cost is a share of the organisation's asset value after the "
                          "shock, a multiple of its threshold, or an amount"),
        ParamSpec(name="failure_cost", symbol="β", kind="scalar-or-node-vector", lower=0.0, default=1.0,
                  default_origin="source",
                  default_reason="Sec. III.A: β_i = p_i, the whole asset (Sec. III.B: one times the threshold)",
                  source_symbol="β_i, λ_i",
                  meaning="value an organisation loses when it fails (a share of its asset, a multiple of "
                          "its threshold, or an amount; one number for all or one per node)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1257/aer.104.10.3115",
        implemented_from="Elliott, Golub & Jackson, 'Financial Networks and Contagion', American Economic "
                         "Review 104(10), 3115-3153 (2014), the published article, with its online appendix "
                         "(dated 29 August 2014)",
        url="https://authors.library.caltech.edu/records/cx1k1-jat80", read="sections",
        locations="Sec. I.A-I.G: Eqs. (1)-(5), dependency matrix A, the two-organisation example; Sec. II.A-II.C: "
                  "the example continued (Fig. 1) and the algorithm for cascade hierarchies; Sec. III.A: the "
                  "matrix C = c G / d, Lemma 2 and Proposition 3 (statements); Sec. III.B: the simulation "
                  "steps 1-5 and Figs. 2 and 4; Sec. V and Table 1; online appendix Sec. 1 and Sec. 10",
        notes="Read as the publisher's PDF deposited in the Caltech repository. Not read closely: Sec. I.H, "
              "Sec. IV (core-periphery, segregation, power-law and common-asset variants), the proofs, and "
              "Sec. 2-9 of the online appendix. " + _EGJ_READS + " " + _EGJ_OPEN,
    ),
    analytic=("cross_holdings_dependency",),
    verification=(
        "tests/verification/test_e11_cross_holdings.py::test_dependency_matrices_of_the_two_examples",
        "tests/verification/test_e11_cross_holdings.py::test_failure_frontiers_of_figure_1",
        "tests/verification/test_e11_cross_holdings.py::test_european_dependency_matrix",
        "tests/verification/test_e11_cross_holdings.py::test_best_case_equilibrium_by_enumeration",
        "tests/verification/test_e11_cross_holdings.py::test_hand_worked_chain",
        "tests/verification/test_e11_cross_holdings.py::test_first_failure_is_certain_up_to_half_integration",
        "tests/verification/test_e11_cross_holdings.py::test_figure_2_diversification_curve",
    ),
    notes=_EGJ_READS + " " + _EGJ_OPEN,
)

_CFS_OPEN = ("Implemented: the framework of Sec. 2 (payments, capital requirement, sales, price). Deposits "
             "and other outside creditors are not a separate parameter: they are obligations to a node that "
             "owes nothing and holds nothing, which is paid pro rata like any other creditor. Not "
             "implemented: the simulation algorithm of Sec. 3, which is described in words only (the 'sudden "
             "death' of a bank with a given loss, the handing over of a liquidated bank's interbank claims "
             "to its creditors, a floor on the price); its charts are therefore not reproduced. For a given "
             "price the greatest clearing vector is used (unique under the paper's Lemma 1). The price "
             "iteration ends when one step changes the price by less than 1e-12 of it; the paper gives no "
             "stopping rule. A sale smaller than 1e-12 of a node's holding counts as no sale.")

FIRE_SALE_CLEARING = ModelSpec(
    id="PM-135", name="Fire-sale clearing", engine="E11",
    summary="Banks owe each other money and all hold one illiquid asset valued at its market price. A bank "
            "short of capital sells the asset, the price falls for everyone, and more banks have to sell.",
    rule=ClearingRule(process="fire-sale", illiquid="illiquid_assets", liquid="liquid_assets",
                      capital_ratio="capital_ratio", price_impact="price_impact",
                      initial_price="initial_price"),
    params=(
        ParamSpec(name="illiquid_assets", symbol="e", kind="scalar-or-node-vector", lower=0.0,
                  meaning="units of the illiquid asset each node holds (worth 1 each at the price before "
                          "any sale): one number for all nodes or one per node"),
        ParamSpec(name="liquid_assets", symbol="c", kind="scalar-or-node-vector", lower=0.0,
                  meaning="cash and other liquid assets of each node, at a fixed price of 1: one number for "
                          "all nodes or one per node"),
        ParamSpec(name="price_impact", symbol="α", lower=0.0,
                  meaning="how fast the price falls with sales: price = exp(−α × units sold). 0 keeps the "
                          "price at 1. The paper's simulations choose α so that the price halves when "
                          "every unit is sold, α = ln 2 / (all units held)"),
        ParamSpec(name="capital_ratio", symbol="r*", lower=0.0, upper=1.0, default=0.07,
                  default_origin="source",
                  default_reason="Sec. 3.2: 'banks' equity must be at least 7% of total assets'",
                  meaning="required ratio of equity to assets (above 0, below 1); a node below it sells assets"),
        ParamSpec(name="initial_price", symbol="p₀", lower=0.0, upper=1.0, default=1.0,
                  default_origin="source",
                  default_reason="Sec. 2.3: the price is 1 when nothing is sold, 'the status quo price'; a "
                                 "lower value is the paper's 'downward shock to the price'",
                  meaning="price of the illiquid asset at which the balance sheets are first valued "
                          "(above 0, at most 1)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1162/jeea.2005.3.2-3.556",
        implemented_from="Cifuentes, Ferrucci & Shin, 'Liquidity risk and contagion', Bank of England Working "
                         "Paper no. 264 (2005), the authors' working-paper version of J. Eur. Econ. Assoc. "
                         "3(2-3), 556-566 (2005)",
        url="https://www.bankofengland.co.uk/-/media/boe/files/working-paper/2005/liquidity-risk-and-contagion.pdf",
        read="sections",
        locations="Sec. 2: Eqs. (1)-(3) and Lemma 1; Sec. 2.1: Eq. (4); Sec. 2.2: equilibrium and the sale "
                  "s_i(p); Sec. 2.3: Eq. (5), conditions (6)-(7), the step adjustment and Propositions 2-3; "
                  "Sec. 3.1-3.2 and Sec. 4.1-4.2 (read, not implemented)",
        notes="The journal article was not accessible; the working paper is the copy listed as open for its "
              "DOI and has the same title, authors and year, but is longer, so the journal text may differ. "
              "Not read closely: Sec. 1, Sec. 4.3 onwards and Sec. 5. " + _OWES + " " + _CFS_OPEN,
    ),
    analytic=("fire_sale_price",),
    verification=(
        "tests/verification/test_e11_fire_sale.py::test_hand_worked_first_sale",
        "tests/verification/test_e11_fire_sale.py::test_single_bank_price_matches_scalar_root",
        "tests/verification/test_e11_fire_sale.py::test_identical_banks_match_scalar_root",
        "tests/verification/test_e11_fire_sale.py::test_equilibrium_conditions_on_random_networks",
        "tests/verification/test_e11_fire_sale.py::test_no_price_impact_is_eisenberg_noe",
        "tests/verification/test_e11_fire_sale.py::test_matches_independent_reference",
    ),
    notes=_OWES + " " + _CFS_OPEN,
)

_GLT_READS = ("The network has two kinds of node, banks and assets: an edge from a bank to an asset with "
              "weight h says that the bank holds h units of money of that asset (the paper's m_ik a_i). A "
              "bank's total assets are the sum of its holdings, so cash is an asset node like any other, "
              "with price impact 0. A node is a bank (it has outgoing edges) or an asset (incoming edges), "
              "never both.")

_GLT_OPEN = ("The values are returns: a bank's return on its assets, an asset's price change. The start "
             "vector holds the shock to each asset (the paper's S) and, on bank nodes, a shock to that "
             "bank alone (the paper's idiosyncratic term of Eq. 1, used in its Eq. 15); the banks' direct "
             "returns M S are added before the first round. One iteration is one round of deleveraging; "
             "the paper studies the first round only, which is the default number of iterations. Further "
             "rounds multiply by the same matrix with the banks' assets left at their starting values, as "
             "the paper writes it; they can grow without bound. Not implemented: the cap of Eq. (3) (a "
             "bank cannot sell more than it has), which is not linear, and the alternative liquidation rule "
             "of Sec. 4.5. The measures AV, S(i) and V(i) of Eqs. (7), (9) and (12) are functions of the "
             "end state and are given by the analytic function fire_sale_measures.")

VULNERABLE_BANKS = ModelSpec(
    id="PM-137", name="Vulnerable banks", engine="E3",
    summary="Banks that lose money sell assets to get back to their target leverage. The sales move "
            "prices, which hits every other bank holding the same assets.",
    rule=LinearRule(operator="holdings", mode="iterate", leverage="leverage", impact="price_impact",
                    default_steps=1),
    params=(
        ParamSpec(name="leverage", symbol="b", kind="scalar-or-node-vector", lower=0.0,
                  source_symbol="B_ii = d_i / e_i",
                  meaning="target ratio of debt to equity of each bank: one number for all banks or one "
                          "per node (the entries of asset nodes are not used)"),
        ParamSpec(name="price_impact", symbol="l", kind="scalar-or-node-vector", lower=0.0,
                  source_symbol="L_kk",
                  meaning="price change of an asset per unit of money sold: one number for all assets or "
                          "one per node (the entries of bank nodes are not used). The paper's European "
                          "application uses 1e-13 per euro for every asset"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.jfineco.2014.11.006",
        implemented_from="Greenwood, Landier & Thesmar, 'Vulnerable Banks', draft of November 2011 (IDEI "
                         "working paper no. 700, Toulouse; SSRN 1961952), the authors' working-paper version "
                         "of J. Financ. Econ. 115(3), 471-485 (2015)",
        url="https://tse-fr.eu/sites/default/files/medias/doc/wp/2011/wp_idei_700.pdf", read="sections",
        locations="Sec. 3.1: Eqs. (1)-(6) and Assumptions 1-3; Sec. 3.2: Eqs. (7)-(17), aggregate "
                  "vulnerability, systemicness, vulnerability; Sec. 3.3: the two-bank examples, Eq. (18) and "
                  "the merger; Sec. 4.1-4.3 and 4.5 (data and results, read, not reproduced)",
        notes="The journal article was not accessible; the 2011 draft is the copy listed as open for its DOI. "
              "It was published more than three years later, so the journal text may differ. Not read: "
              "Sec. 1-2, Sec. 4.4, Sec. 5 (US banks), Sec. 6, appendices and tables. The paper's empirical "
              "results rest on bank data (EBA stress test 2011) that are not in the paper and were not "
              "used. " + _GLT_READS + " " + _GLT_OPEN,
    ),
    analytic=("fire_sale_measures",),
    verification=(
        "tests/verification/test_e3_vulnerable_banks.py::test_leverage_targeting_example",
        "tests/verification/test_e3_vulnerable_banks.py::test_two_bank_closed_forms_of_section_3_3",
        "tests/verification/test_e3_vulnerable_banks.py::test_merger_example",
        "tests/verification/test_e3_vulnerable_banks.py::test_matches_dense_matrix_formula",
        "tests/verification/test_e3_vulnerable_banks.py::test_measures_match_their_expansions",
    ),
    notes=_GLT_READS + " " + _GLT_OPEN,
)
from .traffic import BIHAM_MIDDLETON_LEVINE, INTELLIGENT_DRIVER, NAGEL_SCHRECKENBERG  # noqa: E402

_V8D = "tests/verification/test_batch8_social.py::"

INFORMATION_CASCADE = ModelSpec(
    id="PM-052", name="Bayesian information cascade", engine="E12",
    summary="People decide one after another whether to adopt something. Each has a private hint about "
            "whether it is worth it and sees what everyone before decided. After a few decisions the "
            "crowd outweighs any single hint, and everyone follows it, right or wrong.",
    rule=AgentRule(model="information-cascade"),
    params=(
        ParamSpec(name="p", symbol="p", meaning="accuracy of a private signal: the probability that it is "
                  "high when adopting is worth it, and low when it is not (strictly between 0.5 and 1)",
                  lower=0.5, upper=1.0, default=0.75, default_origin="chosen",
                  default_reason="the source has no standard value (Fig. 1 and Table 2 cover 0.5 to 1); "
                                 "0.75 is the value of its worked example in Sec. III.A.3"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1086/261849",
        implemented_from="Bikhchandani, Hirshleifer, Welch, 'A Theory of Fads, Fashion, Custom, and Cultural "
                         "Change as Informational Cascades', Journal of Political Economy 100(5), 992-1026 "
                         "(1992); the published article (a scan of the journal pages, read through its "
                         "text layer and, for Table 2, the page image)",
        url="http://www.dklevine.com/archive/refs41193.pdf", read="full",
        locations="Sec. II.A 'A Specific Model' and Table 1: a queue of individuals, each sees all earlier "
                  "decisions; cost of adopting C = 1/2; gain V is 0 or 1 with prior probability 1/2; signal H "
                  "with probability p > 1/2 when V = 1 and 1 - p when V = 0; an indifferent individual adopts "
                  "or rejects with equal probability. Eq. (1): probabilities of an UP cascade, no cascade and "
                  "a DOWN cascade after n individuals; Eqs. (2)-(3): the same given V = 1; footnote 11; "
                  "Sec. II.B: the definition of a cascade; Sec. III.A.3: 'if p = .75, the probability of "
                  "ending up in the correct cascade [is] .81 when there is no public information release'",
        notes="Implemented: the specific model of Sec. II.A (identical signal accuracy, all earlier actions "
              "observed). Every individual computes the probability that V = 1 from its own signal and "
              "from what the earlier actions reveal, by Bayes' rule; nothing about cascades is "
              "programmed in. An individual is 'in a cascade' when it would act the same after either "
              "signal (the definition of Sec. II.B). Not implemented: the general model of Sec. II.B "
              "(several values and signals, where an indifferent individual adopts), individuals of "
              "different accuracy (Sec. II.C), public releases of information (Sec. III, Table 2) and "
              "the change of value of Sec. V. The registry lists the prior as a parameter; in the model "
              "of Sec. II.A it is fixed at 1/2 together with C = 1/2, and both are constants here. "
              "Chosen here: p = 1 is refused (a signal that cannot be wrong makes some histories "
              "impossible; the general model assumes every signal has positive probability). Table 2 "
              "'no public information' prints .5645, .6950, .8100, .9065, .9724 for p = .55 to .95; "
              "Eq. (3) gives .5664, .6942, .8077, .9011, .9724. The paper does not say how the table was "
              "computed; the differences are of the size expected from simulation.",
    ),
    analytic=("cascade_probabilities", "cascade_probabilities_given_value"),
    verification=(
        _V8D + "test_cascade_first_individuals_by_hand",
        _V8D + "test_cascade_matches_the_counting_rule_of_the_source",
        _V8D + "test_cascade_probabilities_of_eq_1_and_eq_3",
        _V8D + "test_cascade_numbers_printed_in_the_source",
    ),
    notes="There is no network: individuals stand in a queue and each sees every earlier decision. The "
          "number of individuals is the run's count; one step is one decision and the run ends when the "
          "last individual has decided. The true value is drawn afresh in every realisation (1 or 0 with "
          "probability 1/2) and reported.",
)

MEME_COMPETITION = ModelSpec(
    id="PM-104", name="Limited-attention meme competition", engine="E12",
    summary="People on a follower network post new memes, repost what shows up on their screen, or return "
            "to something they posted before. Screens and memories only hold recent posts, so memes "
            "compete for attention: a few spread widely and most vanish at once.",
    rule=AgentRule(model="meme-competition"),
    params=(
        ParamSpec(name="p_n", symbol="p_n", meaning="probability that a selected agent posts a new meme "
                  "(instead of reading its screen)", lower=0.0, upper=1.0, default=0.45,
                  default_origin="source",
                  default_reason="Methods: 'The proportion of posts with new hashtags is approximately "
                                 "0.45 ± 0.05. We thus set p_n = 0.45 for all the simulations'"),
        ParamSpec(name="p_r", symbol="p_r", meaning="probability that a post on the screen catches the "
                  "agent's attention", lower=0.0, upper=1.0, default=0.016, default_origin="source",
                  default_reason="Table 1, standard simulation. The authors tuned it to the posts per "
                                 "user of their own follower network, which is not available; on "
                                 "another network it is only a starting point"),
        ParamSpec(name="p_m", symbol="p_m", meaning="probability that a post that caught the agent's "
                  "attention makes it post a meme from its own memory instead of reposting that post",
                  lower=0.0, upper=1.0, default=0.4, default_origin="source",
                  default_reason="Methods: 'Using the average value across all users (0.4 ± 0.01) we set "
                                 "p_m = 0.4'"),
        ParamSpec(name="t_w", symbol="t_w", meaning="how long a post stays on screens and in memory, in "
                  "time units (one unit is as many agent selections as there are agents)",
                  lower=0.0, default=1.0, default_origin="source",
                  default_reason="Model description: 'posts are removed after one time unit'; Table 1, "
                                 "standard simulation, t_w = 1.0"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/srep00335",
        implemented_from="Weng, Flammini, Vespignani, Menczer, 'Competition among memes in a world with "
                         "limited attention', Scientific Reports 2, 335 (2012); the published article "
                         "(open access)",
        url="https://www.nature.com/articles/srep00335.pdf", read="full",
        locations="'Model description' and Fig. 5 with its caption: a frozen directed network of friends "
                  "and followers; a screen of received posts and a memory of own posts; at each step a "
                  "random agent posts a new meme with probability p_n, otherwise each post on its screen "
                  "catches its attention with probability p_r and is then reposted with probability "
                  "1 − p_m, or a post chosen uniformly from memory is posted with probability p_m; posts "
                  "leave screen and memory after one time unit of N_u steps. 'Simulation results': the "
                  "window t_w. Table 1 and Methods: parameter values",
        notes="Left open by the source and chosen here: (1) when the memory is empty and a post from "
              "memory is called for, nothing is posted; (2) a post the agent makes while going through "
              "its screen enters its memory at once and can be drawn later in the same step; (3) the "
              "screen is gone through one followed agent after the other, each one's posts from the "
              "latest back (this matters only through point 2). A post stays for floor(t_w N) "
              "selections after the one in which it was made. Not reproduced: Table 1. The rule as "
              "described cannot give its 'average user activity' on any network of the stated size, "
              "see REGISTRY_ISSUES 11.D.7; the authors' follower network is not available, so Figs. 6 "
              "and 7 were not attempted. Not computed: the breadth of attention (entropy) of users "
              "and the number of users per meme; the run reports posts per meme, meme lifetimes "
              "(longest run of consecutive time units with a post, the source's definition) and posts "
              "per agent.",
    ),
    analytic=("meme_posting_rates", "meme_reposts_per_post"),
    verification=(
        _V8D + "test_meme_rule_by_hand",
        _V8D + "test_meme_matches_independent_implementation",
        _V8D + "test_meme_log_is_trimmed_without_changing_the_run",
        _V8D + "test_meme_without_attention_is_binomial",
        _V8D + "test_meme_posting_rates_without_memory",
        _V8D + "test_meme_runaway_stops_at_the_size_limit",
    ),
    notes="Runs on a network; the agents are the nodes (the run's count is not used). On a directed "
          "network a link from u to v means that v follows u: what u posts appears on the screen of v. On "
          "an undirected network every link works both ways. Link weights are not used. One step is one "
          "time unit. The model has no end state, so a run stops at the step limit; it stops earlier "
          "('size-limit') if reposting feeds on itself and more than 200 posts per agent are on "
          "record at once.",
)

SPECS: tuple[ModelSpec, ...] = (
    SI, SIS, SIR, SIRS, SEIR, SEIRS,
    INDEPENDENT_CASCADE, LINEAR_THRESHOLD, WATTS,
    RANDOM_WALK, RANDOM_WALK_RESTART, LAPLACIAN_DIFFUSION, FRIEDKIN_JOHNSEN,
    BASS, KURAMOTO, HAWKESN, HAWKES, GALTON_WATSON, MOTTER_LAI, BTW_SANDPILE,
    SITE_PERCOLATION, BOND_PERCOLATION, K_CORE, INTERDEPENDENT,
    ECHO_CHAMBERS,
    MAJORITY_RULE,
    VICSEK, HEGSELMANN_KRAUSE,
    DC_POWER_FLOW, RANDOM_FUSE, AUCTION,
    EISENBERG_NOE, DEBTRANK, ROGERS_VERAART,
    SUPERMARKET, PRIORITY_LIST,
    SWING, REPLICATOR,
    CORE_PERCOLATION, DIRECTED_PERCOLATION, INVASION_PERCOLATION,
    DEFFUANT_WEISBUCH, NAMING_GAME, SZNAJD,
    NOISY_VOTER, ZEALOT_VOTER, Q_VOTER,
    COMPETITIVE_SIR, COOPERATIVE_EPIDEMIC, KINOUCHI_COPELLI,
    GAI_KAPADIA, FIBER_BUNDLE, CRUCITTI_LATORA_MARCHIORI,
    COMMUNICABILITY, MAXIMAL_ENTROPY_WALK, LEVY_WALK,
    RFIM_AVALANCHES, HOPFIELD,
    TASEP, ZERO_RANGE, LOSS_NETWORK,
    MINORITY_GAME, CODA, KINETIC_EXCHANGE,
    WILSON_COWAN, MORRIS_LECAR, HODGKIN_HUXLEY,
    CONT_BOUCHAUD, LIMITED_PATH, FOOD_WEB,
    ELLIOTT_GOLUB_JACKSON, FIRE_SALE_CLEARING, VULNERABLE_BANKS,
    NAGEL_SCHRECKENBERG, BIHAM_MIDDLETON_LEVINE, INTELLIGENT_DRIVER,
    INFORMATION_CASCADE, MEME_COMPETITION,
)

_GOMPERTZ_TABLE = ("Art. 12, foot of the Northampton column of the table on p. 529 (Art. 7 derives it)")

GOMPERTZ = ModelSpec(
    id="PM-026", name="Gompertz", engine="E4",
    summary="How many of a group of people are still alive at each age, when the risk of dying "
            "is multiplied by the same factor every year. The same curve run the other way is a "
            "growth that slows down steadily as it nears a ceiling.",
    rule=OdeRule(system="gompertz", variables=("L",)),
    params=(
        ParamSpec(name="log_d", symbol="λ(d)", default=3.9265, default_origin="source",
                  default_reason=_GOMPERTZ_TABLE + ": λ(d) = 3,9265, the Northampton table between "
                                 "ages 15 and 60. Art. 7 prints 3,9264 (d = 8441) for the same constant. "
                                 "The choice of this table among the four fitted is ours",
                  meaning="common (base-10) logarithm of d, the scale of the number living: the "
                          "number living is d × g^(q^age)", source_symbol="λ(d)"),
        ParamSpec(name="loglog_g", symbol="λ²(g)", default=-0.88444, default_origin="source",
                  default_reason=_GOMPERTZ_TABLE + ": λ²(g) = 1̄,11556, i.e. -1 + 0.11556; the "
                                 "logarithm of g itself is negative (g = 0.7404)",
                  meaning="common logarithm of minus the common logarithm of g; g is below 1, and "
                          "the closer to 1 the lower the death rate at age 0",
                  source_symbol="λ²(g), 'the logarithm of the logarithm' of g"),
        ParamSpec(name="log_q", symbol="λ(q)", default=0.011213, default_origin="source",
                  default_reason=_GOMPERTZ_TABLE + ": λ(q) = ,011213 (q = 1.0261: the death rate "
                                 "grows by 2.61% per year of age)",
                  meaning="common logarithm of q, the factor by which the death rate per person is "
                          "multiplied for each unit of age; negative (q < 1) turns the curve into "
                          "a growth towards the ceiling d", unit="1/age", source_symbol="λ(q)"),
        ParamSpec(name="start_age", symbol="x₀", default=15.0, default_origin="source",
                  default_reason="Art. 7: 'taking a = 15'; the Northampton fit is offered for the "
                                 "ages 15 to 60 (run for 45 years to cover them)",
                  meaning="age at which the run starts; time in a run is age minus this", unit="age",
                  source_symbol="a (the first age of the fitted range)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1098/rstl.1825.0026",
        implemented_from="Gompertz, 'On the nature of the function expressive of the law of human "
                         "mortality, and on a new mode of determining the value of life contingencies', "
                         "Phil. Trans. R. Soc. 115, 513-583 (1825)",
        url="https://publikationen.ub.uni-frankfurt.de/files/11331/E001728041.pdf", read="sections",
        locations="Art. 5 (p. 518): intensity of mortality a q^x, the fluxion of the deaths a L_x q^x, "
                  "and L_x = d g^(q^x); Art. 6 (pp. 519-520): differences of log L_x at equal "
                  "intervals r form a geometric progression of ratio p = q^r; Arts. 7-10 (pp. 520-526): "
                  "the constants for the Northampton, Deparcieux, Swedish and Carlisle tables; "
                  "Art. 12 (pp. 528-529): the table of the formula's values against the four tables",
        notes="Read from the scan of the published paper held by the university library of Frankfurt "
              "(the copy listed in source_access.json; its text layer is OCR and garbles formulas, so "
              "pp. 518, 521, 525, 528 and 529 were read as page images). Chapter I (Arts. 1-12, "
              "pp. 513-529) was read; Chapter II (pp. 530-583, the valuation of annuities and its "
              "tables) was not. The paper defines a law of mortality: the number living falls with "
              "age. The registry row describes 'asymmetric saturating growth' with parameters a, b, c, "
              "the later use of the same function y = a exp(-b exp(-c t)); it is obtained here with "
              "log_q < 0 (a = d, b = -ln g, c = -ln q) but the source does not discuss it. The paper "
              "treats one aggregate, without a network. Gompertz applies the law only with log g "
              "negative, which is what the parameter loglog_g can express.",
    ),
    analytic=("gompertz_living", "gompertz_mortality", "gompertz_log_differences"),
    verification=(
        "tests/verification/test_e4_gompertz.py::test_gompertz_reproduces_the_table_of_art_12",
        "tests/verification/test_e4_gompertz.py::test_gompertz_matches_closed_form",
        "tests/verification/test_e4_gompertz.py::test_gompertz_log_differences_are_geometric",
        "tests/verification/test_e4_gompertz.py::test_gompertz_constants_of_art_7",
    ),
    notes="There is no network and no randomness. Initial values, if given, are the number living "
          "at the starting age.",
)

BOUCHAUD_MEZARD = ModelSpec(
    id="PM-256", name="Bouchaud–Mézard wealth model", engine="E4",
    summary="Everyone's wealth is multiplied by a random return on investments and, at the same "
            "time, flows between trading partners in proportion to what each owns. Little exchange "
            "leaves wealth in very few hands; more exchange spreads it.",
    rule=OdeRule(system="bouchaud-mezard", variables=("W",)),
    params=(
        ParamSpec(name="J", symbol="J", lower=0.0, default=0.01, default_origin="source",
                  default_reason="p. 6: 'one therefore has to choose J ∼ 0.01 per year, i.e. 1% of the "
                                 "total wealth of an individual is used in exchanges' (time in years)",
                  meaning="exchange rate: the share of its wealth a node passes on to its trading "
                          "partners per unit time (before normalisation)", unit="1/time",
                  source_symbol="J (the registry's exchange rate)"),
        ParamSpec(name="sigma", symbol="σ", lower=0.0, default=0.1, default_origin="source",
                  default_reason="p. 6: 'A reasonable order of magnitude for σ is 10% per √year', "
                                 "which with J = 0.01 gives the tail exponent μ = 2",
                  meaning="spread of the random returns: the return rate of each node is a white "
                          "noise of variance 2σ²", unit="1/√time",
                  source_symbol="σ (the registry's return variance is 2σ²)"),
        ParamSpec(name="m", symbol="m", default=0.0, default_origin="chosen",
                  default_reason="the source gives no value; m only shifts the growth rate of the "
                                 "average wealth (Eq. 4) and drops out of the shares (Eq. 5). Eq. 16 "
                                 "uses mean zero",
                  meaning="mean return rate (Stratonovich sense: the average wealth grows at rate m + σ²)",
                  unit="1/time", source_symbol="m"),
        ParamSpec(name="normalisation", symbol="norm", kind="choice",
                  choices=("mean-degree", "size", "none"),
                  meaning="what J is divided by to give the rate per link: the mean degree of the "
                          "network, the number of nodes, or nothing (the link weight times J)",
                  default="mean-degree", default_origin="source",
                  default_reason="p. 7: on a random graph of mean connectivity c the rate per link is "
                                 "J/c. 'size' is J/N of Eq. (3), all pairs linked; 'none' is a general "
                                 "symmetric J_ij of Eq. (2)"),
        ParamSpec(name="dt", symbol="Δt", lower=0.0, default=0.1, default_origin="chosen",
                  default_reason="step of the numerical integration; not from the source, which only "
                                 "mentions 'our numerical discretization of Eq. (2)'. 0.1 keeps the "
                                 "random return per step at 4.5% with the default σ; a run refuses a "
                                 "step longer than 0.5 divided by the fastest rate",
                  meaning="time step of the integration (stochastic Heun scheme)", unit="time"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/s0378-4371(00)00205-3",
        implemented_from="Bouchaud, Mézard, 'Wealth condensation in a simple model of economy', "
                         "arXiv:cond-mat/0002374v1 (24 Feb 2000), the preprint of the Physica A article the "
                         "registry cites",
        url="https://arxiv.org/abs/cond-mat/0002374v1", read="full",
        locations="Eq. (2): the model, Stratonovich sense, η of mean m and variance 2σ²; Eq. (3): all "
                  "pairs linked, J_ij = J/N; Eq. (4): growth of the average wealth; Eqs. (5)-(7): "
                  "stationary distribution of the shares and μ = 1 + J/σ²; Eq. (10): Y2; "
                  "Eqs. (14)-(15): relaxation; p. 6: orders of magnitude of σ and J; p. 7: random "
                  "graph, rate J/c per link, Fig. 3",
        notes="The authors' arXiv version (v1) of the registry's paper was read in full; the journal "
              "text was not seen. Implemented: Eq. (2) with a symmetric J_ij on a static undirected "
              "network. Not implemented: the taxes of Eqs. (11)-(13), the discrete-time variants of "
              "Eqs. (8) and (16), and asymmetric J_ij (Eq. 18). The equation is stochastic. It is "
              "integrated with the stochastic Heun scheme at a fixed step dt, which converges to the "
              "Stratonovich solution the source specifies (ref. [6] of the source); the source does "
              "not say how its own simulations were discretised. The source gives no initial "
              "condition: runs start from equal wealth 1 unless wealths are given (the stationary "
              "shares do not depend on it). Fig. 3 (tail exponents on a random graph with c = 4) is "
              "not reproduced as a test; see REGISTRY_ISSUES 11.C.",
    ),
    analytic=("wealth_tail_exponent", "wealth_share_density", "wealth_growth_rate",
              "wealth_relaxation_time"),
    verification=(
        "tests/verification/test_e4_wealth.py::test_heun_scheme_on_geometric_brownian_motion",
        "tests/verification/test_e4_wealth.py::test_wealth_without_exchange_is_lognormal",
        "tests/verification/test_e4_wealth.py::test_wealth_average_grows_as_eq_4",
        "tests/verification/test_e4_wealth.py::test_wealth_shares_follow_eq_7",
        "tests/verification/test_e4_wealth.py::test_wealth_exchange_without_noise_matches_matrix_exponential",
        "tests/verification/test_e4_wealth.py::test_wealth_condenses_when_exchange_is_weak",
    ),
    notes="Each realisation draws its own random returns. Wealth is not bounded: the average grows "
          "as exp((m + σ²) t), so very long runs with large σ overflow.",
)

SPECS = (*SPECS, GOMPERTZ, BOUCHAUD_MEZARD)
# ------------------------------------------------- batch 8, package "exchange"
POLYA_CONTAGION = ModelSpec(
    id="PM-212", name="Polya urn contagion", engine="E1",
    summary="Every node owns an urn of red (infection) and black (health) balls. At each step every node "
            "draws a ball from its own urn pooled with its neighbours' urns; red means infected at that "
            "step. Each draw adds balls of the drawn colour to the node's urn, so infection around a "
            "node makes later infection more likely.",
    rule=UrnContagionRule(states=("healthy", "infected"), red="red", black="black",
                          add_red="add_red", add_black="add_black", memory="memory"),
    params=(
        ParamSpec(name="red", symbol="R", kind="scalar-or-node-vector", source_symbol="R_i",
                  meaning="red balls in each urn at the start (one number for all nodes, or one per node); "
                          "must be greater than 0",
                  default=1.0, default_origin="chosen",
                  default_reason="the source draws the starting numbers at random and lists them only "
                                 "outside the paper; one ball of each colour is the smallest urn it allows "
                                 "(R_i, B_i are positive whole numbers) and gives an infection chance of 1/2"),
        ParamSpec(name="black", symbol="B", kind="scalar-or-node-vector", source_symbol="B_i",
                  meaning="black balls in each urn at the start (one number for all nodes, or one per "
                          "node); must be greater than 0",
                  default=1.0, default_origin="chosen",
                  default_reason="as for the red balls: not given in the source; one ball of each colour"),
        ParamSpec(name="add_red", symbol="Δr", lower=0.0, source_symbol="Δ_r",
                  meaning="red balls added to a node's urn after it draws red",
                  default=2.0, default_origin="source",
                  default_reason="Hayhoe, Alajaji, Gharesifard, Fig. 4 caption: 'Δ_r = 2 for all cases'"),
        ParamSpec(name="add_black", symbol="Δb", lower=0.0, source_symbol="Δ_b",
                  meaning="black balls added to a node's urn after it draws black",
                  default=2.0, default_origin="source",
                  default_reason="Hayhoe, Alajaji, Gharesifard, Fig. 4(c): Δ_b / Δ_r = 1 with Δ_r = 2; Secs. IV "
                                 "and V assume Δ_r = Δ_b throughout"),
        ParamSpec(name="memory", symbol="M", lower=0.0, source_symbol="M",
                  meaning="number of steps for which added balls stay in an urn; 0 means they stay for good",
                  default=0.0, default_origin="source",
                  default_reason="Hayhoe, Alajaji, Gharesifard, Sec. III: the model keeps all added balls; finite "
                                 "memory is the variant of Remark 3.2 (Fig. 4 uses M = 50)"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tcns.2017.2781467",
        implemented_from="Hayhoe, Alajaji, Gharesifard, 'A Polya contagion model for networks', IEEE "
                         "Transactions on Control of Network Systems 5(4), 1998-2010 (2018); read as the "
                         "authors' arXiv version 1705.02239v3 (27 November 2017)",
        url="https://arxiv.org/abs/1705.02239", read="full",
        locations="Sec. II (classical Polya process); Sec. III: urns R_i, B_i, the super urn of a node and its "
                  "neighbours, simultaneous draws, Δ_r,i(t) and Δ_b,i(t), Eqs. (1)-(4), the average infection "
                  "rate and the network susceptibility, Remark 3.2 and Proposition 3.3 (finite memory); "
                  "Sec. IV: Lemma 4.1, Remark 4.2, Lemma 4.3 (complete networks), Theorems 4.4-4.6 "
                  "(martingales); Sec. V: Models I, II(a), II(b), Lemma 5.1, Fig. 3, the comparison with the "
                  "discrete-time SIS model and Fig. 4; Sec. VI",
        notes="The source lets the numbers of added balls depend on the node and on time; here they are "
              "one number each for the whole run, the case the source analyses and simulates. The source "
              "assumes a connected network; this is not enforced. The starting numbers of balls used for "
              "the source's figures are listed only in an online folder outside the paper, so its "
              "figures are not reproduced; the closed-form results of Sec. IV are (see the verification "
              "tests).",
    ),
    analytic=("polya_complete_red_probability", "polya_complete_pair_probability",
              "polya_two_node_consecutive_probability", "polya_limit_beta"),
    verification=(
        "tests/verification/test_e1_urn_contagion.py::test_two_node_consecutive_reds_match_remark_4_2[red0-black0-1.0]",
        "tests/verification/test_e1_urn_contagion.py::test_two_node_consecutive_reds_match_remark_4_2[red1-black1-2.0]",
        "tests/verification/test_e1_urn_contagion.py::test_two_node_consecutive_reds_match_remark_4_2[red2-black2-0.5]",
        "tests/verification/test_e1_urn_contagion.py::test_complete_network_marginals_match_lemmas_4_1_and_4_3[3-red0-black0-2.0]",
        "tests/verification/test_e1_urn_contagion.py::test_complete_network_marginals_match_lemmas_4_1_and_4_3[4-red1-black1-1.0]",
        "tests/verification/test_e1_urn_contagion.py::test_engine_update_equals_the_source_formulas_on_a_network_that_is_not_complete",
        "tests/verification/test_e1_urn_contagion.py::test_susceptibility_is_a_martingale_on_regular_networks_only",
        "tests/verification/test_e1_urn_contagion.py::test_simulated_histories_have_the_exact_probabilities[0]",
        "tests/verification/test_e1_urn_contagion.py::test_simulated_histories_have_the_exact_probabilities[2]",
        "tests/verification/test_e1_urn_contagion.py::test_memory_changes_the_process_only_after_it_runs_out",
        "tests/verification/test_e1_urn_contagion.py::test_run_reports_what_the_urns_hold",
    ),
    notes="Time 0 is the state before the first draw: all nodes are shown as healthy and the two last "
          "series give the urns as set up. A run has no end of its own and stops at the step limit "
          "(1000 by default, the length of the source's runs). The engine draws all nodes from the urns "
          "as they were before the step. Not implemented: numbers of added balls that vary by node or in "
          "time (Theorem 4.6's curing schedules), and the fitting of a classical Polya process by "
          "divergence (Model I); the parameters of Models II(a) and II(b) are in unde.analytic.polya_limit_beta.",
)

KINETIC_WEALTH = ModelSpec(
    id="PM-257", name="Kinetic wealth exchange", engine="E1",
    summary="Agents trade in random pairs: each keeps a fixed fraction of its money and the rest of the "
            "pair's money is split between the two at random. Total money never changes. Without saving "
            "most agents end up with little; with saving the typical agent keeps a share of the mean.",
    rule=PairExchangeRule(agents="agents", mean="money_per_agent", saving="saving"),
    params=(
        ParamSpec(name="saving", symbol="λ", lower=0.0, upper=1.0, source_symbol="λ",
                  meaning="saving propensity: the fraction of its money each agent keeps out of a trade "
                          "(at least 0, below 1)",
                  default=0.0, default_origin="chosen",
                  default_reason="the source states the rule for any λ (Sec. VII) but gives no value; λ = 0 "
                                 "is the case for which it states the result, the exponential "
                                 "Boltzmann-Gibbs distribution of money"),
        ParamSpec(name="agents", symbol="N", lower=2.0, source_symbol="N",
                  meaning="number of agents (a whole number)",
                  default=500.0, default_origin="source",
                  default_reason="Dragulescu, Yakovenko, Fig. 1: N = 500"),
        ParamSpec(name="money_per_agent", symbol="T", source_symbol="M/N",
                  meaning="money each agent starts with; the mean money per agent, which the source calls "
                          "the temperature T = M/N",
                  default=1000.0, default_origin="source",
                  default_reason="Dragulescu, Yakovenko, Fig. 1: N = 500, M = 5 x 10^5; Sec. III: 'Initially, all "
                                 "agents are given the same amount of money'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s100510070114",
        implemented_from="Dragulescu, Yakovenko, 'Statistical mechanics of money', Eur. Phys. J. B 17, 723-729 "
                         "(2000); read as the authors' arXiv version cond-mat/0001432v4 (4 August 2000, 'final "
                         "version 4 ... to be published in Eur. Phys. J. B')",
        url="https://arxiv.org/abs/cond-mat/0001432", read="full",
        locations="Sec. II: conservation of money in each transaction, no debt, the Boltzmann-Gibbs law "
                  "P(m) = exp(-m/T)/T with T = M/N; Sec. III: all agents start with the same money, one "
                  "random pair at a time, Fig. 1 (N = 500, M = 5 x 10^5, time 4 x 10^5); Sec. VI: time-"
                  "reversal symmetry; Sec. VII: the rule with saving, [m_i, m_j] -> [λ m_i + ε(1 - λ)(m_i + m_j), "
                  "λ m_j + (1 - ε)(1 - λ)(m_i + m_j)], and the statement that its stationary distribution "
                  "is not exponential for λ ≠ 0",
        notes="The registry's DOI is this paper, whose own trading rules have no saving; the registry's "
              "key parameter, the saving propensity, belongs to the rule this paper states in Sec. VII and "
              "attributes to Chakraborti and Chakrabarti (Eur. Phys. J. B 17, 167 (2000), "
              "doi:10.1007/s100510070173), a different paper. The rule is implemented as written in the "
              "registry's source; see REGISTRY_ISSUES 11.E.2. The registry row claims a static network; the "
              "source has none (any two agents can trade), so the model runs without a network. Not "
              "implemented: the source's other trading rules (a fixed amount, a random fraction of the "
              "pair's or of the system's average money passed from a random loser to a random winner), "
              "debt, firms, the bank, and taxes with subsidies.",
    ),
    analytic=("wealth_stationary_variance", "wealth_exponential_share_below"),
    verification=(
        "tests/verification/test_e1_wealth_exchange.py::test_one_trade_is_the_rule_of_sec_vii[3.0-5.0-0.25-0.0]",
        "tests/verification/test_e1_wealth_exchange.py::test_one_trade_is_the_rule_of_sec_vii[10.0-0.0-0.9-0.4]",
        "tests/verification/test_e1_wealth_exchange.py::test_one_trade_is_the_rule_of_sec_vii[1.5-7.25-0.0-0.8]",
        "tests/verification/test_e1_wealth_exchange.py::test_one_trade_is_the_rule_of_sec_vii[2.0-2.0-0.5-0.3]",
        "tests/verification/test_e1_wealth_exchange.py::test_money_is_conserved_and_never_negative[0.0]",
        "tests/verification/test_e1_wealth_exchange.py::test_money_is_conserved_and_never_negative[0.5]",
        "tests/verification/test_e1_wealth_exchange.py::test_money_is_conserved_and_never_negative[0.9]",
        "tests/verification/test_e1_wealth_exchange.py::test_without_saving_the_distribution_is_boltzmann_gibbs",
        "tests/verification/test_e1_wealth_exchange.py::test_stationary_variance_matches_the_exact_value[0.0-2]",
        "tests/verification/test_e1_wealth_exchange.py::test_stationary_variance_matches_the_exact_value[0.6-2]",
        "tests/verification/test_e1_wealth_exchange.py::test_stationary_variance_matches_the_exact_value[0.3-3]",
        "tests/verification/test_e1_wealth_exchange.py::test_stationary_variance_matches_the_exact_value[0.5-50]",
        "tests/verification/test_e1_wealth_exchange.py::test_stationary_variance_matches_the_exact_value[0.9-500]",
        "tests/verification/test_e1_wealth_exchange.py::test_with_saving_the_low_end_empties_as_the_source_states",
    ),
    notes="One step of the engine is N trades (our choice; it only sets how often the series is "
          "recorded) and the time axis counts trades, as the source's Fig. 1 does. A run has no end of "
          "its own: it stops at the step limit, by default 800 steps, which with 500 agents is the "
          "4 x 10^5 trades of the source's Fig. 1. The 'late' numbers average over the second half of "
          "the recorded steps (our choice). The spread is the standard deviation of the agents' money "
          "divided by the mean; for the exponential distribution it is 1, the Gini coefficient is 1/2 and "
          "the share of agents below half the mean is 1 - exp(-1/2) = 0.39.",
)

SPECS = (*SPECS, POLYA_CONTAGION, KINETIC_WEALTH)
from .catalogue_opinion2 import OPINION2_SPECS  # noqa: E402

SPECS = (*SPECS, *OPINION2_SPECS)

from .catalogue_oscillators import QIF_NETWORK, SWARMALATORS, TIPPING_NETWORK  # noqa: E402

SPECS = (*SPECS, TIPPING_NETWORK, QIF_NETWORK, SWARMALATORS)
from .catalogue_biology import KINASE_CASCADE, ROSS_MACDONALD, VACCINATION_GAME  # noqa: E402

SPECS = (*SPECS, ROSS_MACDONALD, VACCINATION_GAME, KINASE_CASCADE)
from .catalogue_walks2 import WALKS2_SPECS  # noqa: E402

SPECS = (*SPECS, *WALKS2_SPECS)
from .catalogue_activity import ACTIVITY_SPECS  # noqa: E402

SPECS = (*SPECS, *ACTIVITY_SPECS)

#: Registry rows that were attempted and could not be implemented, with the reason.
BLOCKED: dict[str, str] = {
    "PM-045": "Voter: source (Holley & Liggett 1975) could not be retrieved; no substitute approved.",
    "PM-046": "DeGroot: source (DeGroot 1974) could not be retrieved; no substitute approved.",
    "PM-038": "Jackson queueing network: source (Jackson 1957, Operations Research 5(4), 518) is behind "
              "a paywall (HTTP 403 at pubsonline.informs.org) and OpenAlex lists no open copy; "
              "no substitute approved.",
    "PM-070": "FitzHugh-Nagumo network: source (FitzHugh 1961, Biophysical Journal 1(6), 445-466) could "
              "not be read: the publisher's page refused automated access (HTTP 403 at cell.com) "
              "and PubMed Central (PMC1366333) offers page images only, behind an automated-access "
              "check; no text was obtained. Its abstract describes a model of one nerve membrane, "
              "so the network coupling the registry lists would in any case need another source. "
              "No substitute approved.",
    "PM-097": "Nonlinear Hawkes: source (Bremaud & Massoulie 1996, Annals of Probability 24(3), "
              "1563-1588) could not be read: Project Euclid, the only open copy OpenAlex lists, "
              "answered the request for the PDF with an automated-access check and no article; "
              "no other copy was found. Only the abstract was seen. No substitute approved.",
    "PM-260": "Self-correcting point process: source (Isham & Westcott 1979, Stochastic Processes "
              "and their Applications 8(3), 335-347) could not be read: the publisher's page "
              "refused automated access (HTTP 403 at sciencedirect.com) and no other copy was "
              "found. Not even the abstract was obtained from the publisher. No substitute approved.",
    "PM-083": "Multitype branching: source (Kesten & Stigum 1966, Annals of Mathematical Statistics "
              "37(5), 1211-1223) could not be read: Project Euclid, the only open copy OpenAlex "
              "lists, answered the request for the PDF with an automated-access check and no "
              "article; no other copy was found. No substitute approved.",
    "PM-213": "Threshold model with spontaneous adoption: the registry's source (Karsai, Iniguez, Kaski, "
              "Kertesz, J. R. Soc. Interface 11, 20140694 (2014); main text read in full) does not define the model "
              "the row describes. The row asks for fractional-threshold adoption with spontaneous "
              "adopters and a share of immune nodes on engine E2; the paper's model has no threshold "
              "and no immune nodes: a susceptible node adopts with probability p_a + p_p (1 - p_a) n_i, "
              "linear in the fraction n_i of adopting neighbours, and adopters stop temporarily "
              "(back to susceptible) or for good. The row's mechanism matches later papers by the same "
              "group (Ruan et al., Phys. Rev. Lett. 115, 218702 (2015); Karsai et al., Sci. Rep. 6, "
              "27178 (2016)), which are different papers and not approved as sources. Nothing was "
              "implemented; see REGISTRY_ISSUES 10.F.1.",
    "PM-217": "Active rotators: source (Shinomoto & Kuramoto 1986, Progress of Theoretical Physics "
              "75(5), 1105-1110) could not be read: the publisher's PDF, the only open copy OpenAlex "
              "lists, answered with an automated-access check (HTTP 403 at academic.oup.com) and no "
              "article; the repository record OpenAlex lists (CiteSeerX) did not answer. Not even "
              "the abstract was obtained. No substitute approved. Nothing was implemented; see "
              "REGISTRY_ISSUES 11.C.1.",
    "PM-239": "Rock-paper-scissors cyclic competition: the registry's source (Reichenbach, Mobilia, Frey, "
              "Nature 448, 1046 (2007); read in full as arXiv:0709.0217v2, with Methods and Supplementary "
              "Information) names the reactions (selection σ, reproduction μ, exchange ε between "
              "nearest neighbours on a periodic square lattice) but does not say how the rates are "
              "counted: per individual acting on one random neighbour, or per pair of neighbours; nor "
              "how the exchange rate enters its mobility M = 2ε/N beyond 'proportional'. The most "
              "literal reading (each individual acts at rates σ, μ, ε on one neighbour picked at "
              "random; time from the rates) was simulated: it gives the extinction probabilities of the "
              "source's Fig. 2b at low mobility for 30 x 30 and 40 x 40 sites (0.13 and 0.018 against "
              "0.12 and 0.012 read from the figure) but 0.33-0.38 against 0.26 for 20 x 20, and the rise "
              "of the extinction probability with M comes at a mobility 4 to 6 times larger than in "
              "the figure; no simple change of convention tried reproduces the figure. The meaning of "
              "the parameters, and so the critical mobility, cannot be fixed from the source without "
              "guessing. Nothing was implemented; see REGISTRY_ISSUES 11.E.1.",
    "PM-238": "Civil violence (Epstein 2002): the source leaves five rules open (shape of vision, movement, "
              "what a jailed agent does, the draw of the jail term, cop movement), and with the readings "
              "tried the paper's central result (punctuated outbursts; mean wait 60, mean total "
              "activation 708 in Run 2) does not appear (steady level of about 40 actives); the copy read "
              "was the working paper, which names two more authors. Nothing is implemented; see "
              "REGISTRY_ISSUES 11.D.3.",
}

from .catalogue_contagion import AWARENESS_EPIDEMIC, BLOCKED_CONTAGION, SPONTANEOUS_RECOVERY  # noqa: E402

SPECS = (*SPECS, AWARENESS_EPIDEMIC, SPONTANEOUS_RECOVERY)
BLOCKED.update(BLOCKED_CONTAGION)
from .catalogue_overload import OVERLOAD_SPECS  # noqa: E402

SPECS = (*SPECS, *OVERLOAD_SPECS)
from .catalogue_social2 import BLOCKED_SOCIAL2, SOCIAL2_SPECS  # noqa: E402

SPECS = (*SPECS, *SOCIAL2_SPECS)
BLOCKED.update(BLOCKED_SOCIAL2)
from .catalogue_epidemic2 import BLOCKED_EPIDEMIC2, EPIDEMIC2_SPECS  # noqa: E402

SPECS = (*SPECS, *EPIDEMIC2_SPECS)
BLOCKED.update(BLOCKED_EPIDEMIC2)
from .catalogue_bistable import BISTABLE_SPECS, BLOCKED_BISTABLE  # noqa: E402

SPECS = (*SPECS, *BISTABLE_SPECS)
BLOCKED.update(BLOCKED_BISTABLE)
from .catalogue_mobility import MOBILITY_SPECS  # noqa: E402

SPECS = (*SPECS, *MOBILITY_SPECS)
from .catalogue_popularity import POPULARITY_SPECS  # noqa: E402

SPECS = (*SPECS, *POPULARITY_SPECS)
from .catalogue_transients import BLOCKED_TRANSIENTS, TRANSIENTS_SPECS  # noqa: E402

SPECS = (*SPECS, *TRANSIENTS_SPECS)
BLOCKED.update(BLOCKED_TRANSIENTS)
from .catalogue_editwar import EDITWAR_SPECS  # noqa: E402

SPECS = (*SPECS, *EDITWAR_SPECS)
from .catalogue_spatial import BLOCKED_SPATIAL, SPATIAL_SPECS  # noqa: E402

SPECS = (*SPECS, *SPATIAL_SPECS)
BLOCKED.update(BLOCKED_SPATIAL)
from .catalogue_walks3 import WALKS3_SPECS  # noqa: E402

SPECS = (*SPECS, *WALKS3_SPECS)
from .catalogue_crowd import BLOCKED_CROWD, CROWD_SPECS  # noqa: E402

SPECS = (*SPECS, *CROWD_SPECS)
BLOCKED.update(BLOCKED_CROWD)
from .catalogue_markets import MARKETS_SPECS  # noqa: E402

SPECS = (*SPECS, *MARKETS_SPECS)
from .catalogue_evolution import EVOLUTION_SPECS  # noqa: E402

SPECS = (*SPECS, *EVOLUTION_SPECS)
from .catalogue_cooperation import COOPERATION_SPECS  # noqa: E402

SPECS = (*SPECS, *COOPERATION_SPECS)
from .catalogue_intensity import BLOCKED_INTENSITY, INTENSITY_SPECS  # noqa: E402

SPECS = (*SPECS, *INTENSITY_SPECS)
BLOCKED.update(BLOCKED_INTENSITY)
from .catalogue_learning import LEARNING_SPECS  # noqa: E402

SPECS = (*SPECS, *LEARNING_SPECS)
from .catalogue_banking import BANKING_SPECS, BLOCKED_BANKING  # noqa: E402

SPECS = (*SPECS, *BANKING_SPECS)
BLOCKED.update(BLOCKED_BANKING)
from .catalogue_biology2 import BIOLOGY2_SPECS, BLOCKED_BIOLOGY2  # noqa: E402

SPECS = (*SPECS, *BIOLOGY2_SPECS)
BLOCKED.update(BLOCKED_BIOLOGY2)
from .catalogue_growthflow import BLOCKED_GROWTHFLOW, GROWTHFLOW_SPECS  # noqa: E402

SPECS = (*SPECS, *GROWTHFLOW_SPECS)
BLOCKED.update(BLOCKED_GROWTHFLOW)
from .catalogue_finance2 import BLOCKED_FINANCE2, FINANCE2_SPECS  # noqa: E402

SPECS = (*SPECS, *FINANCE2_SPECS)
BLOCKED.update(BLOCKED_FINANCE2)
from .catalogue_grid import BLOCKED_GRID, GRID_SPECS  # noqa: E402

SPECS = (*SPECS, *GRID_SPECS)
BLOCKED.update(BLOCKED_GRID)
from .catalogue_flows2 import BLOCKED_FLOWS2, FLOWS2_SPECS  # noqa: E402

SPECS = (*SPECS, *FLOWS2_SPECS)
BLOCKED.update(BLOCKED_FLOWS2)
from .catalogue_organisations import BLOCKED_ORGANISATIONS, ORGANISATIONS_SPECS  # noqa: E402

SPECS = (*SPECS, *ORGANISATIONS_SPECS)
BLOCKED.update(BLOCKED_ORGANISATIONS)
from .catalogue_fronts import FRONTS_SPECS  # noqa: E402

SPECS = (*SPECS, *FRONTS_SPECS)
from .catalogue_games2 import GAMES2_SPECS  # noqa: E402

SPECS = (*SPECS, *GAMES2_SPECS)
from .catalogue_economy import BLOCKED_ECONOMY, ECONOMY_SPECS  # noqa: E402

SPECS = (*SPECS, *ECONOMY_SPECS)
BLOCKED.update(BLOCKED_ECONOMY)
from .catalogue_points import POINTS_SPECS  # noqa: E402

SPECS = (*SPECS, *POINTS_SPECS)
from .catalogue_points2 import BLOCKED_POINTS2, POINTS2_SPECS  # noqa: E402

SPECS = (*SPECS, *POINTS2_SPECS)
BLOCKED.update(BLOCKED_POINTS2)
from .catalogue_queues import BLOCKED_QUEUES, QUEUES_SPECS  # noqa: E402

SPECS = (*SPECS, *QUEUES_SPECS)
BLOCKED.update(BLOCKED_QUEUES)
from .catalogue_consensus import CONSENSUS_SPECS  # noqa: E402

SPECS = (*SPECS, *CONSENSUS_SPECS)
from .catalogue_boxes import BLOCKED_BOXES, BOXES_SPECS  # noqa: E402

SPECS = (*SPECS, *BOXES_SPECS)
BLOCKED.update(BLOCKED_BOXES)
from .catalogue_cascades3 import BLOCKED_CASCADES3, CASCADES3_SPECS  # noqa: E402

SPECS = (*SPECS, *CASCADES3_SPECS)
BLOCKED.update(BLOCKED_CASCADES3)
from .catalogue_influence import BLOCKED_INFLUENCE, INFLUENCE_SPECS  # noqa: E402

SPECS = (*SPECS, *INFLUENCE_SPECS)
BLOCKED.update(BLOCKED_INFLUENCE)
from .catalogue_bursts import BLOCKED_BURSTS, BURSTS_SPECS  # noqa: E402

SPECS = (*SPECS, *BURSTS_SPECS)
BLOCKED.update(BLOCKED_BURSTS)
from .catalogue_protocols import PROTOCOLS_SPECS  # noqa: E402

SPECS = (*SPECS, *PROTOCOLS_SPECS)
from .catalogue_swarms import BLOCKED_SWARMS, SWARMS_SPECS  # noqa: E402

SPECS = (*SPECS, *SWARMS_SPECS)
BLOCKED.update(BLOCKED_SWARMS)
from .catalogue_markets2 import MARKETS2_SPECS  # noqa: E402

SPECS = (*SPECS, *MARKETS2_SPECS)
from .catalogue_evolution2 import BLOCKED_EVOLUTION2, EVOLUTION2_SPECS  # noqa: E402

SPECS = (*SPECS, *EVOLUTION2_SPECS)
BLOCKED.update(BLOCKED_EVOLUTION2)
from .catalogue_control import BLOCKED_CONTROL, CONTROL_SPECS  # noqa: E402

SPECS = (*SPECS, *CONTROL_SPECS)
BLOCKED.update(BLOCKED_CONTROL)
from .catalogue_culture import BLOCKED_CULTURE, CULTURE_SPECS  # noqa: E402

SPECS = (*SPECS, *CULTURE_SPECS)
BLOCKED.update(BLOCKED_CULTURE)
from .catalogue_circuits import BLOCKED_CIRCUITS, CIRCUITS_SPECS  # noqa: E402

SPECS = (*SPECS, *CIRCUITS_SPECS)
BLOCKED.update(BLOCKED_CIRCUITS)
from .catalogue_navigation import NAVIGATION_SPECS  # noqa: E402

SPECS = (*SPECS, *NAVIGATION_SPECS)
from .catalogue_spatialgames import BLOCKED_SPATIALGAMES, SPATIALGAMES_SPECS  # noqa: E402

SPECS = (*SPECS, *SPATIALGAMES_SPECS)
BLOCKED.update(BLOCKED_SPATIALGAMES)
from .catalogue_ecology import BLOCKED_ECOLOGY, ECOLOGY_SPECS  # noqa: E402

SPECS = (*SPECS, *ECOLOGY_SPECS)
BLOCKED.update(BLOCKED_ECOLOGY)
from .catalogue_ecology2 import BLOCKED_ECOLOGY2, ECOLOGY2_SPECS  # noqa: E402

SPECS = (*SPECS, *ECOLOGY2_SPECS)
BLOCKED.update(BLOCKED_ECOLOGY2)
from .catalogue_streams import BLOCKED_STREAMS, STREAMS_SPECS  # noqa: E402

SPECS = (*SPECS, *STREAMS_SPECS)
BLOCKED.update(BLOCKED_STREAMS)
from .catalogue_criticality import BLOCKED_CRITICALITY, CRITICALITY_SPECS  # noqa: E402

SPECS = (*SPECS, *CRITICALITY_SPECS)
BLOCKED.update(BLOCKED_CRITICALITY)
from .catalogue_markets3 import BLOCKED_MARKETS3, MARKETS3_SPECS  # noqa: E402

SPECS = (*SPECS, *MARKETS3_SPECS)
BLOCKED.update(BLOCKED_MARKETS3)
from .catalogue_insects import BLOCKED_INSECTS, INSECTS_SPECS  # noqa: E402

SPECS = (*SPECS, *INSECTS_SPECS)
BLOCKED.update(BLOCKED_INSECTS)
from .catalogue_wireless import WIRELESS_SPECS  # noqa: E402

SPECS = (*SPECS, *WIRELESS_SPECS)
from .catalogue_neurons2 import NEURONS2_SPECS  # noqa: E402

SPECS = (*SPECS, *NEURONS2_SPECS)
from .catalogue_spins import BLOCKED_SPINS, SPINS_SPECS  # noqa: E402

SPECS = (*SPECS, *SPINS_SPECS)
BLOCKED.update(BLOCKED_SPINS)
from .catalogue_automata import AUTOMATA_SPECS, BLOCKED_AUTOMATA  # noqa: E402

SPECS = (*SPECS, *AUTOMATA_SPECS)
BLOCKED.update(BLOCKED_AUTOMATA)
from .catalogue_foodwebs import BLOCKED_FOODWEBS, FOODWEBS_SPECS  # noqa: E402

SPECS = (*SPECS, *FOODWEBS_SPECS)
BLOCKED.update(BLOCKED_FOODWEBS)
from .catalogue_roadflow import BLOCKED_ROADFLOW, ROADFLOW_SPECS  # noqa: E402

SPECS = (*SPECS, *ROADFLOW_SPECS)
BLOCKED.update(BLOCKED_ROADFLOW)
from .catalogue_chains import BLOCKED_CHAINS, CHAINS_SPECS  # noqa: E402

SPECS = (*SPECS, *CHAINS_SPECS)
BLOCKED.update(BLOCKED_CHAINS)
from .catalogue_oscillators3 import BLOCKED_OSCILLATORS3, OSCILLATORS3_SPECS  # noqa: E402

SPECS = (*SPECS, *OSCILLATORS3_SPECS)
BLOCKED.update(BLOCKED_OSCILLATORS3)
from .catalogue_spins2 import BLOCKED_SPINS2, SPINS2_SPECS  # noqa: E402

SPECS = (*SPECS, *SPINS2_SPECS)
BLOCKED.update(BLOCKED_SPINS2)
from .catalogue_media import BLOCKED_MEDIA  # noqa: E402

BLOCKED.update(BLOCKED_MEDIA)
from .catalogue_economy2 import BLOCKED_ECONOMY2  # noqa: E402

BLOCKED.update(BLOCKED_ECONOMY2)
from .catalogue_neural import BLOCKED_NEURAL, NEURAL_SPECS  # noqa: E402

SPECS = (*SPECS, *NEURAL_SPECS)
BLOCKED.update(BLOCKED_NEURAL)
from .catalogue_swarms2 import BLOCKED_SWARMS2  # noqa: E402

BLOCKED.update(BLOCKED_SWARMS2)
from .catalogue_lattices import BLOCKED_LATTICES, LATTICES_SPECS  # noqa: E402

SPECS = (*SPECS, *LATTICES_SPECS)
BLOCKED.update(BLOCKED_LATTICES)
from .catalogue_transport2 import BLOCKED_TRANSPORT2, TRANSPORT2_SPECS  # noqa: E402

SPECS = (*SPECS, *TRANSPORT2_SPECS)
BLOCKED.update(BLOCKED_TRANSPORT2)
from .catalogue_rumours import BLOCKED_RUMOURS, RUMOURS_SPECS  # noqa: E402

SPECS = (*SPECS, *RUMOURS_SPECS)
BLOCKED.update(BLOCKED_RUMOURS)
from .catalogue_aggregates import AGGREGATES_SPECS, BLOCKED_AGGREGATES  # noqa: E402

SPECS = (*SPECS, *AGGREGATES_SPECS)
BLOCKED.update(BLOCKED_AGGREGATES)
from .catalogue_supply import BLOCKED_SUPPLY, SUPPLY_SPECS  # noqa: E402

SPECS = (*SPECS, *SUPPLY_SPECS)
BLOCKED.update(BLOCKED_SUPPLY)
from .catalogue_persuasion import BLOCKED_PERSUASION  # noqa: E402

BLOCKED.update(BLOCKED_PERSUASION)
from .catalogue_routing import BLOCKED_ROUTING  # noqa: E402

BLOCKED.update(BLOCKED_ROUTING)
from .catalogue_mechanics import BLOCKED_MECHANICS, MECHANICS_SPECS  # noqa: E402

SPECS = (*SPECS, *MECHANICS_SPECS)
BLOCKED.update(BLOCKED_MECHANICS)
from .catalogue_partners import BLOCKED_PARTNERS  # noqa: E402

BLOCKED.update(BLOCKED_PARTNERS)
from .catalogue_agents import BLOCKED_AGENTS  # noqa: E402

BLOCKED.update(BLOCKED_AGENTS)
from .catalogue_b01 import BLOCKED_B01  # noqa: E402

BLOCKED.update(BLOCKED_B01)
from .catalogue_b02 import BLOCKED_B02  # noqa: E402

BLOCKED.update(BLOCKED_B02)

from .catalogue_b04 import BLOCKED_B04  # noqa: E402

BLOCKED.update(BLOCKED_B04)
from .catalogue_memorywalk import MEMORYWALK_SPECS  # noqa: E402

SPECS = (*SPECS, *MEMORYWALK_SPECS)
from .catalogue_chase import CHASE_SPECS  # noqa: E402

SPECS = (*SPECS, *CHASE_SPECS)
from .catalogue_imitation_limited import IMITATION_LIMITED_SPECS  # noqa: E402

SPECS = (*SPECS, *IMITATION_LIMITED_SPECS)
from .catalogue_balance import BALANCE_SPECS  # noqa: E402

SPECS = (*SPECS, *BALANCE_SPECS)
from .catalogue_gossip import GOSSIP_SPECS  # noqa: E402

SPECS = (*SPECS, *GOSSIP_SPECS)
from .catalogue_synergy import SYNERGY_SPECS  # noqa: E402

SPECS = (*SPECS, *SYNERGY_SPECS)
from .catalogue_enforcement import ENFORCEMENT_SPECS  # noqa: E402

SPECS = (*SPECS, *ENFORCEMENT_SPECS)
from .catalogue_multilevel import MULTILEVEL_SPECS  # noqa: E402

SPECS = (*SPECS, *MULTILEVEL_SPECS)
from .catalogue_herding import HERDING_SPECS  # noqa: E402

SPECS = (*SPECS, *HERDING_SPECS)

from .catalogue_coherent import COHERENT_SPECS  # noqa: E402

SPECS = (*SPECS, *COHERENT_SPECS)

from .catalogue_spinmarket import SPIN_MARKET_SPECS  # noqa: E402

SPECS = (*SPECS, *SPIN_MARKET_SPECS)

from .catalogue_backgammon import BACKGAMMON_SPECS  # noqa: E402

SPECS = (*SPECS, *BACKGAMMON_SPECS)

from .catalogue_ageing import AGEING_SPECS  # noqa: E402

SPECS = (*SPECS, *AGEING_SPECS)

from .catalogue_operator import OPERATOR_SPECS  # noqa: E402

SPECS = (*SPECS, *OPERATOR_SPECS)

from .catalogue_triadic import TRIADIC_SPECS  # noqa: E402

SPECS = (*SPECS, *TRIADIC_SPECS)

from .catalogue_schumpeter import SCHUMPETER_SPECS  # noqa: E402

SPECS = (*SPECS, *SCHUMPETER_SPECS)

from .catalogue_dragonking import DRAGON_KING_SPECS  # noqa: E402

SPECS = (*SPECS, *DRAGON_KING_SPECS)

from .catalogue_vegetation import VEGETATION_SPECS  # noqa: E402

SPECS = (*SPECS, *VEGETATION_SPECS)

from .catalogue_tokenring import TOKEN_RING_SPECS  # noqa: E402

SPECS = (*SPECS, *TOKEN_RING_SPECS)

from .catalogue_diffusing import DIFFUSING_SPECS  # noqa: E402

SPECS = (*SPECS, *DIFFUSING_SPECS)

from .catalogue_searchwalk import SEARCH_WALK_SPECS  # noqa: E402

SPECS = (*SPECS, *SEARCH_WALK_SPECS)

from .catalogue_matching import MATCHING_SPECS  # noqa: E402

SPECS = (*SPECS, *MATCHING_SPECS)

from .catalogue_directed_diffusion import DIRECTED_DIFFUSION_SPECS  # noqa: E402

SPECS = (*SPECS, *DIRECTED_DIFFUSION_SPECS)

from .catalogue_majority import MAJORITY_SPECS  # noqa: E402

SPECS = (*SPECS, *MAJORITY_SPECS)

from .catalogue_broadcast import BROADCAST_SPECS  # noqa: E402

SPECS = (*SPECS, *BROADCAST_SPECS)

from .catalogue_peer_sampling import PEER_SAMPLING_SPECS  # noqa: E402

SPECS = (*SPECS, *PEER_SAMPLING_SPECS)

from .catalogue_resilient import RESILIENT_SPECS  # noqa: E402

SPECS = (*SPECS, *RESILIENT_SPECS)

from .catalogue_colour_refinement import COLOUR_REFINEMENT_SPECS  # noqa: E402

SPECS = (*SPECS, *COLOUR_REFINEMENT_SPECS)

from .catalogue_spanning_tree import SPANNING_TREE_SPECS  # noqa: E402

SPECS = (*SPECS, *SPANNING_TREE_SPECS)

from .catalogue_chang_roberts import CHANG_ROBERTS_SPECS  # noqa: E402

SPECS = (*SPECS, *CHANG_ROBERTS_SPECS)

from .catalogue_lamport import LAMPORT_SPECS  # noqa: E402

SPECS = (*SPECS, *LAMPORT_SPECS)

from .catalogue_snapshot import SNAPSHOT_SPECS  # noqa: E402

SPECS = (*SPECS, *SNAPSHOT_SPECS)

from .catalogue_luby import LUBY_SPECS  # noqa: E402

SPECS = (*SPECS, *LUBY_SPECS)

from .catalogue_link_reversal import LINK_REVERSAL_SPECS  # noqa: E402

SPECS = (*SPECS, *LINK_REVERSAL_SPECS)

from .catalogue_quantum_repeater import QUANTUM_REPEATER_SPECS  # noqa: E402

SPECS = (*SPECS, *QUANTUM_REPEATER_SPECS)

from .catalogue_burning import GRAPH_BURNING_SPECS  # noqa: E402

SPECS = (*SPECS, *GRAPH_BURNING_SPECS)

from .catalogue_argumentation import ARGUMENTATION_SPECS  # noqa: E402

SPECS = (*SPECS, *ARGUMENTATION_SPECS)

from .catalogue_arc_consistency import ARC_CONSISTENCY_SPECS  # noqa: E402

SPECS = (*SPECS, *ARC_CONSISTENCY_SPECS)

from .catalogue_take_grant import TAKE_GRANT_SPECS  # noqa: E402

SPECS = (*SPECS, *TAKE_GRANT_SPECS)

from .catalogue_furfine import FURFINE_SPECS  # noqa: E402

SPECS = (*SPECS, *FURFINE_SPECS)

from .catalogue_stop_loss import STOP_LOSS_SPECS  # noqa: E402

SPECS = (*SPECS, *STOP_LOSS_SPECS)

from .catalogue_bubbles import BUBBLE_SPECS  # noqa: E402

SPECS = (*SPECS, *BUBBLE_SPECS)

from .catalogue_tiles import TILE_SPECS  # noqa: E402

SPECS = (*SPECS, *TILE_SPECS)

from .catalogue_selfish import SELFISH_SPECS  # noqa: E402

SPECS = (*SPECS, *SELFISH_SPECS)

from .catalogue_hits import HITS_SPECS  # noqa: E402

SPECS = (*SPECS, *HITS_SPECS)

from .catalogue_power_control import POWER_CONTROL_SPECS  # noqa: E402

SPECS = (*SPECS, *POWER_CONTROL_SPECS)

from .catalogue_second_order import SECOND_ORDER_SPECS  # noqa: E402

SPECS = (*SPECS, *SECOND_ORDER_SPECS)

from .catalogue_value_iteration import VALUE_ITERATION_SPECS  # noqa: E402

SPECS = (*SPECS, *VALUE_ITERATION_SPECS)

from .catalogue_qsw import QSW_SPECS  # noqa: E402

SPECS = (*SPECS, *QSW_SPECS)

from .catalogue_ou_network import OU_NETWORK_SPECS  # noqa: E402

SPECS = (*SPECS, *OU_NETWORK_SPECS)

from .catalogue_trust_distrust import TRUST_DISTRUST_SPECS  # noqa: E402

SPECS = (*SPECS, *TRUST_DISTRUST_SPECS)

from .catalogue_market_scoring import MARKET_SCORING_SPECS  # noqa: E402

SPECS = (*SPECS, *MARKET_SCORING_SPECS)

from .catalogue_propagator import PROPAGATOR_SPECS  # noqa: E402

SPECS = (*SPECS, *PROPAGATOR_SPECS)

from .catalogue_giuh import GIUH_SPECS  # noqa: E402

SPECS = (*SPECS, *GIUH_SPECS)

from .catalogue_momentum import MOMENTUM_SPECS  # noqa: E402

SPECS = (*SPECS, *MOMENTUM_SPECS)

from .catalogue_backprop import BACKPROP_SPECS  # noqa: E402

SPECS = (*SPECS, *BACKPROP_SPECS)

from .catalogue_b05 import BLOCKED_B05  # noqa: E402

BLOCKED.update(BLOCKED_B05)

from .catalogue_onoff import ONOFF_SPECS  # noqa: E402

SPECS = (*SPECS, *ONOFF_SPECS)

from .catalogue_b06 import BLOCKED_B06  # noqa: E402

BLOCKED.update(BLOCKED_B06)

from .catalogue_viral import VIRAL_SPECS  # noqa: E402

SPECS = (*SPECS, *VIRAL_SPECS)

from .catalogue_memory import MEMORY_SPECS  # noqa: E402

SPECS = (*SPECS, *MEMORY_SPECS)

from .catalogue_adaptive import ADAPTIVE_SPECS  # noqa: E402

SPECS = (*SPECS, *ADAPTIVE_SPECS)

from .catalogue_chemotaxis import CHEMOTAXIS_SPECS  # noqa: E402

SPECS = (*SPECS, *CHEMOTAXIS_SPECS)

from .catalogue_crossdiff import CROSSDIFF_SPECS  # noqa: E402

SPECS = (*SPECS, *CROSSDIFF_SPECS)

from .catalogue_b07 import BLOCKED_B07  # noqa: E402

BLOCKED.update(BLOCKED_B07)

from .catalogue_b08 import BLOCKED_B08  # noqa: E402

BLOCKED.update(BLOCKED_B08)

from .catalogue_b09 import BLOCKED_B09  # noqa: E402

BLOCKED.update(BLOCKED_B09)

from .catalogue_b10 import BLOCKED_B10  # noqa: E402

BLOCKED.update(BLOCKED_B10)

from .catalogue_b11 import BLOCKED_B11  # noqa: E402

BLOCKED.update(BLOCKED_B11)

from .catalogue_b12 import BLOCKED_B12  # noqa: E402

BLOCKED.update(BLOCKED_B12)

from .catalogue_b13 import BLOCKED_B13  # noqa: E402

BLOCKED.update(BLOCKED_B13)

from .catalogue_b14 import BLOCKED_B14  # noqa: E402

BLOCKED.update(BLOCKED_B14)

from .catalogue_b16 import BLOCKED_B16  # noqa: E402

BLOCKED.update(BLOCKED_B16)

from .catalogue_hitchhiking import HITCHHIKING_SPECS  # noqa: E402

SPECS = (*SPECS, *HITCHHIKING_SPECS)

from .catalogue_coverage import COVERAGE_SPECS  # noqa: E402

SPECS = (*SPECS, *COVERAGE_SPECS)

from .catalogue_assimilation import ASSIMILATION_SPECS  # noqa: E402

SPECS = (*SPECS, *ASSIMILATION_SPECS)

from .catalogue_hipster import HIPSTER_SPECS  # noqa: E402

SPECS = (*SPECS, *HIPSTER_SPECS)

from .catalogue_adaptosc import ADAPTOSC_SPECS  # noqa: E402

SPECS = (*SPECS, *ADAPTOSC_SPECS)

from .catalogue_inertialspin import INERTIALSPIN_SPECS  # noqa: E402

SPECS = (*SPECS, *INERTIALSPIN_SPECS)

from .catalogue_adaptivedyn import ADAPTIVEDYN_SPECS  # noqa: E402

SPECS = (*SPECS, *ADAPTIVEDYN_SPECS)

from .catalogue_stefan import STEFAN_SPECS  # noqa: E402

SPECS = (*SPECS, *STEFAN_SPECS)

from .catalogue_lca import LCA_SPECS  # noqa: E402

SPECS = (*SPECS, *LCA_SPECS)

from .catalogue_stdp import STDP_SPECS  # noqa: E402

SPECS = (*SPECS, *STDP_SPECS)

from .catalogue_quorum import QUORUM_SPECS  # noqa: E402

SPECS = (*SPECS, *QUORUM_SPECS)

from .catalogue_som import SOM_SPECS  # noqa: E402

SPECS = (*SPECS, *SOM_SPECS)

from .catalogue_dynsyn import DYNSYN_SPECS  # noqa: E402

SPECS = (*SPECS, *DYNSYN_SPECS)

from .catalogue_predcode import PREDCODE_SPECS  # noqa: E402

SPECS = (*SPECS, *PREDCODE_SPECS)

from .catalogue_proofread import PROOFREAD_SPECS  # noqa: E402

SPECS = (*SPECS, *PROOFREAD_SPECS)

from .catalogue_auxin import AUXIN_SPECS  # noqa: E402

SPECS = (*SPECS, *AUXIN_SPECS)

from .catalogue_idiotypic import IDIOTYPIC_SPECS  # noqa: E402

SPECS = (*SPECS, *IDIOTYPIC_SPECS)

from .catalogue_pcp import PCP_SPECS  # noqa: E402

SPECS = (*SPECS, *PCP_SPECS)

from .catalogue_budworm import BUDWORM_SPECS  # noqa: E402

SPECS = (*SPECS, *BUDWORM_SPECS)

from .catalogue_collapse import COLLAPSE_SPECS  # noqa: E402

SPECS = (*SPECS, *COLLAPSE_SPECS)

from .catalogue_daisyworld import DAISY_SPECS  # noqa: E402

SPECS = (*SPECS, *DAISY_SPECS)

from .catalogue_bittorrent import BITTORRENT_SPECS  # noqa: E402

SPECS = (*SPECS, *BITTORRENT_SPECS)

from .catalogue_shells import SHELL_SPECS  # noqa: E402

SPECS = (*SPECS, *SHELL_SPECS)

from .catalogue_ponzi import PONZI_SPECS  # noqa: E402

SPECS = (*SPECS, *PONZI_SPECS)

from .catalogue_seismicity import SEISMICITY_SPECS  # noqa: E402

SPECS = (*SPECS, *SEISMICITY_SPECS)

from .catalogue_nca import NCA_SPECS  # noqa: E402

SPECS = (*SPECS, *NCA_SPECS)

from .catalogue_metapopulation import METAPOPULATION_SPECS  # noqa: E402

SPECS = (*SPECS, *METAPOPULATION_SPECS)

from .catalogue_core_periphery import CORE_PERIPHERY_SPECS  # noqa: E402

SPECS = (*SPECS, *CORE_PERIPHERY_SPECS)

from .catalogue_credit_cycles import CREDIT_CYCLES_SPECS  # noqa: E402

SPECS = (*SPECS, *CREDIT_CYCLES_SPECS)

from .catalogue_traffic_gkt import TRAFFIC_GKT_SPECS  # noqa: E402

SPECS = (*SPECS, *TRAFFIC_GKT_SPECS)

from .catalogue_otc import OTC_SPECS  # noqa: E402

SPECS = (*SPECS, *OTC_SPECS)

from .catalogue_hedging import HEDGING_SPECS  # noqa: E402

SPECS = (*SPECS, *HEDGING_SPECS)

from .catalogue_llob import LLOB_SPECS  # noqa: E402

SPECS = (*SPECS, *LLOB_SPECS)

from .catalogue_radiation import RADIATION_SPECS  # noqa: E402

SPECS = (*SPECS, *RADIATION_SPECS)

from .catalogue_cliques import CLIQUE_SPECS  # noqa: E402

SPECS = (*SPECS, *CLIQUE_SPECS)

from .catalogue_jigsaw import JIGSAW_SPECS  # noqa: E402

SPECS = (*SPECS, *JIGSAW_SPECS)

from .catalogue_observability import OBSERVABILITY_SPECS  # noqa: E402

SPECS = (*SPECS, *OBSERVABILITY_SPECS)

from .catalogue_spp import SPP_SPECS  # noqa: E402

SPECS = (*SPECS, *SPP_SPECS)

from .catalogue_coloravoid import COLOR_AVOIDING_SPECS  # noqa: E402

SPECS = (*SPECS, *COLOR_AVOIDING_SPECS)

from .catalogue_selfhealing import SELF_HEALING_SPECS  # noqa: E402

SPECS = (*SPECS, *SELF_HEALING_SPECS)

from .catalogue_entanglement import ENTANGLEMENT_SPECS  # noqa: E402

SPECS = (*SPECS, *ENTANGLEMENT_SPECS)

from .catalogue_adsorption import ADSORPTION_SPECS  # noqa: E402

SPECS = (*SPECS, *ADSORPTION_SPECS)

from .catalogue_liquid import LIQUID_SPECS  # noqa: E402

SPECS = (*SPECS, *LIQUID_SPECS)

from .catalogue_ghs import GHS_SPECS  # noqa: E402

SPECS = (*SPECS, *GHS_SPECS)

from .catalogue_coulomb import COULOMB_SPECS  # noqa: E402

SPECS = (*SPECS, *COULOMB_SPECS)

from .catalogue_elastoplastic import ELASTOPLASTIC_SPECS  # noqa: E402

SPECS = (*SPECS, *ELASTOPLASTIC_SPECS)

from .catalogue_colliding import COLLIDING_SPECS  # noqa: E402

SPECS = (*SPECS, *COLLIDING_SPECS)

from .catalogue_urn import URN_SPECS  # noqa: E402

SPECS = (*SPECS, *URN_SPECS)

from .catalogue_election import ELECTION_SPECS  # noqa: E402

SPECS = (*SPECS, *ELECTION_SPECS)

from .catalogue_skill import SKILL_SPECS  # noqa: E402

SPECS = (*SPECS, *SKILL_SPECS)

from .catalogue_threads import THREAD_SPECS  # noqa: E402

SPECS = (*SPECS, *THREAD_SPECS)

from .catalogue_recruitment import RECRUITMENT_SPECS  # noqa: E402

SPECS = (*SPECS, *RECRUITMENT_SPECS)

from .catalogue_meme import MEME_SPECS  # noqa: E402

SPECS = (*SPECS, *MEME_SPECS)

from .catalogue_wave import WAVE_SPECS  # noqa: E402

SPECS = (*SPECS, *WAVE_SPECS)

from .catalogue_hughes import HUGHES_SPECS  # noqa: E402

SPECS = (*SPECS, *HUGHES_SPECS)

from .catalogue_graph_mfg import GRAPH_MFG_SPECS  # noqa: E402

SPECS = (*SPECS, *GRAPH_MFG_SPECS)

from .catalogue_vertex import VERTEX_SPECS  # noqa: E402

SPECS = (*SPECS, *VERTEX_SPECS)

from .catalogue_push_relabel import PUSH_RELABEL_SPECS  # noqa: E402

SPECS = (*SPECS, *PUSH_RELABEL_SPECS)

from .catalogue_pebbling import PEBBLING_SPECS  # noqa: E402

SPECS = (*SPECS, *PEBBLING_SPECS)

from .catalogue_bargaining import BARGAINING_SPECS  # noqa: E402

SPECS = (*SPECS, *BARGAINING_SPECS)

from .catalogue_doom_loop import DOOM_LOOP_SPECS  # noqa: E402

SPECS = (*SPECS, *DOOM_LOOP_SPECS)

from .catalogue_cache_network import CACHE_NETWORK_SPECS  # noqa: E402

SPECS = (*SPECS, *CACHE_NETWORK_SPECS)

from .catalogue_risk_sharing import RISK_SHARING_SPECS  # noqa: E402

SPECS = (*SPECS, *RISK_SHARING_SPECS)

from .catalogue_ssr import SSR_SPECS  # noqa: E402

SPECS = (*SPECS, *SSR_SPECS)

from .catalogue_arw import ARW_SPECS  # noqa: E402

SPECS = (*SPECS, *ARW_SPECS)

from .catalogue_container import CONTAINER_SPECS  # noqa: E402

SPECS = (*SPECS, *CONTAINER_SPECS)

from .catalogue_intermittent import INTERMITTENT_SPECS  # noqa: E402

SPECS = (*SPECS, *INTERMITTENT_SPECS)

from .catalogue_fashion import FASHION_SPECS  # noqa: E402

SPECS = (*SPECS, *FASHION_SPECS)

from .catalogue_model_collapse import MODEL_COLLAPSE_SPECS  # noqa: E402

SPECS = (*SPECS, *MODEL_COLLAPSE_SPECS)

from .catalogue_exploration import EXPLORATION_SPECS  # noqa: E402

SPECS = (*SPECS, *EXPLORATION_SPECS)

from .catalogue_polarization import POLARIZATION_SPECS  # noqa: E402

SPECS = (*SPECS, *POLARIZATION_SPECS)

from .catalogue_garbage_can import GARBAGE_CAN_SPECS  # noqa: E402

SPECS = (*SPECS, *GARBAGE_CAN_SPECS)

from .catalogue_mips import MIPS_SPECS  # noqa: E402

SPECS = (*SPECS, *MIPS_SPECS)

from .catalogue_recommender import RECOMMENDER_SPECS  # noqa: E402

SPECS = (*SPECS, *RECOMMENDER_SPECS)

from .catalogue_technology import TECHNOLOGY_SPECS  # noqa: E402

SPECS = (*SPECS, *TECHNOLOGY_SPECS)

from .catalogue_work_stealing import WORK_STEALING_SPECS  # noqa: E402

SPECS = (*SPECS, *WORK_STEALING_SPECS)

from .catalogue_dtn import DTN_SPECS  # noqa: E402

SPECS = (*SPECS, *DTN_SPECS)

from .catalogue_bucket_brigade import BUCKET_BRIGADE_SPECS  # noqa: E402

SPECS = (*SPECS, *BUCKET_BRIGADE_SPECS)

from .catalogue_retry_storm import RETRY_STORM_SPECS  # noqa: E402

SPECS = (*SPECS, *RETRY_STORM_SPECS)

from .catalogue_knowledge_hierarchy import KNOWLEDGE_HIERARCHY_SPECS  # noqa: E402

SPECS = (*SPECS, *KNOWLEDGE_HIERARCHY_SPECS)

from .catalogue_blocking_network import BLOCKING_NETWORK_SPECS  # noqa: E402

SPECS = (*SPECS, *BLOCKING_NETWORK_SPECS)

from .catalogue_deflection_routing import DEFLECTION_ROUTING_SPECS  # noqa: E402

SPECS = (*SPECS, *DEFLECTION_ROUTING_SPECS)

from .catalogue_b17 import BLOCKED_B17  # noqa: E402

BLOCKED.update(BLOCKED_B17)

from .catalogue_frog import FROG_SPECS  # noqa: E402

SPECS = (*SPECS, *FROG_SPECS)

from .catalogue_inclusion import INCLUSION_SPECS  # noqa: E402

SPECS = (*SPECS, *INCLUSION_SPECS)
