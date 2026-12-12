"""Model specifications implemented so far.

Each spec states where it was implemented from and how much of that source was
read.  Parameter names follow the registry's Key parameters column;
``source_symbol`` records the symbol used in the source when it differs.
"""

from __future__ import annotations

from ..spec import (
    ActivationRule,
    AssignmentRule,
    BranchingRule,
    CompartmentalRule,
    Contact,
    LinearRule,
    LoadRule,
    ModelSpec,
    NetworkSolveRule,
    OdeRule,
    ParamSpec,
    PointProcessRule,
    SourceRef,
    Spontaneous,
    StructuralRule,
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
              "plain Hawkes process (PM-094) is a separate, blocked row.",
    ),
    analytic=("hawkesn_pure_birth_mean",),
    verification=(
        "tests/verification/test_e5.py::test_hawkesn_time_rescaling",
        "tests/verification/test_e5.py::test_hawkesn_pure_birth_mean",
        "tests/verification/test_e5.py::test_hawkesn_large_population_branching",
        "tests/verification/test_e5.py::test_hawkesn_matches_discretised_simulation",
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

SPECS: tuple[ModelSpec, ...] = (
    SI, SIS, SIR, SIRS, SEIR, SEIRS,
    INDEPENDENT_CASCADE, LINEAR_THRESHOLD, WATTS,
    RANDOM_WALK, RANDOM_WALK_RESTART, LAPLACIAN_DIFFUSION, FRIEDKIN_JOHNSEN,
    BASS, HAWKESN, GALTON_WATSON, MOTTER_LAI,
    SITE_PERCOLATION, BOND_PERCOLATION, K_CORE, INTERDEPENDENT,
    DC_POWER_FLOW, RANDOM_FUSE, AUCTION,
)

#: Registry rows that were attempted and could not be implemented, with the reason.
BLOCKED: dict[str, str] = {
    "PM-045": "Voter: source (Holley & Liggett 1975) could not be retrieved; no substitute approved.",
    "PM-046": "DeGroot: source (DeGroot 1974) could not be retrieved; no substitute approved.",
    "PM-094": "Hawkes process: source (Hawkes 1971, Biometrika) is behind a paywall (HTTP 403); "
              "no substitute approved. Candidate: Laub, Taimre, Pollett, arXiv:1507.02822.",
    "PM-058": "Kuramoto: source (Acebrón et al., Rev. Mod. Phys. 2005) is behind a paywall and four "
              "open copies refused the request; no substitute approved. "
              "Candidate: Rodrigues, Peron, Ji, Kurths, arXiv:1511.07139.",
}
