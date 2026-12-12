"""Model specifications implemented so far.

Each spec states where it was implemented from and how much of that source was
read.  Parameter names follow the registry's Key parameters column;
``source_symbol`` records the symbol used in the source when it differs.
"""

from __future__ import annotations

from ..spec import (
    ActivationRule,
    BranchingRule,
    CompartmentalRule,
    Contact,
    LinearRule,
    LoadRule,
    ModelSpec,
    OdeRule,
    ParamSpec,
    PointProcessRule,
    QueueRule,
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

SPECS: tuple[ModelSpec, ...] = (
    SI, SIS, SIR, SIRS, SEIR, SEIRS,
    INDEPENDENT_CASCADE, LINEAR_THRESHOLD, WATTS,
    RANDOM_WALK, RANDOM_WALK_RESTART, LAPLACIAN_DIFFUSION, FRIEDKIN_JOHNSEN,
    BASS, HAWKESN, GALTON_WATSON, MOTTER_LAI,
    SITE_PERCOLATION, BOND_PERCOLATION, K_CORE, INTERDEPENDENT,
    SUPERMARKET, PRIORITY_LIST,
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
    "PM-038": "Jackson queueing network: source (Jackson 1957, Operations Research 5(4), 518) is behind "
              "a paywall (HTTP 403 at pubsonline.informs.org) and OpenAlex lists no open copy; "
              "no substitute approved.",
}
