"""Specs of the general threshold model (PM-017) and the triggering model
(PM-018), both on engine E2, and the reason why a third model of the same
work package, the competitive independent cascade (PM-023), is not
implemented.

Kept in a module of its own; :mod:`unde.models.catalogue` lists them with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SetActivationRule, SourceRef

_GT = "tests/verification/test_e2_general_threshold.py::"
_TR = "tests/verification/test_e2_triggering.py::"

_REGISTRY = "https://doi.org/10.1145/956750.956769"
_PAPER = ("Kempe, Kleinberg, Tardos, 'Maximizing the Spread of Influence through a Social "
          "Network', Proc. 9th ACM SIGKDD International Conference on Knowledge Discovery and "
          "Data Mining (KDD 2003); the authors' copy of the conference paper on Jon Kleinberg's "
          "page at Cornell (10 pages, with the ACM notice 'SIGKDD '03 Washington, DC, USA')")
_URL = "https://www.cs.cornell.edu/home/kleinber/kdd03-inf.pdf"
_READ = ("Read in full from the text of the PDF: Secs. 1 to 6, the figure captions and the "
         "reference list. The publisher's copy (ACM) was not requested; OpenAlex lists it as "
         "closed. ")
_NOT_ATTEMPTED = ("Not attempted: the experiments of Sec. 3 (Figs. 1 to 4: active set sizes of the "
                  "greedy algorithm and three heuristics on a co-authorship network of 10,748 "
                  "nodes built from the arXiv high-energy physics theory section, for example "
                  "'about 2415 activated nodes' in Fig. 4). The network is not given in the paper "
                  "and no data are added to the repository; no test asserts these numbers.")

_WEIGHTS = ParamSpec(
    name="weights", symbol="", kind="choice", choices=("inverse-in-degree", "uniform", "edge-weights"),
    meaning="where the value of a link u → v comes from: inverse-in-degree gives every link into v "
            "the value 1/(number of links into v); uniform gives every link the value p; "
            "edge-weights reads each link's value from its weight (between 0 and 1)",
    default="inverse-in-degree", default_origin="source",
    default_reason="Sec. 3: in the linear threshold experiments the edge (u, v) has weight "
                   "c_{u,v}/d_v, and in the 'weighted cascade' 'each edge from node u to v is "
                   "assigned probability 1/d_v'; on a simple graph both are 1/d_v")
_P = ParamSpec(
    name="p", symbol="p", source_symbol="p", lower=0.0, upper=1.0,
    meaning="value of every link when weights is 'uniform' (not used otherwise)",
    default=0.1, default_origin="source",
    default_reason="Sec. 3: 'we assigned a uniform probability of p to each edge of the graph, "
                   "choosing p to be 1% and 10% in separate trials'; the larger value is used here")


def _level(used_by: str) -> ParamSpec:
    return ParamSpec(
        name="level", symbol="p_v", source_symbol="p_v", kind="scalar-or-node-vector",
        lower=0.0, upper=1.0,
        meaning=f"the probability p_v of {used_by} (not used otherwise); one number for all nodes "
                "or one per node",
        default=0.5, default_origin="chosen",
        default_reason="the source gives the Only-Listen-Once parameter p_v no value; 0.5 keeps "
                       "the outcome random, and 1 gives the fixed rule 'active as soon as one "
                       "neighbour is' of the proofs of Theorems 2.4 and 4.1")


GENERAL_THRESHOLD = ModelSpec(
    id="PM-017", name="General Threshold (General Cascade)", engine="E2",
    summary="Every node draws a random threshold once and switches on, for good, when a function "
            "of the set of its active neighbours reaches it. The function can be any that never "
            "falls when more neighbours are active; summing link weights gives the Linear "
            "Threshold Model, and other choices give the Independent Cascade Model, rules that "
            "need all neighbours, or rules that count them.",
    rule=SetActivationRule(form="threshold-function", function="threshold_function",
                           weights="weights", probability="p", level="level", levels="levels"),
    params=(
        ParamSpec(name="threshold_function", symbol="f_v", source_symbol="f_v", kind="choice",
                  choices=("linear", "independent", "any-neighbour", "all-neighbours", "by-count"),
                  meaning="the function f_v of the set S of active in-neighbours: linear, the sum "
                          "of the link values of S; independent, 1 − the product of (1 − link "
                          "value) over S; any-neighbour, the node's level as soon as S is not "
                          "empty; all-neighbours, 1 once every in-neighbour is active and 0 "
                          "before; by-count, the entry of the table 'levels' for the size of S",
                  default="linear", default_origin="chosen",
                  default_reason="the source gives the general model no default function; the "
                                 "linear one is the special case it names when it defines the "
                                 "model (Sec. 4: 'the Linear Threshold Model is the special case "
                                 "in which each threshold function has the form f_v(S) = sum of "
                                 "b_{v,u}')"),
        _WEIGHTS, _P,
        _level("the function 'any-neighbour'"),
        ParamSpec(name="levels", symbol="", kind="vector", lower=0.0, upper=1.0,
                  meaning="table of the function 'by-count' (not used otherwise): entry k "
                          "(counting from 0) is f_v when k in-neighbours are active, the last "
                          "entry for any larger number; it must start with 0 and never decrease",
                  default=(0.0, 0.0, 1.0), default_origin="chosen",
                  default_reason="the source allows any monotone function and gives no table; "
                                 "(0, 0, 1) means that one active neighbour is never enough and "
                                 "two always are, the smallest table that is not submodular "
                                 "(the kind of instance behind Theorem 4.1)"),
    ),
    source=SourceRef(
        registry_source=_REGISTRY, implemented_from=_PAPER, url=_URL, read="full",
        locations="Sec. 1: the Linear Threshold and Independent Cascade Models, the progressive "
                  "process in discrete steps; Sec. 2: Theorem 2.4 (the Set Cover instance); "
                  "Sec. 3: the weights of the experiments; Sec. 4: 'A general threshold model' "
                  "(f_v monotone with f_v(∅) = 0, θ_v uniform on [0, 1], v active in step t if "
                  "f_v(S) ≥ θ_v for the set S active in step t − 1), 'A general cascade model' "
                  "and the two conversions, p_v(u, S) = (f_v(S ∪ {u}) − f_v(S)) / (1 − f_v(S)) "
                  "and f_v(S) = 1 − ∏(1 − p_v(u_i, S_{i−1})), Theorem 4.1, the Only-Listen-Once "
                  "Model, Conjecture 4.3",
        notes=_READ +
              "What is implemented: the threshold form of Sec. 4, literally (one threshold per "
              "node, drawn once; synchronous steps). The general cascade form is the same "
              "process (the source gives the conversion) and is used for the exact calculation "
              "in the tests, general_threshold_distribution. "
              "The source lets f_v be any monotone function of the set of active neighbours; a "
              "catalogue model needs named functions. The five offered are the ones the source "
              "writes down or uses, plus one table: linear (Sec. 4, the Linear Threshold Model); "
              "independent (the threshold form of the Independent Cascade Model by the second "
              "conversion with constant p_{u,v}); any-neighbour (the Only-Listen-Once Model in "
              "threshold form: f_v = p_v for every non-empty set; with p_v = 1 the rule 'active "
              "when at least one neighbour is' of Theorem 2.4); all-neighbours ('it becomes "
              "active only when all of the u_i are', proof of Theorem 4.1); by-count, a table "
              "chosen by the implementers so that functions that are not submodular (fixed "
              "counts such as 'two neighbours') can be entered: it is an instance of the "
              "source's definition, not something the source lists. Functions that depend on "
              "which neighbours are active in other ways are not available. "
              "Other choices where the paper is silent: the threshold is drawn uniformly on "
              "(0, 1], so a node whose function is 0 never activates (the source says [0, 1]; "
              "the difference has probability 0). Link values 1/in-degree use the number of "
              "links into the node; the source's network is undirected, where this is its "
              "degree d_v. Parallel links, which the source keeps as multiplicities c_{u,v}, are "
              "merged by the network format; a multiplicity can be given as a link weight. "
              "The registry row calls the model 'General Threshold (General Cascade)' with key "
              "parameters 'node activation functions'; this agrees with the paper. "
              "The paper's own subject, choosing the initial nodes (greedy hill-climbing, "
              "Theorem 2.1), is an optimisation and not a dynamic; it is provided for small "
              "cases as part of the tests only. " + _NOT_ATTEMPTED,
    ),
    analytic=("threshold_function_value", "general_cascade_probability", "threshold_from_cascade",
              "general_threshold_distribution", "expected_spread"),
    verification=tuple(_GT + name for name in (
        "test_one_node_with_two_active_neighbours_follows_each_function",
        "test_final_sets_match_the_exact_cascade_form",
        "test_linear_function_is_the_linear_threshold_model",
        "test_independent_function_is_the_independent_cascade_model",
        "test_set_cover_instance_of_theorem_2_4",
        "test_instance_of_theorem_4_1_is_not_submodular",
        "test_conversions_between_threshold_and_cascade_form",
    )),
    notes="Needs no time limit: a run ends with the first round in which no node switches on, "
          "after at most one round per node. Works on directed and undirected networks (an "
          "undirected link counts in both directions). With 'linear' the link values into every "
          "node must sum to at most 1; the run is refused otherwise. A single run stores every "
          "node's round of activation (not-a-number if it stayed inactive).",
)

TRIGGERING = ModelSpec(
    id="PM-018", name="Triggering Model", engine="E2",
    summary="Before anything spreads, every node privately picks a random set of its neighbours, "
            "its triggering set. It then switches on, for good, as soon as any member of that "
            "set is on. Picking each neighbour independently gives the Independent Cascade "
            "Model, picking at most one gives the Linear Threshold Model, and picking all or "
            "none gives a node that listens only to the first neighbour that speaks.",
    rule=SetActivationRule(form="triggering-set", function="triggering_sets", weights="weights",
                           probability="p", level="level"),
    params=(
        ParamSpec(name="triggering_sets", symbol="T_v", source_symbol="T_v", kind="choice",
                  choices=("independent", "at-most-one", "all-or-none"),
                  meaning="how a node draws its triggering set: independent, every in-neighbour "
                          "with the value of its link, independently (Independent Cascade); "
                          "at-most-one, a single in-neighbour with the value of its link and "
                          "nobody with the remaining probability (Linear Threshold); "
                          "all-or-none, all in-neighbours with the node's level and nobody "
                          "otherwise (Only-Listen-Once)",
                  default="independent", default_origin="chosen",
                  default_reason="the source gives the model no default distribution; the "
                                 "independent one is the first of its special cases (the "
                                 "Independent Cascade Model, proof of Theorem 2.2) and is "
                                 "defined for any link values between 0 and 1"),
        _WEIGHTS, _P,
        _level("the distribution 'all-or-none'"),
    ),
    source=SourceRef(
        registry_source=_REGISTRY, implemented_from=_PAPER, url=_URL, read="full",
        locations="Sec. 4: 'The Triggering Model' (each node independently chooses a random "
                  "triggering set T_v from a distribution over subsets of its neighbours; an "
                  "inactive node becomes active in step t if a neighbour in T_v is active at "
                  "time t − 1), live and blocked edges, Theorem 4.2, the Only-Listen-Once Model "
                  "(T_v is the entire neighbour set with probability p_v, else empty); Sec. 2: "
                  "the proofs of Theorems 2.2 and 2.5 (edges live independently with p_{v,w}; at "
                  "most one live edge into a node, from w with probability b_{v,w}), Claims 2.3 "
                  "and 2.6, Theorem 2.1; Sec. 3: the weights of the experiments",
        notes=_READ +
              "What is implemented: the model as stated, literally: the triggering sets of all "
              "nodes are drawn when the run is set up and the activation then spreads over the "
              "live links in synchronous steps. "
              "The source allows any distribution over subsets of a node's neighbours; a "
              "catalogue model needs named distributions. The three offered are exactly the "
              "special cases the source gives. Other distributions are not available. "
              "Link values 1/in-degree use the number of links into the node; the source's "
              "network is undirected, where this is its degree d_v. Parallel links, which the "
              "source keeps as multiplicities, are merged by the network format. "
              "The registry row ('Each node samples a triggering set; contains Independent "
              "Cascade and Linear Threshold') agrees with the paper. "
              "The paper's own subject, choosing the initial nodes by greedy hill-climbing, is "
              "an optimisation and not a dynamic; its guarantee (Theorems 2.1 and 4.2) is "
              "checked on small cases in the tests. " + _NOT_ATTEMPTED,
    ),
    analytic=("triggering_distribution", "expected_spread", "general_threshold_distribution"),
    verification=tuple(_TR + name for name in (
        "test_one_node_with_two_active_neighbours_follows_each_distribution",
        "test_final_sets_match_the_enumeration_of_triggering_sets",
        "test_at_most_one_is_the_linear_threshold_process_of_claim_2_6",
        "test_each_distribution_has_its_threshold_function",
        "test_independent_sets_are_the_independent_cascade_model",
        "test_only_listen_once_hears_the_first_neighbour_only",
        "test_influence_is_submodular_and_greedy_is_within_the_bound",
    )),
    notes="Needs no time limit: a run ends with the first round in which no node switches on, "
          "after at most one round per node. Works on directed and undirected networks (an "
          "undirected link counts in both directions). With 'at-most-one' the link values into "
          "every node must sum to at most 1; the run is refused otherwise. A single run stores "
          "every node's round of activation (not-a-number if it stayed inactive).",
)

INFLUENCE_SPECS = (GENERAL_THRESHOLD, TRIGGERING)

#: PM-023: no copy of the source could be read
BLOCKED_INFLUENCE: dict[str, str] = {
    "PM-023": "Competitive Independent Cascade: the registry's source is Bharathi, Kempe, Salek, "
              "'Competitive Influence Maximization in Social Networks', WINE 2007, LNCS 4858 "
              "(doi 10.1007/978-3-540-77105-0_31). No copy could be read: the publisher's address "
              "for the PDF returned the chapter's web page with 'Access this chapter' and 'Log in "
              "via an institution' (no text of the paper); OpenAlex and Semantic Scholar list the "
              "chapter as closed, with no repository copy; the authors' copies (a page of the "
              "second author and two addresses at USC, one of them named by OpenAlex) could not "
              "be reached from the build environment (connection refused by the session's "
              "network rules, or HTTP 403), and neither could CiteSeerX. Later papers that "
              "describe the model are different papers and not approved as sources. Nothing was "
              "implemented; see REGISTRY_ISSUES 18.A.3.",
}
