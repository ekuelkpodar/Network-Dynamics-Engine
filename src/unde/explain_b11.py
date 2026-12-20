"""Explanations for the models of batch B11 (engines E10 and E7).

:mod:`unde.explain` asks this module after :mod:`unde.explain_b10`; each
function returns ``None`` for every other model.  Each model's sentences
are kept in :data:`HOW` and :data:`WATCH`, keyed by the rule's kind, as
functions of the spec and the rule.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .spec import ModelSpec

Lines = Callable[[ModelSpec, Any], list[str]]
HOW: dict[str, Lines] = {}
WATCH: dict[str, Lines] = {}


def sym(spec: ModelSpec, name: str) -> str:
    """The symbol of parameter ``name``."""
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    f = HOW.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    f = WATCH.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


# ------------------------------------------------------------------ PM-577 radiation
def _radiation_how(spec: ModelSpec, rule: Any) -> list[str]:
    n_l, m = sym(spec, rule.locations_param), sym(spec, rule.population_param)
    share, jobs = sym(spec, rule.commuting_param), sym(spec, rule.job_density_param)
    if rule.uniform_density:
        place = (f"{n_l} locations sit on a square lattice, every one with the same population "
                 f"{m}, which is the uniform density the source uses to connect its law to the "
                 "gravity law.")
    else:
        place = (f"{n_l} locations are scattered at random over a square, with populations "
                 f"spread log-normally around a median of {m} by {sym(spec, rule.spread_param)}.")
    benefit = "exponential" if rule.exponential_benefits else "uniform"
    return [
        place,
        f"A fraction {share} of every location's residents look for a job. Every location "
        f"offers one job per {jobs} residents, and every job has a worth drawn from a "
        f"{benefit} distribution.",
        "A job seeker notes the best job at home, then looks at the other locations from the "
        "nearest outwards and takes the first job anywhere that is better. If nothing "
        "anywhere beats home, the seeker stays.",
        "Only which job is best matters, never by how much, which is why the distribution of "
        "worth drops out: the chance that the best of a set of jobs lies in a given location "
        "is that location's share of the jobs.",
        "So the chance of ending up at a destination is the chance that the best job nearer "
        "than it is at home, less the chance that the best job out to and including it is at "
        "home. Both depend only on how many people live in the origin, in the destination, "
        "and in between: the source's Eq. 2.",
    ]


def _radiation_watch(spec: ModelSpec, rule: Any) -> list[str]:
    lines = [
        "chi2_per_pair: the squared gap between each simulated flux and Eq. 2, in units of its "
        "expected noise, averaged over the pairs with five or more expected commuters. Close "
        "to one means the job search produces exactly the fluxes Eq. 2 predicts.",
        "stayed_home against predicted_stayed_home: the seekers for whom nothing anywhere "
        "beats home, m / M of each origin.",
        "mean_trip_distance against predicted_mean_trip_distance: the average length of a "
        "commute.",
        "the outflow and inflow of each location in the node output, against its population: "
        "a big city surrounded by other big places sends its commuters a short way.",
    ]
    if rule.uniform_density:
        lines.append("distance_exponent: on a uniform lattice the flux falls as distance to "
                     "the minus four, the gravity law with gamma = 4 that the source says Eq. "
                     "2 reduces to.")
    return lines


HOW["radiation"] = _radiation_how
WATCH["radiation"] = _radiation_watch


# ------------------------------------------------------------------ PM-547 clique percolation
def _cliques_how(spec: ModelSpec, rule: Any) -> list[str]:
    k = sym(spec, rule.k_param)
    lines = [
        f"A network of {sym(spec, rule.nodes_param)} nodes is built with "
        f"{sym(spec, rule.communities_param)} overlapping groups planted in it: members of a "
        f"group are linked with chance {sym(spec, rule.inside_param)} and strong weights, and "
        f"{sym(spec, rule.background_param)} weak random links per node are added on top.",
        f"A community is found by rolling a complete group of {k} nodes across the network: "
        f"two such {k}-cliques are adjacent when they share {k} - 1 nodes, and a community is "
        "the union of every clique that can be reached from another through adjacent ones.",
        "That lets a node belong to several communities at once, and a community can never "
        "hang together through a single node or link.",
        "The communities are computed the source's way: list the maximal cliques, join two "
        f"of at least {k} nodes when they share {k} - 1, and take the union of each group.",
        "The strongest links are kept first and weaker ones are let in step by step. The "
        "network kept is the one at which the largest community becomes, for good, twice the "
        "second: just where a giant community starts to swallow the rest.",
    ]
    if rule.randomised:
        lines.insert(1, "Here the links are first rewired at random, every node keeping its "
                        "degree and every link its weight, which is the source's control.")
    return lines


def _cliques_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "communities, largest and second largest community along the run: communities appear "
        "as links are let in, then start to fuse.",
        "f_star: the share of links kept at the source's criterion.",
        "recovery: how closely the communities found match the ones planted (best Jaccard "
        "index, averaged), against recovery_modularity for a partition that gives every node "
        "one community.",
        "overlap_recall: for nodes planted in several communities, how many of those "
        "communities find them, which a partition cannot do.",
        "mean_community_degree, community_clustering and shared_fraction: the source's Table 1 "
        "for the network of communities.",
        "membership in the node output: how many communities each node is in.",
    ]


HOW["clique-percolation"] = _cliques_how
WATCH["clique-percolation"] = _cliques_watch


# ------------------------------------------------------------------ PM-509 jigsaw percolation
def _jigsaw_how(spec: ModelSpec, rule: Any) -> list[str]:
    n = sym(spec, rule.people_param)
    if rule.power_law_people:
        people = (f"Who knows whom is a random graph in which the number of acquaintances "
                  f"is at least {sym(spec, rule.min_degree_param)} and falls off as a power "
                  f"{sym(spec, rule.exponent_param)} of itself: a few people know very many.")
    else:
        people = (f"Who knows whom is a random graph: any two of the {n} people know each other "
                  f"with chance {sym(spec, rule.link_param)}.")
    shape = {"ring": "a ring, each piece fitting the one before and the one after it",
             "grid": "a grid (square when the number of pieces allows), each piece fitting up to four "
                     "neighbours",
             "star": "a star, every piece fitting one central piece and nothing else"}
    return [
        f"Each of {n} people holds one piece of a puzzle shaped like {shape[rule.puzzle]}.",
        people,
        "In every step, any two groups that contain a pair of people who know each other and "
        "also a pair of pieces that fit are merged, several at once where such pairs chain "
        "together. To begin with every person is a group of one.",
        "The people who know each other need not be the ones holding the fitting pieces: once "
        "a group has merged its pieces, any member can use any of them.",
        "The run stops when no two groups can merge. The puzzle is solved if one group is left.",
    ]


def _jigsaw_watch(spec: ModelSpec, rule: Any) -> list[str]:
    lines = [
        "clusters and largest cluster along the run: below the critical value only small "
        "groups form and the run stops quickly; near it the largest group grows slowly for a "
        "long time.",
        "solved: whether everything ended in one group.",
        "steps: how long the merging went on, which is longest near the critical value "
        "(the source's Fig. 5b).",
        "people_connected: a puzzle cannot be solved by people who are not all connected.",
    ]
    if rule.puzzle == "star":
        lines.append("With a star puzzle, solved and people_connected always agree.")
    return lines


HOW["jigsaw"] = _jigsaw_how
WATCH["jigsaw"] = _jigsaw_watch


# ------------------------------------------------------------------ PM-549 observability
def _observability_how(spec: ModelSpec, rule: Any) -> list[str]:
    n = sym(spec, rule.nodes_param)
    if rule.poisson_degrees:
        degrees = f"Poisson degrees of mean {sym(spec, rule.mean_degree_param)}"
    else:
        degrees = (f"degrees spread like a Gamma distribution of mean "
                   f"{sym(spec, rule.mean_degree_param)} and variance "
                   f"{sym(spec, rule.variance_param)}")
    return [
        f"A random network of {n} nodes is drawn with {degrees}, wired at random as in the "
        "configuration model.",
        "Each node is given a measurement unit (a PMU) with chance phi. A PMU reveals the "
        "state of its own node and, through the line currents it measures, of every "
        "neighbour.",
        "A node that is observable but has no PMU is joined to an observable neighbour by a "
        "line whose two ends are known, so connected observable nodes form an observable "
        "island; the largest is the LOC.",
        f"Phi is raised step by step up to {sym(spec, rule.max_fraction_param)}, each step "
        "keeping the PMUs already placed and adding more, and the size of the LOC is "
        "recorded against the source's exact formula for an infinite network.",
    ]


def _observability_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "LOC size against predicted LOC size: nothing until the threshold, then a sudden "
        "rise; the simulation should sit on the prediction.",
        "second largest component: it peaks at the transition, which is how the measured "
        "threshold is read off.",
        "predicted_threshold against measured_threshold: the source's Eq. 4 against the "
        "network in hand.",
        "observable fraction: far more nodes are observable than carry a PMU, which is why "
        "so few PMUs are needed.",
        "pmu and in_loc in the node output: where the units are and which nodes the largest "
        "island covers.",
    ]


HOW["observability"] = _observability_how
WATCH["observability"] = _observability_watch


# ------------------------------------------------------------------ PM-393 shortest-path percolation
def _spp_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, k, c = (sym(spec, rule.nodes_param), sym(spec, rule.mean_degree_param),
               sym(spec, rule.budget_param))
    return [
        f"A random network of {n} nodes is drawn with exactly {k} {n} / 2 links, placed "
        "uniformly at random.",
        "Travellers arrive one at a time, each wanting to go from a random node to another.",
        f"If a shortest route between the two exists and has at most {c} links, one such "
        "route is picked at random among all the shortest ones, and every link on it is used "
        "up and removed. Otherwise nothing happens and the traveller goes unserved.",
        f"With {c} = 1 only neighbours can be served and a random link disappears each time, "
        f"which is ordinary percolation. With {c} as large as the network, every traveller "
        "who can reach the destination is served, and routes run through the well-connected "
        "core until it gives way.",
        "After each served traveller the clusters are recomputed. The run stops once enough "
        "links are gone, or when nobody can be served for a long time.",
    ]


def _spp_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "percolation strength against the fraction of edges removed: the share of nodes in "
        "the largest cluster. It collapses at the critical point.",
        "average cluster size: it peaks at the critical point, which is where "
        "pseudocritical_p is read off.",
        "largest_jump: the most the largest cluster lost to a single removal. Large when "
        "routes are unlimited, where the core shatters into many pieces at once.",
        "demands: how many travellers it took. With a short route limit most are turned "
        "away and it takes of order N^2 of them to wear the network down.",
    ]


HOW["shortest-path-percolation"] = _spp_how
WATCH["shortest-path-percolation"] = _spp_watch


# ------------------------------------------------------------------ PM-548 colour-avoiding percolation
def _coloravoid_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, c = sym(spec, rule.nodes_param), sym(spec, rule.colors_param)
    k0, k1 = sym(spec, rule.min_degree_param), sym(spec, rule.max_degree_param)
    return [
        f"A random network of {n} nodes is grown by adding links in random order, so that "
        f"its mean degree rises from {k0} to {k1}.",
        f"Every node is given one of {c} colours at random. A colour stands for an owner "
        "that might be listening, or a class of nodes that can fail together.",
        "Two nodes are colour-avoiding connected if, for each colour, some path joins them "
        "that uses no node of that colour, apart from the two ends themselves.",
        "To find the largest group of nodes that are all colour-avoiding connected, each "
        "colour in turn is removed and the largest remaining cluster is found. A node "
        "belongs to the group if, for every colour, it lies in that cluster or touches it.",
        f"At each mean degree some random pairs are also checked against the definition "
        f"directly. The group only appears above a mean degree of {c}/({c} - 1).",
    ]


def _coloravoid_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "colour-avoiding component against the mean degree, beside the predicted one: it "
        "stays at zero well past the point where an ordinary giant cluster forms, then grows "
        "very slowly at first.",
        "giant component: the ordinary largest cluster, always at least as large.",
        "colour-avoiding pairs: the share of random pairs that are colour-avoiding "
        "connected. It is close to the square of the component's size.",
    ]


HOW["color-avoiding"] = _coloravoid_how
WATCH["color-avoiding"] = _coloravoid_watch


# ------------------------------------------------------------------ PM-394 self-healing network
def _selfhealing_how(spec: ModelSpec, rule: Any) -> list[str]:
    side, r = sym(spec, rule.side_param), sym(spec, rule.redundancy_param)
    p_, m = sym(spec, rule.rewiring_param), sym(spec, rule.attach_param)
    shape = {"grid": f"a square street grid of {side} by {side} nodes, fed from a corner",
             "small_world": f"a {side} by {side} grid in which each line has been moved to a "
                            f"random far-away node with chance {p_}, fed from a corner",
             "scale_free": f"a growing network of {side}^2 nodes where each newcomer links to "
                           f"{m} well-connected nodes, fed from the best-connected one"}
    return [
        f"The network is {shape[rule.topology]}.",
        "A random tree that reaches every node is picked out of it: these are the working "
        "lines, and every node is served along the single path to the source.",
        f"Of the lines left over, a random share {r} are spares, switched off but ready.",
        "A given number of tree lines fail at random. Every node whose path to the source "
        "crosses a failed line loses service.",
        "Healing then runs in rounds. In each round, every node without service that has a "
        "spare line, or an intact line of its old subtree, to a served neighbour picks one "
        "such neighbour at random and is reconnected through it. The rounds stop when no "
        "such line is left.",
        "This is repeated for many random sets of failures at each number of failures.",
    ]


def _selfhealing_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "served after healing against the number of failures: the share of nodes that get "
        "service back.",
        "served before healing, beside its prediction from the depths of the tree: how much "
        "would be lost without any spares.",
        "healing rounds: how many rounds of asking neighbours it took. Long, thin trees on a "
        "grid need many more than networks with shortcuts.",
        "links woken: how many lines were switched on to reconnect the cut-off nodes.",
    ]


HOW["self-healing"] = _selfhealing_how
WATCH["self-healing"] = _selfhealing_watch


# ------------------------------------------------------------------ PM-435 entanglement percolation
def _entanglement_how(spec: ModelSpec, rule: Any) -> list[str]:
    side = sym(spec, rule.side_param)
    lo, hi = sym(spec, rule.min_schmidt_param), sym(spec, rule.max_schmidt_param)
    return [
        f"Quantum stations sit on a honeycomb lattice of {side} by {side} sites. Each pair of "
        "neighbours shares two copies of the same partly entangled state, whose largest "
        f"Schmidt coefficient lambda_1 is stepped from {lo} to {hi}.",
        "Classical strategy: each link tries on its own to become a perfect entangled pair, "
        "and succeeds with chance 2 (1 - lambda_1^2). The stations then look for an "
        "unbroken path of perfect pairs.",
        "Swapping strategy: every other station measures one copy from each pair of its "
        "links together, which hands its two neighbours a new link of their own that is "
        "perfect with chance 2 (1 - lambda_1). The remaining stations form a triangular "
        "lattice, which needs fewer good links to be crossed, and the path search is run "
        "there.",
        "For each lambda_1 many random lattices are tried, and each strategy is scored on "
        "whether a path crosses from the left side to the right, and whether two stations "
        "far apart in the middle row are joined.",
    ]


def _entanglement_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "crossing (classical) and crossing (swapping) against lambda_1: each drops from one "
        "to zero at its own threshold, 0.8208 for the classical strategy and 0.8264 for "
        "swapping. In between, only swapping gets across.",
        "pair joined: how often two distant stations end up with a perfect link. It stays "
        "near zero below each threshold.",
        "singlet chance: the chance that a single link of each strategy works, beside the "
        "lattice thresholds 0.6527 (honeycomb) and 0.3473 (triangular).",
    ]


HOW["entanglement-percolation"] = _entanglement_how
WATCH["entanglement-percolation"] = _entanglement_watch


# ------------------------------------------------------------------ PM-375 random sequential adsorption
def _adsorption_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, r = sym(spec, rule.sites_param), sym(spec, rule.exclusion_param)
    where = (f"a ring of {n} sites" if rule.lattice == "chain"
             else f"a square lattice of about {n} sites, wrapped around at the edges")
    if rule.particle == "dimer":
        what = ("Each particle covers two neighbouring sites, and lands only if both are "
                "empty.")
    else:
        what = (f"Each particle covers one site, and lands only if that site is empty and no "
                f"particle sits within {r} lattice spacings of it.")
    return [
        f"The surface is {where}, all empty at first.",
        "Particles arrive at random places at a steady rate, one attempt per site (or per "
        "pair of neighbouring sites) per unit of time on average.",
        what,
        "A particle that lands stays for good; one that does not fit is lost.",
        "Eventually no gap is left that a particle could fit into, and the surface is "
        "jammed although part of it is still bare.",
    ]


def _adsorption_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "coverage against time: it rises quickly, then creeps towards the jammed value, "
        "approaching it exponentially on a lattice.",
        "predicted coverage (on a ring): the exact solution, which the simulation follows.",
        "sticking probability: the chance that a new attempt would still succeed. It falls "
        "to zero at jamming.",
        "jammed_coverage: 0.4323 for nearest-neighbour exclusion on a ring, 0.3641 on a "
        "square lattice, 0.8647 and 0.9068 for pairs.",
    ]


HOW["random-sequential-adsorption"] = _adsorption_how
WATCH["random-sequential-adsorption"] = _adsorption_watch


# ------------------------------------------------------------------ PM-540 liquid democracy
def _liquid_how(spec: ModelSpec, rule: Any) -> list[str]:
    lo, hi = sym(spec, rule.low_param), sym(spec, rule.high_param)
    d, a, c = sym(spec, rule.degree_param), sym(spec, rule.alpha_param), sym(spec, rule.cap_param)
    who = (f"Each voter's chance of being right is drawn between {lo} and {hi}, and each "
           f"knows {d} other voters picked at random." if rule.network == "random" else
           "One voter, right with chance 4/5, is known by everyone else, who are each right "
           "with chance 2/3.")
    return [
        "A group of voters must pick the right one of two answers.",
        who,
        f"A voter trusts an acquaintance whose chance of being right is at least {a} higher "
        "than her own.",
        "Direct voting: everyone votes.",
        "Random delegation: every voter who trusts someone hands her vote to one of them at "
        "random, and votes keep moving along such hand-offs until they reach someone who "
        "votes. That person's vote counts as many times as the votes she collected.",
        f"GreedyCap: a central rule repeatedly takes the voter trusted by the most remaining "
        f"voters and lets up to {c} - 1 of them hand her their votes, so nobody carries more "
        f"than {c} votes.",
        "For each method, the chance that the weighted majority is right is estimated over "
        "many simulated ballots.",
    ]


def _liquid_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "correct (direct), correct (random delegation) and correct (GreedyCap) against the "
        "number of voters. On the star, random delegation stays at 4/5 while direct voting "
        "climbs to certainty.",
        "largest weight: the most votes one person carries. It grows with the electorate "
        "under random delegation and never exceeds the cap under GreedyCap.",
        "share delegating: how many voters handed their vote on.",
    ]


HOW["liquid-democracy"] = _liquid_how
WATCH["liquid-democracy"] = _liquid_watch


# ------------------------------------------------------------------ PM-561 distributed minimum spanning tree
def _ghs_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, k = sym(spec, rule.nodes_param), sym(spec, rule.mean_degree_param)
    tau = sym(spec, rule.max_delay_param)
    start = ("One node wakes up; the others wake when its messages reach them."
             if rule.single_start else "All nodes wake up at the start.")
    return [
        f"A connected network of {n} computers has about {k} links per computer, each with "
        "its own cost. A computer knows only the costs of its own links.",
        f"Computers talk only to neighbours, and every message takes a random time of up to "
        f"{tau} to arrive, in order along each link.",
        start,
        "Each computer starts as a fragment of its own and asks to join across its cheapest "
        "link. Fragments carry a level and a name.",
        "A fragment finds its cheapest link to the outside: every member tests its cheapest "
        "untried link by asking the computer at the far end whether it belongs to the same "
        "fragment, and the answers are reported back to the fragment's core.",
        "The fragment then joins across that link. Two fragments of the same level that "
        "pick the same link merge into one of the next level; a lower-level fragment is "
        "absorbed into a higher one. When no fragment has an outside link left, the core "
        "stops, and the links joined along the way form the cheapest connecting tree.",
    ]


def _ghs_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "fragments against time: it falls from one per computer to a single fragment.",
        "highest level: it rises at most to log2 N.",
        "messages: the running total, which stays under 5 N log2 N + 2 E.",
        "is_minimum_spanning_tree: whether the links found are the cheapest tree, checked "
        "against a central algorithm.",
    ]


HOW["distributed-mst"] = _ghs_how
WATCH["distributed-mst"] = _ghs_watch


# ------------------------------------------------------------------ PM-342 Coulomb stress transfer
def _coulomb_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, length = sym(spec, rule.faults_param), sym(spec, rule.length_param)
    rate, drop = sym(spec, rule.stressing_rate_param), sym(spec, rule.stress_drop_param)
    mu, a = sym(spec, rule.friction_param), sym(spec, rule.a_sigma_param)
    r = sym(spec, rule.background_param)
    where = ("end to end along a line, like segments of one long fault"
             if rule.layout == "chain" else "scattered over a region at random angles")
    out = [
        f"{n} faults, each {length} km long, lie {where}.",
        f"Plate motion loads every fault by {rate} bar a year. A fault ruptures when its "
        f"stress reaches {drop} bar, and the rupture releases that much.",
        "The slip of a rupture changes the stress on every other fault: beyond its ends "
        "faults are pushed towards failure, alongside it they are relaxed. What counts is "
        f"the Coulomb stress, the change in shear plus {mu} times the change in clamping "
        "(less clamping helps a fault slip).",
        "If this pushes another fault to its breaking point, it ruptures at once and passes "
        "stress on in turn.",
        f"Each fault also has many small earthquakes, {r} a year on average. A stress "
        f"increase makes them suddenly more frequent, by a factor exp(change / {a}), and a "
        "decrease makes them rarer; either way the rate drifts back to normal over a few "
        "years.",
    ]
    if rule.mainshock:
        out.append("The run starts with one large rupture on the first fault, with all the "
                   "others far from failure.")
    return out


def _coulomb_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "large ruptures per year: on a chain of faults they come in clusters, one rupture "
        "setting off its neighbour.",
        "small-shock rate where stress rose and in stress shadows: after a rupture the first "
        "jumps above the background rate (aftershocks) and the second drops below it "
        "(antishocks), and both recover over time.",
        "mean Coulomb stress: the average loading of the faults, falling at each rupture.",
    ]


HOW["coulomb-stress"] = _coulomb_how
WATCH["coulomb-stress"] = _coulomb_watch


# ------------------------------------------------------------------ PM-351 Elastoplastic model
def _elastoplastic_how(spec: ModelSpec, rule: Any) -> list[str]:
    size, mu = sym(spec, rule.size_param), sym(spec, rule.shear_modulus_param)
    sy, w = sym(spec, rule.yield_stress_param), sym(spec, rule.disorder_param)
    eps, rate = sym(spec, rule.plastic_strain_param), sym(spec, rule.shear_rate_param)
    out = [
        f"The material is a {size} by {size} grid of small elastic regions, wrapped round "
        "at the edges, each holding a shear stress.",
        f"The material is sheared at rate {rate}, so every region's stress rises steadily, "
        f"at {mu} times the rate.",
        f"Each region has its own yield point, scattered within a fraction {w} of {sy}. A "
        f"region whose stress reaches it rearranges: it takes a plastic strain {eps} and "
        "loses most of its stress, and gets a new yield point.",
    ]
    if rule.redistribution == "uniform":
        out.append("For comparison, the stress it gives up is taken evenly from all the "
                   "other regions, so no region is pushed closer to yielding.")
    else:
        out.append("The stress it gives up is pushed onto the others in a four-leafed "
                   "pattern that fades as one over the distance squared: regions straight "
                   "along the shear directions gain stress, regions on the diagonals lose "
                   "it, and the average falls slightly.")
    out.append("Regions pushed past their yield point rearrange in turn, in the same "
               "instant, so one rearrangement can set off an avalanche.")
    return out


def _elastoplastic_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "mean shear stress: it rises in step with the strain, then levels off at a flow "
        "stress where rearrangements release stress as fast as shearing adds it.",
        "plastic events and triggered events: rearrangements in each step, and how many of "
        "them were set off by others rather than by the shearing.",
        "plastic strain: once the material flows it grows at half the shear rate.",
    ]


HOW["elastoplastic"] = _elastoplastic_how
WATCH["elastoplastic"] = _elastoplastic_watch


# ------------------------------------------------------------------ PM-568 Colliding cascades
def _colliding_how(spec: ModelSpec, rule: Any) -> list[str]:
    depth, c = sym(spec, rule.depth_param), sym(spec, rule.transfer_param)
    gamma, alpha = sym(spec, rule.gamma_param), sym(spec, rule.alpha_param)
    q, s = sym(spec, rule.q_param), sym(spec, rule.s_param)
    lam, heal = sym(spec, rule.crack_delay_param), sym(spec, rule.heal_delay_param)
    n = sym(spec, rule.heal_children_param)
    out = [
        f"Blocks form a hierarchy {depth} levels deep: one block at the top, each block "
        "split into three smaller ones, down to the smallest blocks at the bottom.",
        "Load is fed steadily into the top block and passed down: each block takes a share "
        f"{c} of its load from the block above and the rest from its two neighbours of the "
        f"same size. A whole block passes load on slowly (constant {gamma}) and never holds "
        f"enough to break by itself; a broken block passes on all it holds, fast (rate "
        f"{alpha}), so a failure dumps load onto the blocks below.",
        f"Once a bottom block is nearly fully loaded it cracks after a random delay, {lam} "
        "on average.",
        f"A block breaks more easily when the blocks inside it or beside it are broken: "
        f"its breaking point is divided by {q} for each broken sub-block and by {s} for "
        "each broken neighbour. So failures climb the hierarchy, several levels in an "
        "instant at times; the highest level reached is the event's magnitude.",
    ]
    if rule.healing == "held_throughout":
        out.append(f"A broken block heals only after a random delay, {heal} on average, "
                   f"during which at least {n} of its sub-blocks stay whole and it stays "
                   "below its breaking point the whole time.")
    else:
        out.append(f"A broken block heals after a random delay, {heal} on average, as soon "
                   f"as at least {n} of its sub-blocks are whole and it is below its "
                   "breaking point.")
    return out


def _colliding_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "events and largest magnitude per time unit: many small failures and a few large "
        "ones, with a major failure of the top block ending each cycle.",
        "broken elements: high just after a major event, then falling as blocks heal.",
        "load of the top element: drops to a low level while the top is broken and climbs "
        "back once it heals; mean load at the bottom follows with a delay.",
    ]


HOW["colliding-cascades"] = _colliding_how
WATCH["colliding-cascades"] = _colliding_watch
