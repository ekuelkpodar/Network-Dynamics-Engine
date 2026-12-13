"""Specification of the public goods game on networks (PM-115, engine E1),
and the reasons the spatial prisoner's dilemma (PM-055) and fictitious play
(PM-302) are blocked.  Listed in :data:`unde.models.catalogue.SPECS` and
:data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import GroupGameImitationRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_batch16_spatialgames.py::"

NETWORK_PUBLIC_GOODS = ModelSpec(
    id="PM-115", name="Public goods game on networks", engine="E1",
    summary="Every node and its neighbours form a group that plays a public goods game, so a "
            "node plays in as many groups as it has neighbours, plus its own. Nodes copy "
            "better-paid neighbours. On networks with very unequal degrees cooperation survives "
            "at much lower returns than on regular ones, most of all when every cooperator pays "
            "the same total.",
    rule=GroupGameImitationRule(states=("defector", "cooperator"), enhancement="r", cost="c",
                                contribution="contribution", normalisation="normalisation"),
    params=(
        ParamSpec(name="r", symbol="r", lower=0.0,
                  meaning="enhancement factor: what is paid into a group is multiplied by r and "
                          "shared equally among its members",
                  default=1.7, default_origin="source",
                  default_reason="Supplementary Information, Fig. S1: 'a representative run for a "
                                 "multiplication factor r=1.7, that is, η=0.34 (z=4)'; Fig. 2 scans "
                                 "η = r/(z+1) from 0.2 to 1",
                  source_symbol="r"),
        ParamSpec(name="c", symbol="c", lower=0.0,
                  meaning="cost: what a cooperator pays, per game or in total (see contribution)",
                  default=1.0, default_origin="source",
                  default_reason="Methods summary: 'the results become independent of the specific "
                                 "value used for the cost of cooperation c (we set c to 1)'",
                  source_symbol="c"),
        ParamSpec(name="contribution", symbol="", kind="choice", choices=("per-individual", "per-game"),
                  meaning="what a cooperator with k neighbours pays: c in total, c/(k+1) in each of "
                          "its k+1 games (per-individual), or c in every game (per-game)",
                  default="per-individual", default_origin="source",
                  default_reason="the setting of the run that gives the default r (Fig. S1: 'each "
                                 "individual invests the same amount irrespective of the number of "
                                 "PGG she participates'), of Fig. 2b and of the displayed payoff "
                                 "equation of the Methods; Fig. 2a uses per-game"),
        ParamSpec(name="normalisation", symbol="M", kind="choice", choices=("pair", "population"),
                  meaning="the M that divides a payoff difference to give the probability of "
                          "copying: the largest difference the payoffs of the two nodes can have "
                          "(pair), or the largest such value over all links (population)",
                  default="pair", default_origin="chosen",
                  default_reason="the Methods say M 'is given by the maximum possible difference "
                                 "between the payoffs of x and y' and give no formula; 'pair' reads "
                                 "that sentence for the node x and its drawn neighbour y, the "
                                 "closest reading, and gives the published curve of Fig. 2b; "
                                 "'population' is an alternative of the implementers and does not "
                                 "(see the notes)",
                  source_symbol="M"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nature06940",
        implemented_from="F. C. Santos, M. D. Santos, J. M. Pacheco, 'Social diversity promotes the "
                         "emergence of cooperation in public goods games', Nature 454, 213-216 "
                         "(2008): the published letter with its online Methods page and the "
                         "Supplementary Information (15 pages), all in one file on the first "
                         "author's university page; read in full, Figs. 1 and 2 also as images",
        url="https://web.tecnico.ulisboa.pt/franciscocsantos/MyArticles/Santosetal.Nature08.pdf",
        read="full",
        locations="p. 213 and Fig. 1c: the groups (a node of degree k plays k + 1 games); p. 214 and "
                  "Fig. 2: η = r/(z + 1), fixed cost per game (a) and per individual (b), the "
                  "values of η at which cooperators pass one half; Fig. 3 and Supplementary "
                  "Information: star and double star, α and β; Fig. 4: wealth when all cooperate; "
                  "Methods summary: c = 1, 10^3 individuals, 50% cooperators at random, 2,000 "
                  "generations averaged after 10^5, 100 runs on each of 10 graphs; Methods, "
                  "'Population structure': one-dimensional lattices and Barabási-Albert graphs, "
                  "z = 4; 'Public goods games': P_D = c r n_C/(k_x + 1), P_C = P_D - c, and the "
                  "displayed equation for a fixed cost per individual; 'Evolution': synchronous "
                  "update, a neighbour drawn at random, probability (P_y - P_x)/M; Supplementary "
                  "Information: Fig. S1 (r = 1.7), Figs. S2 to S4 (other sizes and degrees), the "
                  "star formulas, Fig. S8",
        notes="What the source leaves open: the normalisation M. The Methods say only that M "
              "'ensures the proper normalization and is given by the maximum possible difference "
              "between the payoffs of x and y', and that 'the results are robust with respect to "
              "changes [...] in the detailed form of the normalization factor'. Implemented as "
              "'pair': the exact largest size of P_y - P_x over all assignments of strategies to "
              "all nodes, for the node x and the neighbour y it drew (the payoff difference is "
              "linear in the strategies, so this is a closed form; checked against trying all "
              "assignments). 'population', the largest pair value over all links used for every "
              "pair, is an alternative of the implementers. Measured with the source's protocol "
              "(1,000 nodes, half cooperators, 102,000 generations, the average of the last "
              "2,000; 10 graphs with one run each, so a mean of 0.5 is uncertain by about 0.15), "
              "share of cooperators against the values read from Fig. 2. Scale-free "
              "(Barabási-Albert, two links per new node), fixed cost per individual, η = 0.25, "
              "0.3, 0.35, 0.4, 0.45: 'pair' 0, 0, 0.17, 0.73, 0.92; 'population' 0.52, 0.77, "
              "0.88, 0.91 (0.2: 0.03); Fig. 2b about 0, 0.02, 0.31, 0.69, 0.87. Scale-free, "
              "fixed cost per game, η = 0.55, 0.6, 0.65, 0.7: 'pair' 0, 0.09, 0.71, 0.88; "
              "'population' 0.27, 0.68, 0.92, 0.87; Fig. 2a about 0.08, 0.43, 0.78, 0.95. "
              "Regular ring with two neighbours on each side, η = 0.7, 0.75, 0.8: 'pair' 0, 0, "
              "0.98; 'population' 0, 0.89, 0.98; Fig. 2 about 0.75, 1, 1 (and 0 at 0.65). So "
              "'pair' gives the curve of Fig. 2b and, within the uncertainty, that of Fig. 2a, "
              "and the ordering the paper is about (regular, then scale-free per game, then "
              "scale-free per individual) holds with both; the regular curve is not reproduced: "
              "the change is 0.05 to 0.1 higher in η than published with either reading, and the "
              "results are not robust to the form of M as the source says. The text's 'Cs "
              "survive extinction for values of η about 0.25' does not agree with its own "
              "Fig. 2b (0 at 0.25); none of these numbers is asserted by a test except the "
              "ordering. See REGISTRY_ISSUES 19.B.1. Other points: only the synchronous update "
              "the Methods define is implemented, not the other dynamics the text calls "
              "equivalent (asynchronous, birth-death, death-birth, mutations). The source's "
              "scale-free graphs are Barabási-Albert graphs, and the numbers above are for "
              "graphs with attachment in proportion to the degree; on the graphs of this "
              "package's generator of that name, whose hubs are smaller, cooperators did worse "
              "with a fixed cost per individual (η = 0.4, 'pair': 0.18 against 0.73). A "
              "run ends early when no node has a better-paid neighbour of the other strategy "
              "(the source runs a fixed number of generations; nothing could change after that "
              "point). The share reported as average_cooperator_fraction is the mean over the "
              "last 2,000 generations run. Link weights are ignored. The exact M needs work "
              "that grows with the number of pairs of nodes two steps apart; networks for which "
              "it would exceed 4 x 10^8 operations are refused.",
    ),
    analytic=("public_goods_payoffs", "public_goods_pair_bound", "public_goods_renormalised_factor",
              "public_goods_star_payoffs", "public_goods_star_threshold",
              "public_goods_double_star_thresholds", "public_goods_all_cooperator_wealth"),
    verification=(
        _T + "test_public_goods_payoffs_match_the_methods_equation",
        _T + "test_public_goods_fixed_cost_per_game_gives_the_methods_incomes",
        _T + "test_public_goods_star_matches_the_supplement",
        _T + "test_public_goods_double_star_thresholds_of_the_supplement",
        _T + "test_public_goods_wealth_when_everybody_cooperates",
        _T + "test_public_goods_pair_normalisation_is_the_largest_possible_difference",
        _T + "test_public_goods_one_generation_matches_exact_probabilities",
        _T + "test_public_goods_run_ends_when_nobody_can_gain_by_copying",
        _T + "test_public_goods_regular_graph_does_not_depend_on_the_cost_model",
        _T + "test_public_goods_diversity_promotes_cooperation",
    ),
)

SPATIALGAMES_SPECS = (NETWORK_PUBLIC_GOODS,)

BLOCKED_SPATIALGAMES: dict[str, str] = {
    "PM-055": "Spatial prisoner's dilemma: the registry's source (Nowak and May, 'Evolutionary games "
              "and spatial chaos', Nature 359, 826-829 (1992)) could not be read. The publisher's "
              "page shows the abstract only (the article is behind a paywall) and OpenAlex and "
              "Semantic Scholar list no open copy. The first author's publication pages at "
              "ped.fas.harvard.edu, which list a PDF of the paper, answered plain requests with "
              "'Access Denied' (HTTP 403). Web searches found one further copy, a PDF in a "
              "third party's code repository; the permission system of the build session refused "
              "the download, and it was not attempted by other means. Nothing was implemented and "
              "no other text (the 1993 companion paper, reviews) was used; see REGISTRY_ISSUES "
              "19.B.2.",
    "PM-302": "Fictitious play: the registry's source (Monderer and Shapley, 'Fictitious play "
              "property for games with identical interests', Journal of Economic Theory 68, "
              "258-265 (1996)) could not be read. The publisher's site answered a plain request "
              "with HTTP 403 and an automated-access check; OpenAlex and Semantic Scholar list no "
              "open copy. The first author's own copy (ie.technion.ac.il/~dov/, linked from the "
              "Wikipedia article on fictitious play) could not be reached: the connection was "
              "closed on three attempts and a fetch tool got HTTP 503; the archived snapshot of "
              "that file and the CiteSeerX copy the registry's access list points to were not "
              "reachable from the build session either. Nothing was implemented and no other "
              "text was used; see REGISTRY_ISSUES 19.B.3.",
}
