"""Specifications of Axelrod's culture model (PM-050, engine E1),
absolute-threshold ("complex") contagion (PM-021, engine E2) and Schelling's
segregation model on a board (PM-113, engine E12).  They are listed in
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ActivationRule, FeatureCopyRule, ModelSpec, ParamSpec, RelocationRule, SourceRef

_T = "tests/verification/test_batch16_culture.py::"

AXELROD = ModelSpec(
    id="PM-050", name="Axelrod culture model", engine="E1",
    summary="Every site holds a culture: a list of features, each with one of several traits. A site "
            "takes over one trait of a neighbour with a probability equal to the share of features "
            "the two already have in common. Neighbours grow alike, yet the process can stop with "
            "several regions that share nothing with their neighbours.",
    rule=FeatureCopyRule(features="features", traits="traits"),
    params=(
        ParamSpec(name="features", symbol="F", lower=1.0,
                  meaning="number of cultural features of every site (whole number)",
                  default=5.0, default_origin="source",
                  default_reason="Axelrod 1997, 'The model' and Fig. 1: 'five cultural features and 10 "
                                 "traits per feature' (the sample run)"),
        ParamSpec(name="traits", symbol="q", lower=1.0,
                  meaning="number of alternative traits of every feature (whole number)",
                  default=10.0, default_origin="source",
                  default_reason="Axelrod 1997, 'The model' and Fig. 1: 'five cultural features and 10 "
                                 "traits per feature' (the sample run)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1177/0022002797041002001",
        implemented_from="R. Axelrod, 'The Dissemination of Culture: A Model with Local Convergence and "
                         "Global Polarization', Journal of Conflict Resolution 41(2), 203-226 (1997): the "
                         "published article, as the scan on the author's page at the University of "
                         "Michigan (25 page images, no text layer; all pages read)",
        url="http://www-personal.umich.edu/~axe/research/Dissemination.pdf",
        read="full",
        locations="'The model': the two steps of an event and footnote 4 (the symbolic statement used "
                  "here); Table 1 and its worked example; the note that only the active site changes; "
                  "footnote 5 (one event at a time). 'The emergence of regions of shared culture': "
                  "definition of a region, when no further change is possible, stable regions. Table 2 "
                  "(average number of stable regions, 10 x 10 sites, 10 runs per cell), the 100-run "
                  "statistics for 5 features and 10 traits, Fig. 2 (territory size), Table 3 (dialects), "
                  "'Cultural zones' with footnote 9 and footnote 10, Fig. 3, the times to stability for "
                  "32 x 32 and 50 x 50 sites, footnote 13 (two traits per feature)",
        notes="The rule is stated in full. The source's territory is a square grid with sides and "
              "corners (interior sites have four neighbours); here any undirected network can be given "
              "and unde.graphs.lattice([10, 10], periodic=False) is the source's 10 x 10 territory. Its "
              "neighbourhoods of 8 and 12 sites have no generator here. Table 2 is reproduced within "
              "the sampling error of its ten runs per cell (measured over 200 runs: 1.04, 4.08, 19.27 / "
              "1.00, 1.04, 1.52 / 1.00, 1.00, 1.04 against 1.0, 3.2, 20.0 / 1.0, 1.0, 1.4 / 1.0, 1.0, "
              "1.2), and Fig. 2 in its shape (5 features, 15 traits: 22.2 regions at 12 x 12, 9.2 at "
              "32 x 32, 4.7 at 50 x 50; the source: about 23, about 10, about 6). Time to stability "
              "for 32 x 32 sites: 8,658 events per site (standard error 375, 40 runs) against the "
              "source's 10,036; for 50 x 50: 27,177 (10 runs) against 25,900 (docs/REGISTRY_ISSUES.md "
              "19.A.1). Cultural drift and the other extensions of the source's last section are not "
              "implemented; the source does not define them. The registry lists an adaptive substrate; "
              "the source has fixed sites only.",
    ),
    analytic=("shared_feature_probability",),
    verification=(
        _T + "test_culture_matches_the_exact_chain_on_three_sites",
        _T + "test_culture_dialect_boundary_walk_of_table_3",
        _T + "test_culture_stable_regions_of_table_2",
        _T + "test_culture_runs_end_stable_and_two_traits_leave_at_most_two_cultures",
    ),
)

COMPLEX_CONTAGION = ModelSpec(
    id="PM-021", name="Absolute-threshold contagion", engine="E2",
    summary="A node becomes active once at least a of its neighbours are active, whatever its "
            "number of neighbours, and stays active. With a = 1 one contact is enough (a simple "
            "contagion); with a of 2 or more the contagion needs several sources and spreads only "
            "where neighbourhoods overlap.",
    rule=ActivationRule(mechanism="threshold", influence="inverse-in-degree", thresholds="parameter",
                        threshold_param="a", threshold_counts=True, seed_neighbours_param="seeding"),
    params=(
        ParamSpec(name="a", symbol="a", kind="scalar-or-node-vector", lower=1.0,
                  meaning="number of active neighbours a node needs to become active (whole number); "
                          "one number for all nodes or one per node",
                  default=2.0, default_origin="source", source_symbol="a",
                  default_reason="Centola & Macy 2007: the 'minimally complex contagion', a = 2 "
                                 "(Fig. 2; middle line of Fig. 3, threshold 2/8)"),
        ParamSpec(name="seeding", symbol="", kind="choice", choices=("node-and-neighbours", "node"),
                  meaning="what is active at the start: every initially chosen node together with all "
                          "its neighbours, or the chosen nodes alone",
                  default="node-and-neighbours", default_origin="source",
                  default_reason="Centola & Macy 2007, p. 719: 'With higher thresholds, a focal node was "
                                 "randomly selected and then that node plus its neighbors were activated'; "
                                 "'node' is their seeding of simple contagions (a = 1)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1086/521848",
        implemented_from="D. Centola, M. Macy, 'Complex Contagions and the Weakness of Long Ties', "
                         "American Journal of Sociology 113(3), 702-734 (2007): the published article "
                         "(33 pages), from the first author's research group's page; all of it read "
                         "(figures 3 to 5 from their captions and the text, not as images)",
        url="https://ndg.asc.upenn.edu/wp-content/uploads/2016/04/Centola-Macy-2007-AJS.pdf",
        read="full",
        locations="'Effects of long ties on a ring lattice': thresholds as a number a of activated "
                  "neighbours (t = a/z), assumptions 1-6, bridge widths Eqs. (1)-(4), redundancy "
                  "Eqs. (5)-(6) and the limit a <= z/2 on a ring. 'Long ties on higher dimensional "
                  "networks': Moore lattices, footnote 15 (upper limit a_c = 2r^2 + 1), the seeding and "
                  "the order of updating (p. 719 and footnote 16), Figs. 3-5 with footnote 18. 'Tests "
                  "for robustness' read, not implemented",
        notes="The activation rule is stated in full. Two things differ from the source's "
              "simulations. (1) Order of updating: the source takes the inactive nodes one at a time "
              "in random order (N such updates are one round); this engine activates in synchronous "
              "rounds, as for PM-020. The final active set is the same for any order because "
              "activation is monotone (tested), so cascade sizes and frequencies are the source's; "
              "the number of rounds is not its number of time steps. (2) The networks: the source "
              "rewires a Moore lattice by a degree-preserving method it describes only by reference "
              "(Maslov and Sneppen 2002); no generator for it is in this library. Reproduced exactly: "
              "the limit a <= z/2 on ring lattices and a_c = 2r^2 + 1 on Moore lattices (r = 1, 2, 3). "
              "Reproduced in kind, with a rewiring written for the test: cascades reach either "
              "everything or almost nothing, propagation first speeds up and then fails abruptly as "
              "ties are randomised, sooner for a = 3 than for a = 2. Not reproduced: the critical "
              "shares of rewired ties of Fig. 5 (about 0.1 for a = 2 and 0.03 for a = 3, z = 8, "
              "N = 40,000); measured here between 0.5 and 0.6 and at about 0.15 "
              "(docs/REGISTRY_ISSUES.md 19.A.2). The robustness variants of the source (random and "
              "changing thresholds, probabilistic activation, unequal influence, weak random ties) "
              "are not implemented, except that a may be given per node. The registry describes the "
              "row as bootstrap percolation and lists multilayer and higher-order substrates; the "
              "source has neither, and only static networks are implemented.",
    ),
    analytic=("ring_bridge_redundancy", "moore_lattice_critical_threshold"),
    verification=(
        _T + "test_contagion_on_ring_lattices_passes_up_to_half_the_degree",
        _T + "test_contagion_on_moore_lattices_stops_above_2r2_plus_1",
        _T + "test_contagion_final_set_is_the_closure_whatever_the_order",
        _T + "test_contagion_fails_abruptly_when_ties_are_randomised",
    ),
)

SCHELLING = ModelSpec(
    id="PM-113", name="Schelling segregation", engine="E12",
    summary="Two groups live on a board with some vacant squares. An individual that has fewer "
            "neighbours of its own group than it wants moves to the nearest vacant square where it "
            "has enough. Mild demands (not to be in a minority among one's neighbours) end in far "
            "more separation than anybody asked for.",
    rule=RelocationRule(rows="rows", columns="columns", vacant="vacant", second_share="second_share",
                        min_like="min_like", order="order"),
    params=(
        ParamSpec(name="rows", symbol="", lower=1.0,
                  meaning="number of rows of the board (whole number)",
                  default=13.0, default_origin="source",
                  default_reason="Schelling 1971, 'Area distribution': 'There are 13 rows, 16 columns, "
                                 "208 squares' (Fig. 7 and all later boards)"),
        ParamSpec(name="columns", symbol="", lower=1.0,
                  meaning="number of columns of the board (whole number)",
                  default=16.0, default_origin="source",
                  default_reason="Schelling 1971, 'Area distribution': 'There are 13 rows, 16 columns, "
                                 "208 squares' (Fig. 7 and all later boards)"),
        ParamSpec(name="vacant", symbol="", lower=0.0, upper=1.0,
                  meaning="share of the squares left vacant; the number of individuals is the rest, "
                          "rounded",
                  default=0.3, default_origin="source",
                  default_reason="Schelling 1971, p. 158: 'blank spaces usually equal to about 30% of the "
                                 "total'; p. 154: '25% to 30% vacancies allows fair freedom of movement'. "
                                 "Fig. 7 itself has 70 vacant squares of 208 (0.337)"),
        ParamSpec(name="second_share", symbol="", lower=0.0, upper=1.0,
                  meaning="share of the individuals that belong to the second group (rounded to a "
                          "whole number of individuals)",
                  default=0.5, default_origin="source",
                  default_reason="Schelling 1971, p. 155: 'equal numbers of stars and zeros distributed at "
                                 "random among the squares' (the first experiment)"),
        ParamSpec(name="min_like", symbol="", kind="vector", lower=0.0, upper=8.0,
                  meaning="eight whole numbers: entry k is the number of neighbours of its own group "
                          "that an individual with k neighbours (k = 1 to 8) wants. An individual with "
                          "fewer is discontent; one with no neighbours at all is content",
                  default=(1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0), default_origin="source",
                  default_reason="Schelling 1971, p. 155: 'a universal demand that no fewer than half of "
                                 "one's neighbors be of the same color', written out for 1 to 8 "
                                 "neighbours (p. 155: 'there are eight denominators and therefore eight "
                                 "numerators'). Fig. 11 ('about one-third') is 1, 1, 1, 1, 2, 2, 2, 2"),
        ParamSpec(name="order", symbol="", kind="choice", choices=("rows", "centre", "random"),
                  meaning="order in which the discontent take their turns in a round: row by row from "
                          "the upper left, from the centre of the board outwards, or in random order",
                  default="rows", default_origin="chosen",
                  default_reason="the source followed no exact order ('all done by hand and eye'); it "
                                 "names 'working generally from the upper left corner downward and to "
                                 "the right' (Fig. 8) and 'from the center outwards' (Fig. 9). The "
                                 "three orders give the same averages here (see the notes)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1080/0022250x.1971.9989794",
        implemented_from="T. C. Schelling, 'Dynamic models of segregation', Journal of Mathematical "
                         "Sociology 1, 143-186 (1971): a scan of the published article on a course page "
                         "of the Statistics Department, University of California, Berkeley; pp. 143-175 "
                         "read as page images",
        url="https://www.stat.berkeley.edu/~aldous/157/Papers/Schelling_Seg_Models.pdf",
        read="sections",
        locations="pp. 143-166 in full: 'Spatial proximity model', 'Linear distribution' and its "
                  "variations (read, not implemented), 'Area distribution' pp. 154-158 (board, "
                  "neighbourhood, vacancies, rule of movement, distance, order of moves, Figs. 7-10 and "
                  "their neighbour counts), 'Intensity of demand' with Fig. 11 and its footnote, "
                  "'Unequal demands', 'Unequal numbers', 'Population densities', 'Size of neighborhood', "
                  "'Congregationist' and 'Integrationist preferences'. 'Bounded-neighborhood model' "
                  "pp. 167-175 read (a different model without locations, not implemented); pp. 176-186 "
                  "(the rest of that model and 'tipping') not read",
        notes="Not the authors' own copy: the source is closed at the publisher and this scan of the "
              "printed article is on a university course page. "
              "The source did its experiments by hand and leaves four things open, decided here: the "
              "order of moves (a parameter); which of several nearest satisfactory squares is taken "
              "(one at random); what a discontent individual does when no vacant square satisfies it "
              "(it stays); and whether an individual without any neighbour is content (it is). With "
              "200 or more random boards each, the three orders, taking the first instead of a random "
              "nearest square, and counting an individual without neighbours as discontent all give "
              "the same averages (0.78), so the results do not rest on these choices. "
              "Against the source: with the demand for half, the share of neighbours of one's own "
              "group ends at 0.78 on average (a ratio of 3.6 to 1; the source: 'upwards of four to "
              "one', Fig. 9: 5/6 and 4/5) and 39% have no neighbour of the other group (Fig. 9: 54 of "
              "138, 39%); with Fig. 11's demand of about one-third the ratio ends at 1.31 (the source: "
              "less than 1.5). Fig. 8 of the source (two-thirds without opposite neighbours) is more "
              "separated than any of 600 runs here (at most 54%), and the 5/6 of Fig. 9 is reached by "
              "1% of them. The printed Fig. 7 gives 138 "
              "individuals, 53% like neighbours for the zeros and 13 individuals without opposite "
              "neighbours, as the text says, but 28 and 24 discontent where the text says 25 and 18, "
              "and 48% like neighbours for the stars where it says 46 (docs/REGISTRY_ISSUES.md "
              "19.A.3). Not implemented: the linear model, different demands for the two groups, "
              "neighbourhoods of 24 squares, demands in absolute numbers and integrationist "
              "preferences, the bounded-neighbourhood model. The registry lists a static network; "
              "the source's model lives on a board with distances, so there is no network.",
    ),
    analytic=(),
    verification=(
        _T + "test_segregation_statistics_of_the_printed_fig_7",
        _T + "test_segregation_moves_on_hand_worked_boards",
        _T + "test_segregation_ends_as_the_source_reports",
        _T + "test_segregation_equilibrium_leaves_nobody_discontent",
    ),
)

CULTURE_SPECS = (AXELROD, COMPLEX_CONTAGION, SCHELLING)
BLOCKED_CULTURE: dict[str, str] = {}
