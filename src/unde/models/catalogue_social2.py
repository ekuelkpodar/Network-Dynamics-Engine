"""Spec of the cultural market model (PM-270) and the reasons why the
collaborative edit-conflict model (PM-315) and structural-diversity contagion
(PM-269) are blocked.

Kept in a module of their own; :mod:`unde.models.catalogue` lists them with
the others.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, PopularityMarketRule, SourceRef

_V = "tests/verification/test_batch10_social2.py::"

CULTURAL_MARKET = ModelSpec(
    id="PM-270", name="Cultural market model", engine="E1",
    summary="Listeners try songs one at a time. A song is tried more often the more appealing its title, "
            "the better its place on the screen and the more often it has been downloaded already; once "
            "tried, it is downloaded according to its quality alone. Visible download counts make the "
            "market more unequal and its winners harder to predict.",
    rule=PopularityMarketRule(items="songs", worlds="worlds", trials="listens", signal="alpha",
                              appeal="appeal", quality="quality", availability="availability",
                              condition="condition"),
    params=(
        ParamSpec(name="alpha", symbol="α", source_symbol="alpha", lower=0.0,
                  meaning="weight of a song's appeal against its download count when a song is picked: "
                          "the larger, the weaker the social signal (above 0)",
                  default=200.0, default_origin="source",
                  default_reason="Table 1: Experiment 2 (songs in one column), alpha = 200, the best fit "
                                 "found by the authors; Experiment 1 (a grid): 900"),
        ParamSpec(name="condition", symbol="", kind="choice", choices=("social", "independent"),
                  meaning="'social': download counts are visible, enter the chance of being tried and "
                          "order the songs; 'independent': they are not, and songs are shown in random "
                          "order",
                  default="social", default_origin="source",
                  default_reason="'Model Description': the model of the social influence worlds; the "
                                 "independent condition is the comparison ('Inequality and "
                                 "Unpredictability')"),
        ParamSpec(name="songs", symbol="S", source_symbol="S", lower=2.0,
                  meaning="number of songs (a whole number)",
                  default=48.0, default_origin="source", default_reason="Introduction: 48 songs"),
        ParamSpec(name="worlds", symbol="W", source_symbol="W", lower=1.0,
                  meaning="number of separate worlds with the same songs (a whole number); "
                          "unpredictability compares them and is 0 with one world",
                  default=8.0, default_origin="source",
                  default_reason="'Inequality and Unpredictability': eight simulated worlds"),
        ParamSpec(name="listens", symbol="", lower=1.0,
                  meaning="number of listens in each world, after which the run ends (a whole number)",
                  default=2500.0, default_origin="source",
                  default_reason="Results: 2500 listens per world in Experiment 2 (2700 in Experiment 1)"),
        ParamSpec(name="appeal", symbol="A", source_symbol="A_i", kind="vector", lower=0.0,
                  meaning="appeal of each song's title: one number per song, or one number for all; "
                          "scaled to sum to 1",
                  default=(1.0,), default_origin="chosen",
                  default_reason="the source takes the appeals from the listen counts of the MusicLab "
                                 "experiment and does not print them (they appear only as points in "
                                 "Fig. 1); equal appeal is the case in which no song is favoured"),
        ParamSpec(name="quality", symbol="q", source_symbol="q_i", kind="vector", lower=0.0, upper=1.0,
                  meaning="quality of each song, the probability that a listen ends in a download: one "
                          "number per song, or one number for all",
                  default=(0.4,), default_origin="chosen",
                  default_reason="the source takes the qualities from the experiment's data and does not "
                                 "print them (points in Fig. 1); 0.4 for every song is the market's "
                                 "overall ratio in the source, about 1000 downloads in 2500 listens "
                                 "(Results)"),
        ParamSpec(name="availability", symbol="V", source_symbol="V", kind="vector", lower=0.0,
                  meaning="availability of each place on the screen, first place first: one number per "
                          "place, or one number for all (above 0)",
                  default=(1.0,), default_origin="chosen",
                  default_reason="the source measures availability from the experiment's data and shows "
                                 "it only as a bar chart (Fig. 2); equal availability means that the "
                                 "place of a song has no effect"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1371/journal.pone.0033785",
        implemented_from="Krumme, Cebrian, Pickard, Pentland, 'Quantifying Social Influence in an Online "
                         "Cultural Market', PLoS ONE 7(5), e33785 (2012); the published open-access "
                         "article",
        url="https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0033785&type=printable",
        read="full",
        locations="Results: appeal A_i = l_i / sum of l_k, quality q_i = D_i / l_i, availability by "
                  "position, 2700 and 2500 listens and about 1000 downloads per world; 'Model "
                  "Description: Pólya Urn': the two steps, the sampling probability "
                  "V_i (D_i + alpha A_i) / sum over songs, download with probability q_i; 'Inequality "
                  "and Unpredictability': the Gini coefficient, the unpredictability, eight worlds, "
                  "the independent condition V_i A_i / sum; Table 1; 'Long-run Dynamics'",
        notes="The whole article was read; its supporting figures S1 to S4 were not obtained (their "
              "captions are in the article). The paper's own numbers (Table 1, Figs. 4 and 5, the "
              "long-run values) were computed with appeals, qualities and availabilities taken from "
              "the MusicLab data, which the paper does not print; the data archive it names did not "
              "answer plain requests. So none of the paper's numbers could be attempted, and none is "
              "asserted; the model is checked against exact calculations instead (REGISTRY_ISSUES "
              "13.D.1). Three things the source leaves open were decided here: songs with equal "
              "download counts keep their order (a song moves up only past songs with fewer "
              "downloads), the order before the first download is random, and in the independent "
              "condition the random order is drawn anew for every listen. None of them matters while "
              "every place is equally available. Not implemented: Experiment 1 (a grid of songs), "
              "because the source does not say where a song is placed in the grid. The registry row "
              "claims a static network; the source has none.",
    ),
    analytic=("market_sampling_probabilities", "market_social_weight", "market_download_moments_polya",
              "market_download_moments_independent"),
    verification=(
        _V + "test_cultural_market_matches_exact_small_case",
        _V + "test_cultural_market_independent_condition_matches_exact_small_case",
        _V + "test_cultural_market_is_a_polya_urn_when_every_listen_downloads",
        _V + "test_cultural_market_independent_downloads_are_binomial",
        _V + "test_cultural_market_measures_match_hand_calculation",
        _V + "test_cultural_market_social_signal_raises_inequality_and_unpredictability",
    ),
    notes="One step of the run is as many listens as there are songs, in every world; the time axis "
          "counts listens per world. Inequality is the Gini coefficient of a world's download counts, "
          "averaged over the worlds; unpredictability is the mean over songs of the mean absolute "
          "difference of a song's market share between two worlds (both as defined in the source).",
)

SOCIAL2_SPECS = (CULTURAL_MARKET,)

BLOCKED_SOCIAL2: dict[str, str] = {
    "PM-315": "Collaborative edit-conflict model: the registry's source (Török, Iñiguez, Yasseri, San Miguel, "
              "Kaski, Kertész, Phys. Rev. Lett. 110, 088701 (2013); read in full with its supplement as "
              "arXiv:1207.4914v2) starts its simulations from the groups that bounded-confidence "
              "dynamics with tolerance 0.2 forms out of uniformly random opinions, and says these are "
              "'one large mainstream and two small extremist groups', the mainstream at 1/2. Simulated "
              "as stated (300 to 3000 agents) that start gives two large groups of about half the "
              "agents each, at 0.27 and 0.73, and a handful of agents elsewhere. From it the paper's "
              "central result does not appear: at the parameters of its regime I (medium tolerance "
              "0.075, convergence 0.2), where the paper reports a relaxation time that grows "
              "exponentially with the number of agents, 28 of 30 runs reached consensus within 5000 "
              "steps, typically after about 250 steps for 300, 1000 and 3000 agents alike. With a "
              "hand-built start of three groups the same interaction rules do give the three regimes, "
              "but the sizes and positions of the groups are not in the paper and would be ours. Also "
              "open: the order of the two kinds of interaction within a time step and when the groups "
              "count as formed. Nothing is implemented; see REGISTRY_ISSUES 13.D.2.",
    "PM-269": "Structural-diversity contagion: the registry's source (Ugander, Backstrom, Marlow, "
              "Kleinberg, PNAS 109(16), 5962-5966 (2012)) could not be read in full: the publisher's "
              "page refused automated access (HTTP 403 at pnas.org), PubMed Central (PMC3341012) "
              "gives out no full text for it through its interfaces, and no preprint was found on "
              "arXiv. The abstract, and answers of a summarising page reader about the PubMed Central "
              "page, describe an analysis of Facebook recruitment and engagement data with no "
              "simulation rule and with conversion rates shown only in figures, so the adoption "
              "probabilities the registry row asks for would in any case not come from this paper. "
              "Nothing is implemented; see REGISTRY_ISSUES 13.D.3.",
}
