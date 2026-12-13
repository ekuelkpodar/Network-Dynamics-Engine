"""Spec of the knowledge barter model (PM-262) and the reasons why mutual
learning (PM-263) and the Santa Fe artificial stock market (PM-227) are
blocked.  They are added to :data:`unde.models.catalogue.SPECS` and
``BLOCKED``.
"""

from __future__ import annotations

from ..spec import AgentRule, ModelSpec, ParamSpec, SourceRef

_V = "tests/verification/test_e12_knowledge_barter.py::"

KNOWLEDGE_BARTER = ModelSpec(
    id="PM-262", name="Knowledge barter diffusion", engine="E12",
    summary="Every agent knows something about several subjects. Two linked agents trade knowledge only "
            "when each knows more than the other about some subject: each then learns part of what the "
            "other knows better. A few experts start far ahead in one subject each, and what they know "
            "spreads through the network by such trades.",
    rule=AgentRule(model="knowledge-barter"),
    params=(
        ParamSpec(name="alpha", symbol="α", source_symbol="alpha", lower=0.0, upper=1.0,
                  meaning="absorptive capacity: the share of the difference in knowledge that the agent "
                          "behind gains in a traded category (above 0)",
                  default=0.5, default_origin="source",
                  default_reason="Sec. 4: 'Parameter alpha ... is set to 0.5'"),
        ParamSpec(name="categories", symbol="K", source_symbol="K", lower=2.0,
                  meaning="number of categories of knowledge each agent holds (a whole number)",
                  default=5.0, default_origin="source",
                  default_reason="Sec. 4: 'a 5-category knowledge vector'"),
        ParamSpec(name="initial_max", symbol="", lower=0.0,
                  meaning="every knowledge level starts at a value drawn uniformly between 0 and this "
                          "number",
                  default=10.0, default_origin="source",
                  default_reason="Sec. 4: 'giving each category a uniformly drawn value between 0 and 10'"),
        ParamSpec(name="expert_share", symbol="", lower=0.0, upper=1.0,
                  meaning="share of the agents who start as experts in one category each (the number of "
                          "experts is this share of the agents, rounded)",
                  default=0.05, default_origin="source",
                  default_reason="Sec. 4: '25 experts hence 5% of the whole population' of 500 agents"),
        ParamSpec(name="expert_level", symbol="", lower=0.0,
                  meaning="knowledge level of an expert in its category at the start",
                  default=30.0, default_origin="source",
                  default_reason="Sec. 4: experts 'are endowed, in one knowledge category for each, with "
                                 "a component equal to 30'"),
        ParamSpec(name="meetings", symbol="T", source_symbol="T", lower=1.0,
                  meaning="number of meetings after which the run ends (a whole number); one meeting is "
                          "one random agent and one random link of that agent",
                  default=50000.0, default_origin="source",
                  default_reason="Sec. 4: 'A large number of meetings is considered (T = 50000)', 20 "
                                 "activations per link for the source's 2500 links"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.jedc.2003.04.002",
        implemented_from="Cowan and Jonard, 'Network Structure and the Diffusion of Knowledge', MERIT "
                         "(Maastricht) research memorandum dated 29 July 1999: the authors' working-paper "
                         "version of Journal of Economic Dynamics and Control 28, 1557-1575 (2004), same "
                         "title and authors",
        url="https://unu-merit.nl/publications/rmpdf/1999/rm1999-028.pdf",
        read="full",
        locations="Sec. 3.1.1: the ring of N agents with n nearest neighbours rewired link by link with "
                  "probability p; Sec. 3.1.2 and Fig. 2: path length, cliquishness, the small-world "
                  "region p in [0.005, 0.1]; Sec. 3.2: n(i, j), the condition n(i, j) n(j, i) != 0 "
                  "(Eq. 3), min{n(i, j), n(j, i)} categories each way, the gain "
                  "V + alpha (V' - V), random choice of categories when the two counts differ, "
                  "footnote 10 (a worked example), experts; Sec. 4: mean knowledge, its variance, "
                  "N = 500, n = 10, K = 5, levels uniform on 0 to 10, alpha = 0.5, T = 50000, 25 "
                  "experts at 30, a meeting is a random agent and a random one of his links, 40 "
                  "replications; Figs. 3 to 6; Sec. 4.4: the dis-similarity index",
        notes="The journal article could not be fetched (the publisher's page and the two repository "
              "copies listed for it answered with an automated-access check); the memorandum on the "
              "institute's own site was read in full. How it differs from the journal text is not "
              "known. The PDF's text layer is in a shifted encoding and its formulas carry no text; "
              "numbers and formulas were read from the rendered pages. Left open by the source and "
              "decided here: which agents are experts (drawn at random without regard to position) "
              "and in which category (in rotation, so that every category has the same number; the "
              "source says only that each category has a small number of experts). The placement "
              "matters: in a trial outside the engine, experts spaced evenly round the ring gave a mean "
              "knowledge of about 21.6 at p = 0.001 where random placement gave 17.2, and the "
              "published value (19.6) lies between the two. What reproduces: mean knowledge and its "
              "variance are both largest at an intermediate rewiring probability (Figs. 3 and 4), "
              "and the mean rises fastest on a random network at first while the small world "
              "overtakes it later (Fig. 5). What does not: the published levels. Over 40 runs each "
              "on the engine's Watts-Strogatz networks the mean knowledge after 50,000 meetings is "
              "17.7 at p = 0.001 (published about 19.6), 21.5 at 0.07 (22.0), 21.6 at 0.1 (21.8), "
              "21.5 at 0.2 (21.6) and 20.6 at p = 1 (20.0), so the maximum is flat between 0.07 and "
              "0.2 where the source has a peak at 0.06, and the variance runs from 56 to 75 where "
              "the source shows 63 to 73. None of "
              "the published levels is asserted (REGISTRY_ISSUES 16.B.1). The rewiring is not part "
              "of the model here: the run takes whatever network it is given, and the engine's "
              "Watts-Strogatz generator stands for the source's procedure. A run also ends when no "
              "linked pair can trade any more, which the source does not need (its runs are "
              "shorter). The registry row's key parameters are the rewiring probability (here a "
              "property of the network) and the absorptive capacity (alpha).",
    ),
    analytic=("barter_dominance_counts", "barter_equal_trade", "barter_activation_probability",
              "barter_activations_per_link", "barter_knowledge_ceiling"),
    verification=(
        _V + "test_trade_of_footnote_10",
        _V + "test_no_trade_without_a_double_coincidence_and_random_choice_of_categories",
        _V + "test_each_link_is_activated_as_often_as_derived",
        _V + "test_knowledge_only_rises_and_stays_below_the_ceiling",
        _V + "test_run_ends_when_no_linked_pair_can_trade",
        _V + "test_small_world_has_the_highest_mean_knowledge_and_variance",
    ),
    notes="The agents are the nodes of the network; the run's count is not used. One step of the run is "
          "as many meetings as there are agents, or a thousandth of all meetings if that is more (it "
          "only sets how often the series is recorded), and the time axis counts meetings. The variance is that of the agents' mean knowledge levels, "
          "which the source calls sigma.",
)

ORGANISATIONS_SPECS = (KNOWLEDGE_BARTER,)

BLOCKED_ORGANISATIONS: dict[str, str] = {
    "PM-263": "Mutual learning (March): the source (March, Organization Science 2(1), 71-87 (1991), its "
              "model section read in full) leaves rules of the simulation open (what the code does when the better "
              "individuals are evenly split or mostly hold no belief, and which knowledge score ranks "
              "individuals against the code: its text counts correct dimensions, its Fig. 5 and its "
              "'no knowledge' at the start imply correct minus incorrect). Read literally (correct "
              "dimensions, both updates at the same time, footnote 1) the simulation gives equilibrium "
              "knowledge 0.86 where Fig. 1 shows about 0.975 (p1 = 0.1, p2 = 0.9) and 0.66 to 0.69 "
              "where it shows 0.75 to 0.80 (p1 = 0.9), and with fast socialization a slow code does "
              "not come out ahead as the paper says it does. No reading tried gives Fig. 1. Built, "
              "measured and removed; see REGISTRY_ISSUES 16.B.2.",
    "PM-227": "Santa Fe artificial stock market: the source (LeBaron, Arthur, Palmer, Journal of "
              "Economic Dynamics and Control 23, 1487-1516 (1999), read in full) leaves rules of the "
              "simulation open (how the market clears when the trading limits bind, the budget, the "
              "starting prices, which price and dividend the condition bits use, the default rule's "
              "accuracy, how a mutated rule inherits accuracy, how rules are generalised). A literal "
              "reading, run as in the paper (25 runs of 260,000 periods for each learning speed), "
              "gives the direction of the time-series results (more kurtosis, volatility persistence "
              "and volume with fast learning) but not their size (excess kurtosis: median 2.3 against "
              "0.32; volume 0.98 against 0.71), and it reverses two results: agents use fewer "
              "technical-trading bits with fast learning than with slow, and the 500-period moving "
              "average predicts with the opposite sign. Built, measured and removed; see "
              "REGISTRY_ISSUES 16.B.3.",
}
