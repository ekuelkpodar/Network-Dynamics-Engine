"""Specs of three models from biology, all run by engine E4 without a network:
Ross-Macdonald transmission by mosquitoes (PM-163), the vaccination game
(PM-265) and the kinase signalling cascade (PM-312).

Kept in a module of their own; :mod:`unde.models.catalogue` lists them with
the others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_RM = "tests/verification/test_e4_ross_macdonald.py::"
_NOT_STATED = "the source states no numerical value for it. "
_FIG1 = ("Chosen together with the other defaults so that R0 is about 5, the value of the source's "
         "Fig. 1, and that the steady state is the one read from that figure (about 0.68 of the "
         "humans infected and 0.14 of the mosquitoes infectious)")

ROSS_MACDONALD = ModelSpec(
    id="PM-163", name="Ross–Macdonald vector-borne", engine="E4",
    summary="Mosquitoes pick up a pathogen by biting infected people and pass it on by biting "
            "others. Whether the infection persists depends on one number, R0, which grows with "
            "the number of mosquitoes per person, with the square of how often they bite and "
            "steeply with how long they live.",
    rule=OdeRule(system="ross-macdonald", variables=("x", "z")),
    params=(
        ParamSpec(name="m", symbol="m", meaning="number of mosquitoes per human", lower=0.0,
                  default=0.5, default_origin="chosen", default_reason=_NOT_STATED + _FIG1),
        ParamSpec(name="a", symbol="a", meaning="human blood feeding rate: bites on humans per "
                  "mosquito per day", unit="1/day", lower=0.0, default=0.3, default_origin="chosen",
                  default_reason=_NOT_STATED + _FIG1),
        ParamSpec(name="b", symbol="b", meaning="proportion of bites by infectious mosquitoes that "
                  "infect a human", lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason=_NOT_STATED + _FIG1),
        ParamSpec(name="c", symbol="c", meaning="probability that a mosquito becomes infected when it "
                  "bites an infected human (not used by the form 'aron-may')", lower=0.0, upper=1.0,
                  default=0.2, default_origin="chosen", default_reason=_NOT_STATED + _FIG1),
        ParamSpec(name="g", symbol="g", meaning="death rate of a mosquito; 1/g is its mean lifespan",
                  unit="1/day", lower=0.0, default=1.0 / 15.0, default_origin="chosen",
                  default_reason="not stated in the source. 1/15 per day (a lifespan of 15 days) is "
                                 "the value with which the formula for R0 gives every entry of the "
                                 "source's Table 2 to the printed digits (with m = λ/g as in its Box 8)"),
        ParamSpec(name="v", symbol="v", meaning="latent period of the pathogen in the mosquito "
                  "(extrinsic incubation period); used by the form 'smith-mckenzie' and by the "
                  "vectorial capacity", unit="day", lower=0.0, default=15.0, default_origin="source",
                  default_reason="Table 2 (columns v = 10 d, 15 d, 20 d). The choice of 15 among the "
                                 "three is ours: with g = 1/15 it gives e^(-g v) = 0.37, the largest "
                                 "share of infectious mosquitoes that fits Fig. 1"),
        ParamSpec(name="r", symbol="r", meaning="rate at which a human recovers from infection; 1/r "
                  "is the mean duration of an infection", unit="1/day", lower=0.0, default=0.005,
                  default_origin="chosen", default_reason=_NOT_STATED + _FIG1 + ". 1/r = 200 days "
                  "makes the epidemic of Fig. 1 (top left) take about two years"),
        ParamSpec(name="x0", symbol="x(0)", meaning="share of humans infected at the start of a run "
                  "that gives no initial values; no mosquito is infectious then", lower=0.0, upper=1.0,
                  default=0.001, default_origin="chosen",
                  default_reason="not stated in the source; a small share, so that the run shows an "
                                 "epidemic from its beginning as in Fig. 1 (top left)"),
        ParamSpec(name="form", symbol="", kind="choice",
                  choices=("smith-mckenzie", "aron-may", "anderson-may"), default="smith-mckenzie",
                  default_origin="chosen",
                  default_reason="the source says no canonical formulation exists and lists these "
                                 "forms in Box 7. 'smith-mckenzie' is the one whose threshold is the R0 "
                                 "formula of the source's main text, from which its equation for the "
                                 "inoculation rate is taken, and whose steady states fit Fig. 1",
                  meaning="equation for the infectious mosquitoes (Box 7 of the source): "
                          "'smith-mckenzie' dz/dt = a c x (e^(-g v) - z) - g z; 'aron-may' "
                          "dz/dt = a x (1 - z) - g z; 'anderson-may' dz/dt = a c x (1 - z) - g z"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1371/journal.ppat.1002588",
        implemented_from="Smith, Battle, Hay, Barker, Scott, McKenzie, 'Ross, Macdonald, and a theory "
                         "for the dynamics and control of mosquito-transmitted pathogens', PLoS "
                         "Pathogens 8(4), e1002588 (2012); the published article (open access)",
        url="https://doi.org/10.1371/journal.ppat.1002588", read="full",
        locations="Box 2: notation (m, a, b, c, g, v, r, x, z, the inoculation rate E = m a z, the "
                  "force of infection h = m a b z, the stability index S = a/g); Box 7: the four "
                  "'Ross-Macdonald style' models; main text: R0 = m a^2 b c e^(-g v) / (g r), the "
                  "vectorial capacity V = m a^2 e^(-g v) / g, the critical mosquito density "
                  "g r / (a^2 b c e^(-g v)), the equation (1/g) dE/dt = c x (V - S E) - E, and the "
                  "consensus assumptions; Box 8; Table 2 (effect sizes); Fig. 1 and its caption",
        notes="The source is a historical review, read in full (text, boxes, tables and both "
              "figures; the bibliography and the supplement Text S1 were not read). It states that "
              "'no canonical mathematical formulation exists' and lists, in Box 7, four models "
              "published under the name. The three that are ordinary differential equations are "
              "implemented and selected with the parameter 'form'. The fourth, the delay differential "
              "equation of Aron and May that the source calls 'perhaps the best simple "
              "implementation', is not: engine E4 has no equations with delay. Its steady state is "
              "that of the form 'smith-mckenzie' with c = 1. The historical models of Boxes 3-6 "
              "(difference equations, models in numbers of humans and mosquitoes, Macdonald's "
              "superinfection) are not implemented. The source gives no parameter values except "
              "v in Table 2 and R0 = 5 in Fig. 1; all other defaults are ours and say so. The "
              "registry lists static and multilayer networks as substrates; every model in the "
              "source is for one well-mixed population of humans and one of mosquitoes, so the "
              "model runs without a network.",
    ),
    analytic=("ross_macdonald_r0", "ross_macdonald_vectorial_capacity", "ross_macdonald_critical_density",
              "ross_macdonald_endemic"),
    verification=(
        _RM + "test_ross_macdonald_matches_independent_integration",
        _RM + "test_ross_macdonald_threshold_is_r0",
        _RM + "test_ross_macdonald_inoculation_rate_follows_the_sources_equation",
        _RM + "test_ross_macdonald_effect_sizes_of_table_2",
        _RM + "test_ross_macdonald_steady_states_of_figure_1",
    ),
    notes="Runs without a network. Time is in days. Initial values, if given, are the share of "
          "humans infected and the share of mosquitoes infectious. There is no randomness.",
)

_VG = "tests/verification/test_e4_vaccination_game.py::"

VACCINATION_GAME = ModelSpec(
    id="PM-265", name="Vaccination game", engine="E4",
    summary="Parents weigh the risk of a vaccine against the risk of the disease. The more "
            "children are vaccinated, the smaller the risk of catching the disease, so the less "
            "reason to vaccinate: left to individual choice, uptake settles below the level that "
            "would eliminate the disease.",
    rule=OdeRule(system="vaccination-sir", variables=("S", "I")),
    params=(
        ParamSpec(name="R0", symbol="R₀", meaning="basic reproductive ratio: secondary cases caused by "
                  "one case in a fully susceptible population", lower=0.0, default=10.0,
                  default_origin="source",
                  default_reason="Figs. 1-3 show R0 = 2, 5, 10 and 20, and the text gives R0 ~ 5-20 for "
                                 "childhood diseases; the choice of 10 among them is ours"),
        ParamSpec(name="r", symbol="r", meaning="perceived relative risk: perceived risk of harm from "
                  "the vaccine divided by the perceived risk of harm from an infection (r = r_v / r_i)",
                  lower=0.0, default=0.1, default_origin="source",
                  default_reason="Fig. 2 caption: 'For this figure, r = 0.1'"),
        ParamSpec(name="f", symbol="f", meaning="mean infectious period as a fraction of the mean "
                  "lifetime (f = µ/γ)", lower=0.0, default=0.001, default_origin="chosen",
                  default_reason="the source gives only the bound 'for childhood diseases, f < 0.001'; "
                                 "the bound itself is used. f does not enter the equilibrium of the "
                                 "game (Eq. 15), only how fast the epidemic model settles"),
        ParamSpec(name="uptake", symbol="", kind="choice", choices=("equilibrium", "given"),
                  default="equilibrium", default_origin="chosen",
                  default_reason="the uptake the source's game predicts (Eq. 17) is the subject of "
                                 "the paper",
                  meaning="share of newborns vaccinated: 'equilibrium' is the stable outcome of the "
                          "game for the relative risk r (P* of Eq. 17, or 0 when the vaccine seems too "
                          "risky), 'given' is the value of the parameter p"),
        ParamSpec(name="p", symbol="p", meaning="share of newborns vaccinated when uptake is 'given'",
                  lower=0.0, upper=1.0, default=0.0, default_origin="chosen",
                  default_reason="only used with uptake = 'given'; 0 (nobody vaccinated) is the case "
                                 "the source uses as its reference (the risk π₀)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.0403823101",
        implemented_from="Bauch, Earn, 'Vaccination and the theory of games', Proc. Natl. Acad. Sci. "
                         "USA 101, 13391-13394 (2004); the authors' manuscript 'revised for "
                         "Proceedings of the National Academy of Sciences, 16 July 2004' as deposited "
                         "in the repository of the University of Guelph (17 pages)",
        url="http://hdl.handle.net/10214/14336", read="full",
        locations="Eqs. 1-6: payoff and payoff gain; Eqs. 7-11: the SIR model with vaccination of "
                  "newborns and its dimensionless form; Eq. 12: critical coverage; Eqs. 13-14: endemic "
                  "state; Eq. 15: probability of eventual infection; Eqs. 16-18: the equilibrium P* "
                  "and the risk beyond which nobody vaccinates; Table 1: payoff gains after a change "
                  "of perceived risk; Appendix: uniqueness and convergent stability; captions of "
                  "Figs. 1-3",
        notes="Read in full from the authors' manuscript, not the journal's pages (the publisher and "
              "PubMed Central refused automated access), so equation numbers are the manuscript's. "
              "The source's game is static: it derives which uptake is stable and never lets uptake "
              "change in time. What runs here is its epidemic model (Eqs. 10-11) at a fixed uptake, "
              "by default the stable one; the game itself is in unde.analytic. Models in which "
              "uptake follows the payoff in time are in later papers and are not implemented. The "
              "manuscript defines the dimensionless time as τ = t/γ; its Eqs. 10-11 follow from "
              "Eqs. 7-8 with τ = γ t, time in mean infectious periods, which is what is used. The "
              "source gives no initial state (it analyses steady states only): a run starts from "
              "the endemic state without vaccination, as if vaccination at the chosen uptake began "
              "at time 0 (our choice). The registry lists a static network as substrate; the source "
              "treats one well-mixed population and names spread of risk perception 'through social "
              "networks' as future work, so the model runs without a network.",
    ),
    analytic=("vaccination_critical_coverage", "vaccination_infection_probability",
              "vaccination_equilibrium_uptake", "vaccination_endemic_state", "vaccination_payoff_gain",
              "vaccination_risk_change"),
    verification=(
        _VG + "test_vaccination_matches_the_dimensional_equations",
        _VG + "test_vaccination_settles_on_the_endemic_state",
        _VG + "test_vaccination_equilibrium_is_the_stable_strategy",
        _VG + "test_vaccination_payoff_gains_of_table_1",
        _VG + "test_vaccination_risk_thresholds",
    ),
    notes="Runs without a network. Time is in mean infectious periods. Initial values, if given, "
          "are the susceptible and the infectious share. There is no randomness.",
)

_KC = "tests/verification/test_e4_kinase_cascade.py::"
_CONC = "'Assumed Concentrations and Km Values': "
_NM = "nM"

KINASE_CASCADE = ModelSpec(
    id="PM-312", name="Kinase signalling cascade", engine="E4",
    summary="Three enzymes in a chain, each switched on by the one before it and switched off by "
            "an opposing enzyme. A gradual rise of the input turns the last enzyme on abruptly, "
            "like a switch, although no single step is switch-like.",
    rule=OdeRule(system="kinase-cascade", variables=("concentration",)),
    params=(
        ParamSpec(name="E1_tot", symbol="E1_tot", meaning="input: total concentration of the enzyme "
                  "that activates the first kinase", unit=_NM, lower=0.0, default=0.01,
                  default_origin="chosen",
                  default_reason="the source varies the input 'over a wide range' and states no single "
                                 "value. 0.01 nM lies in the range of its Fig. 2B (read as micromolar: "
                                 "10^-6 to 10^-1); there the last kinase is mostly on while the first "
                                 "is hardly activated"),
        ParamSpec(name="KKK_tot", symbol="KKK_tot", meaning="total concentration of the first kinase "
                  "(MAPKKK)", unit=_NM, lower=0.0, default=3.0, default_origin="source",
                  default_reason=_CONC + "MAPKKK 3 nM"),
        ParamSpec(name="KK_tot", symbol="KK_tot", meaning="total concentration of the second kinase "
                  "(MAPKK)", unit=_NM, lower=0.0, default=1200.0, default_origin="source",
                  default_reason=_CONC + "MAPKK 1.2 µM"),
        ParamSpec(name="K_tot", symbol="K_tot", meaning="total concentration of the third kinase "
                  "(MAPK)", unit=_NM, lower=0.0, default=1200.0, default_origin="source",
                  default_reason=_CONC + "MAPK 1.2 µM"),
        ParamSpec(name="E2_tot", symbol="E2_tot", meaning="total concentration of the enzyme that "
                  "inactivates the first kinase", unit=_NM, lower=0.0, default=0.3,
                  default_origin="source", default_reason=_CONC + "E2_tot 0.3 nM"),
        ParamSpec(name="KKPase_tot", symbol="KK P'ase_tot", meaning="total concentration of the "
                  "phosphatase of the second kinase", unit=_NM, lower=0.0, default=0.3,
                  default_origin="source", default_reason=_CONC + "MAPKK P'ase_tot 0.3 nM"),
        ParamSpec(name="KPase_tot", symbol="K P'ase_tot", meaning="total concentration of the "
                  "phosphatase of the third kinase", unit=_NM, lower=0.0, default=120.0,
                  default_origin="source", default_reason=_CONC + "MAPK P'ase_tot 120 nM"),
        ParamSpec(name="Km", symbol="K_m", kind="vector", meaning="Michaelis constants (d + k)/a of "
                  "reactions 1 to 10, in the order of the source's Eqs. 1-10 (one number: the same "
                  "for all)", unit=_NM, lower=0.0, default=(300.0,) * 10, default_origin="source",
                  default_reason=_CONC + "300 nM for the phosphorylation of MAPK by MAPKK-PP "
                                 "(measured), 'and arbitrarily took all of the other Km values to be "
                                 "300 nM as well'"),
        ParamSpec(name="kcat", symbol="k", kind="vector", meaning="catalytic rate constants k of "
                  "reactions 1 to 10 (one number: the same for all); their common scale sets the "
                  "unit of time", unit="1/time", lower=0.0, default=(1.0,) * 10, default_origin="chosen",
                  default_reason="the source states no rate constants, only Km values. Equal values "
                                 "for all ten reactions are the reading under which its Hill "
                                 "coefficients (1.0, 1.7, 4.9) are reproduced; the value 1 makes the "
                                 "unit of time one catalytic turnover"),
        ParamSpec(name="dissociation", symbol="d/k", meaning="ratio of the rate at which an "
                  "enzyme-substrate complex falls apart unchanged to its catalytic rate, the same "
                  "for all reactions", lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="not stated in the source. With Km and k fixed it has no effect on "
                                 "the steady state, only on how fast complexes form"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.93.19.10078",
        implemented_from="Huang, Ferrell, 'Ultrasensitivity in the mitogen-activated protein kinase "
                         "cascade', Proc. Natl. Acad. Sci. USA 93, 10078-10083 (1996); the published "
                         "article, read from the six page images held by PubMed Central (PMC38339)",
        url="https://pmc.ncbi.nlm.nih.gov/articles/PMC38339/", read="full",
        locations="Fig. 1 (scheme); Materials and Methods, 'Calculations': reactions Eqs. 1-10, rate "
                  "equations Eqs. 11-28, conservation Eqs. 29-35; 'Assumed Concentrations and Km "
                  "Values'; Results: Hill coefficient n_H = log 81 / log(EC90/EC10), the predicted "
                  "values 1.0, 1.7 and 4.9; Fig. 2 and caption; Tables 1-3",
        notes="Read in full as page images (the scan has no text layer). The experimental part "
              "(Xenopus extracts, Fig. 3) is not modelled. Only the scheme with two-step "
              "(distributive) phosphorylation of both lower kinases is implemented; the one-step "
              "variants of Table 3 are described in words only. The source gives Michaelis constants "
              "and concentrations but no rate constants; its 'annotated copy of the Mathematica code' "
              "was not available. The steady state depends on the Km values and on the ratios of the "
              "ten catalytic rates, so the equal catalytic rates used here are an assumption; with it "
              "the source's three Hill coefficients are reproduced when the response of a kinase is "
              "its free active form (not counting what is bound in complexes). Time has no unit in "
              "the source, which reports steady states only. The registry lists a static network "
              "as substrate; the source's model is a set of well-mixed chemical species, so the "
              "model runs without a network. Misprints in the source: Eq. 2 writes the complex of "
              "activated MAPKKK and E2 as 'KKK·E2' and Eq. 10 writes 'KK-PP·K P'ase' for the complex "
              "of K-PP and its phosphatase; Eq. 29 lists 'KKK*·K' and 'KKK*·K-P' where the rate "
              "equations have KKK*·KK and KKK*·KK-P.",
    ),
    analytic=("kinase_cascade_response", "kinase_cascade_hill"),
    verification=(
        _KC + "test_kinase_rate_equations_are_eqs_11_to_28",
        _KC + "test_kinase_run_conserves_the_totals",
        _KC + "test_kinase_steady_state_balances_every_cycle",
        _KC + "test_kinase_hill_coefficients_of_figure_2",
        _KC + "test_kinase_hill_coefficients_of_table_1",
        _KC + "test_kinase_hill_coefficients_of_table_2",
    ),
    notes="Runs without a network. Concentrations are in nM; time is in units of one catalytic "
          "turnover (1/k). The three series are the free active forms as shares of each kinase's "
          "total. A run starts with nothing activated; with the default input it has settled to "
          "four digits after about 50 000 time units. Initial values, if given, are the 22 concentrations. "
          "There is no randomness.",
)
