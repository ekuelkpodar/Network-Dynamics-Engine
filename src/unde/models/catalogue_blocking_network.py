"""Specification of the queueing network with blocking of batch B15 (PM-441,
engine E9).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import BlockingNetworkRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_blocking_network.py::"
_R = wiring("lam_ae", "lam_ar", "lam_xr", "lam_xs", "r_er", "r_rs", "beds_e", "beds_r",
            "beds_s", "stay_e", "stay_r", "stay_s", "horizon", "warmup", "report")

BLOCKING_NETWORK = ModelSpec(
    id="PM-441", name="Queueing network with blocking", engine="E9",
    summary="Patients move from extended acute hospitals to residential facilities to "
            "supported housing, each with a fixed number of beds and no waiting room. A patient "
            "ready to move on to a full facility keeps her current bed until a place opens, so "
            "a shortage at the last station backs up the whole line: here a shortage of "
            "supported housing fills the hospitals.",
    rule=BlockingNetworkRule(**_R),
    variants={"no_blocking": BlockingNetworkRule(**_R, blocking=False)},
    substrates=("none",),
    analytic=("blocking_network_steady_state", "mmc_queue"),
    params=(
        p("lam_ae", "lambda_AE", "admissions per day from acute hospitals to E", 0.674,
          "Table 5", origin="source", lower=0.0, upper=1000.0),
        p("lam_ar", "lambda_AR", "admissions per day from acute hospitals to R", 0.337,
          "Table 5", origin="source", lower=0.0, upper=1000.0),
        p("lam_xr", "lambda*_XR", "admissions per day from the community to R", 0.806,
          "Table 5 (admission rate; 48% of referrals)", origin="source", lower=0.0,
          upper=1000.0),
        p("lam_xs", "lambda*_XS", "admissions per day from the community to S", 0.0896,
          "0.090 in Table 5; 0.0896 gives the traffic intensity 0.988 of Table 6 (with the "
          "rounded 0.090 it is 0.992, and the queue at S grows by half)", origin="source",
          lower=0.0, upper=1000.0),
        p("r_er", "r_ER", "share of patients leaving E who go to R", 0.252,
          "routing matrix, Section 5", origin="source", lower=0.0, upper=1.0),
        p("r_rs", "r_RS", "share of patients leaving R who go to S", 0.057,
          "routing matrix, Section 5", origin="source", lower=0.0, upper=1.0),
        p("beds_e", "c_E", "beds at extended acute hospitals", 64.0, "Table 5",
          origin="source", lower=1.0, upper=100_000.0),
        p("beds_r", "c_R", "beds at residential facilities", 1206.0, "Table 5",
          origin="source", lower=1.0, upper=100_000.0),
        p("beds_s", "c_S", "beds in supported housing", 416.0, "Table 5", origin="source",
          lower=1.0, upper=100_000.0),
        p("stay_e", "1/mu_E", "mean treatment time at E (days)", 60.0, "Table 5",
          origin="source", lower=1e-3, upper=1e6),
        p("stay_r", "1/mu_R", "mean treatment time at R (days)", 893.0,
          "Table 5 (survival analysis, Table 3)", origin="source", lower=1e-3, upper=1e6),
        p("stay_s", "1/mu_S", "mean treatment time at S (days)", 2500.0,
          "Table 5 (survival analysis, Table 4)", origin="source", lower=1e-3, upper=1e6),
        p("horizon", "T", "length of the run (days)", 150_000.0,
          "150,000 days, the simulation of Section 8", origin="source", lower=1.0,
          upper=1e8),
        p("warmup", "T_0", "warm-up left out of the averages (days)", 10_000.0,
          "10,000 days, Section 8", origin="source", lower=0.0, upper=1e8),
        p("report", "dt", "days between recorded points", 100.0, "one hundred days",
          lower=1e-3, upper=1e8),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s10729-005-5216-3",
        implemented_from="N. Koizumi, E. Kuno and T. E. Smith, 'Modeling patient flows using "
                         "a queuing network with blocking', Health Care Manag. Sci. 8 (2005) "
                         "49-60 (author manuscript in PubMed Central, PMC4465555; equations "
                         "read from the same text on T. E. Smith's Penn page)",
        url="https://pmc.ncbi.nlm.nih.gov/articles/PMC4465555/",
        read="full",
        locations="Section 3 (network, Fig. 1, Table 2), Section 4 (equations (1)-(6), Fig. "
                  "3), Section 5 (Tables 3-5, routing matrix), Section 6 (Table 6), Section 8 "
                  "(simulation, Tables 7-8)",
        substitute=False,
        notes="The PubMed Central copy is the accepted manuscript of the published article "
              "(equations shown as images; the identical manuscript text on the third "
              "author's page has them as text). The simulation is the exact Markov chain the "
              "authors simulated in ARENA. Table 6's numbers sit at traffic intensities near "
              "one and follow from the paper's unrounded rates: the community rate to S is set "
              "to 0.0896 to match its reported intensity 0.988 (REGISTRY_ISSUES 42). Reneging "
              "is represented, as in the paper, by using admission rather than referral "
              "rates.",
    ),
    verification=(
        _T + "test_mmc_formula_reproduces_table_6_station_s",
        _T + "test_decomposition_table_6_effective_stays",
        _T + "test_referral_rates_are_unstable_section_6",
        _T + "test_simulation_matches_table_8",
        _T + "test_blocking_versus_no_blocking",
        _T + "test_more_supported_housing_clears_the_line_figures_4_to_6",
    ),
)

BLOCKING_NETWORK_SPECS = (BLOCKING_NETWORK,)
