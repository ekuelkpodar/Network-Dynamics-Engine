"""Specification of the radiation model of mobility of batch B11 (PM-577,
engine E10).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, RadiationRule, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_radiation.py::"
_R = wiring("locations", "population", "spread", "commuting", "job_density")

RADIATION = ModelSpec(
    id="PM-577", name="Radiation model of flows", engine="E10",
    summary="Where people commute to, worked out from where people live and nothing else. "
            "Every location offers jobs in proportion to its population, every job has some "
            "worth drawn at random, and a job seeker takes the nearest job that is better than "
            "the best one at home. The flux from one place to another then depends on the two "
            "populations and on how many people live closer to the origin than the "
            "destination, not on the distance itself, and it has no parameter to fit: the "
            "distribution of job worth and the number of jobs per resident both drop out.",
    rule=RadiationRule(**_R),
    variants={"exponential_benefits": RadiationRule(**_R, exponential_benefits=True),
              "uniform_density": RadiationRule(**_R, uniform_density=True)},
    substrates=("none",),
    params=(
        p("locations", "L", "number of locations (counties)", 225.0,
          "225, a few hundred counties as in a mid-sized country, and a perfect square so that "
          "the uniform-density variant can lay them on a 15 by 15 lattice", lower=2.0,
          upper=5000.0),
        p("population", "m_med", "median population of a location", 4000.0,
          "four thousand, enough jobs per location that Eq. 2's populations are large numbers",
          unit="people", lower=1.0, upper=1e7),
        p("spread", "sigma", "standard deviation of the logarithm of the populations", 1.0,
          "one, which spreads the populations over two orders of magnitude, as county "
          "populations are; the source uses the census populations themselves", lower=0.0,
          upper=5.0),
        p("commuting", "N_c/N", "fraction of every location's residents who look for a job",
          0.1, "a tenth; the source shows that the total number of commuters only scales the "
          "fluxes (T_i = m_i N_c / N) and does not change their distribution", lower=0.0,
          upper=1.0),
        p("job_density", "n_jobs", "residents per job opening", 10.0,
          "ten; Eq. 2 does not depend on it, which is one of the claims tested", unit="people",
          lower=1.0, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nature10856",
        implemented_from="F. Simini, M. C. Gonzalez, A. Maritan and A.-L. Barabasi, 'A "
                         "universal model for mobility and migration patterns', "
                         "arXiv:1111.0586, the authors' version of the Nature 484 (2012) "
                         "96-100 paper",
        url="https://arxiv.org/abs/1111.0586",
        read="full",
        locations="The main text: the gravity law of Eq. 1 and its limitations (i)-(vi), the "
                  "two-step job search (Fig. 1 b, c), the flux of Eq. 2 with T_i = m_i N_c / N, "
                  "its reduction to a gravity law with f(r) = r^4 for a uniform density, the "
                  "saturation as n goes to infinity, and the scale invariance of T_ij / T_i "
                  "(Fig. 4)",
        notes="The job search is run seeker by seeker, with every job's benefit drawn from "
              "p(z), so Eq. 2 is a prediction the run is checked against, not the rule it "
              "applies. Reproduced: the mean fluxes of Eq. 2 (chi-square per pair close to one "
              "over every pair with five or more expected commuters), their independence of "
              "p(z) (uniform and exponential benefits) and of the job density, the share who "
              "find nothing better than home (m_i / M, the remainder of Eq. 2 summed over "
              "destinations), the r^-4 decay for a uniform density and the bound T_ij <= T_i. "
              "The arXiv copy has no supplementary information, so the variance of T_ij (SI "
              "Sect. 2) and the data comparisons of Figs. 2-4 (US census commuting, migration, "
              "phone calls, trade) are not reproduced: the locations here are synthetic. In "
              "a finite country Eq. 2 summed over all destinations leaves a share m_i / M of "
              "the seekers at home; the source's T_i counts commuters who leave, so its "
              "normalisation differs from the run's by the factor 1 - m_i / M, which is "
              "small for every location but the largest.",
    ),
    analytic=("radiation_probability", "radiation_flux", "radiation_stay_probability",
              "radiation_saturation", "radiation_uniform_exponent", "gravity_flux"),
    verification=(
        _T + "test_the_fluxes_follow_eq_2",
        _T + "test_the_fluxes_do_not_depend_on_the_benefits_or_the_job_density",
        _T + "test_a_uniform_density_gives_a_gravity_law_in_r_to_the_minus_four",
        _T + "test_the_flux_saturates_where_the_gravity_law_diverges",
    ),
)

RADIATION_SPECS = (RADIATION,)
