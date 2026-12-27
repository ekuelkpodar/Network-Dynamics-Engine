"""Specification of the fitness-wave model of batch B12 (PM-461, engine E6).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import FitnessWaveRule, ModelSpec, SourceRef
from ._b12 import p, wiring

_T = "tests/verification/test_b12_wave.py::"
_R = wiring("population", "mutation", "selection", "generations", "chunk")

WAVE = ModelSpec(
    id="PM-461", name="Fitness-wave model", engine="E6",
    summary="In a large asexual population, beneficial mutations are common enough that "
            "many arise before any has taken over, and the fittest lineages pick up further "
            "mutations while still rare. The population's fitness distribution then moves "
            "forward as a wave of steady width, led by a small nose of the fittest. Its "
            "speed grows only with the logarithm of population size and mutation rate, "
            "because most new mutations land on lineages that are doomed anyway.",
    rule=FitnessWaveRule(**_R),
    substrates=("none",),
    params=(
        p("population", "N", "population size", 1e6, "a million, the source's value for "
          "Figs. 6b-c and 7b-c", origin="source", lower=1.0, upper=1e12),
        p("mutation", "U_b", "beneficial mutations per individual per generation", 1e-5,
          "10^-5, the source's value for Figs. 6a and 6c", origin="source", upper=1.0),
        p("selection", "s", "fitness gain of each beneficial mutation", 0.01,
          "0.01, the source's value for Figs. 6a-b", origin="source", lower=1e-9,
          upper=0.2),
        p("generations", "T", "generations simulated", 20000.0,
          "twenty thousand, so that the speed is fitted over many sweeps", lower=1.0,
          upper=1e8),
        p("chunk", "dt", "generations per recorded step", 50.0, "fifty", lower=1.0,
          upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1534/genetics.106.067678",
        implemented_from="M. M. Desai and D. S. Fisher, 'Beneficial mutation-selection "
                         "balance and the effect of linkage on positive selection', "
                         "Genetics 176 (2007) 1759-1798",
        url="https://arxiv.org/abs/q-bio/0612016v1",
        read="full",
        locations="Heuristic analysis (Eqs. 2, 4-6) and Eqs. 41-43 for the lead and speed, "
                  "the model section for the branching-process model and its relation to "
                  "Wright-Fisher, Simulations section and Figs. 6-7",
        substitute=False,
        notes="Built from arXiv q-bio/0612016v1 (December 2006, 'submitted to Genetics'), an "
              "earlier preprint of the Genetics paper; Ekue approved this source on "
              "2026-12-26. The source simulates a birth-death model (birth rate printed as "
              "1 + (ybar - y), which must be 1 + (y - ybar) for fitter individuals to grow); "
              "here a Wright-Fisher population is run, which the source says has the same "
              "deterministic limit and changes only a constant inside the logarithms. "
              "Reproduced: the speed of Eq. 43, which the simulations exceed by 10-45% as "
              "the source's own do ('our theory slightly underestimates both v and q'), and "
              "its slow growth with N and U_b, with v not a function of N U_b. Gap: the "
              "measured lead (fittest occupied class minus the mean, 2.0-3.5) is below Eq. "
              "42's 2.7-4.0 and Eq. 41's 3.6-5.7 at the Fig. 7 parameters, where the source "
              "reports simulations slightly above. Not built: distributions of s, "
              "deleterious mutations, the fixation probability results and the "
              "Fisher-Muller discussion.",
    ),
    analytic=("wave_speed", "wave_lead", "wave_lead_iterated", "successional_speed"),
    verification=(
        _T + "test_speed_of_eq_43",
        _T + "test_speed_grows_only_logarithmically",
        _T + "test_wave_keeps_a_steady_shape",
    ),
)

WAVE_SPECS = (WAVE,)
