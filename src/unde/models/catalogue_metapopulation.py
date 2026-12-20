"""Specification of the recurrent-mobility metapopulation of batch B10
(PM-399, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, RecurrentMobilityRule, SourceRef

_T = "tests/verification/test_b10_metapopulation.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "people", "commuting", "return", "reproduction", "recovery", "seeds", "invaded",
    "nodes", "degree", "exponent", "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


METAPOPULATION = ModelSpec(
    id="PM-399", name="Recurrent-mobility metapopulation", engine="E4",
    summary="An epidemic across a network of towns where people commute and come home again "
            "rather than wander off. Commuting carries the contagion between towns, but a "
            "handful of visiting cases may fail to catch, so there is a second threshold above "
            "the usual one: the contagion spreads across the network only if each invaded town "
            "passes it to more than one other, which depends on the product of the commuting "
            "rate and the time people stay away.",
    rule=RecurrentMobilityRule(**_R),
    variants={"heavy_tailed": RecurrentMobilityRule(**_R, heavy_tailed=True),
              "no_commuting": RecurrentMobilityRule(**_R, no_commuting=True)},
    substrates=("none", "static"),
    params=(
        _p("people", "N", "average residents of a subpopulation", 1000.0,
           "a thousand; the source uses ten thousand, which only moves the threshold and costs "
           "ten times the work", unit="people", lower=1.0, upper=1e9),
        _p("commuting", "sigma", "per capita rate of commuting out", 0.3,
           "0.3 a day, which with the eight-hour visit puts the commuting ratio at 0.1, "
           "comfortably above the threshold for these parameters", unit="per day", upper=1e4),
        _p("return", "tau", "time a commuter stays away", 0.3333333333333333,
           "eight hours, the working day the source uses in its data-driven simulation",
           origin="source", unit="day", lower=1e-6, upper=1e4),
        _p("reproduction", "R_0", "reproductive number of the epidemic within a town", 1.1,
           "1.1: the source's branching process is derived for R_0 just above one",
           origin="source", lower=1e-3, upper=100.0),
        _p("recovery", "mu", "rate at which an infectious person recovers", 0.3333333333333333,
           "three days infectious, so that the epidemic runs far slower than the commuting, "
           "which is the separation of time scales the theory needs", unit="per day",
           lower=1e-9, upper=100.0),
        _p("seeds", "I_0", "infectious people the contagion starts with", 20.0,
           "twenty, enough that the first town's own outbreak takes hold and the question left "
           "is whether it travels", unit="people", lower=1.0, upper=1e6),
        _p("invaded", "theta", "share of a town's residents infected before it counts as "
                               "invaded", 0.05,
           "five percent, a third of the attack rate the theory predicts, which separates a "
           "real outbreak from a few imported cases", upper=1.0),
        _p("nodes", "V", "subpopulations in the network the engine draws", 200.0,
           "two hundred towns, enough for the transition to be sharp", lower=3.0, upper=1e5),
        _p("degree", "<k>", "mean number of neighbours in a drawn Poisson network", 6.0,
           "six, the sparse random network the source uses for its homogeneous case",
           lower=1.0, upper=1e4),
        _p("exponent", "gamma", "exponent of the drawn power-law network", 2.1,
           "2.1, the exponent of the source's heterogeneous case", origin="source",
           lower=2.001, upper=10.0),
        _p("step", "dt", "integration step", 0.05,
           "a twentieth of a day, far shorter than the eight-hour visit", unit="day",
           lower=1e-6, upper=10.0),
        _p("block", "block", "time between recorded rows", 1.0,
           "a day", unit="day", lower=1e-6, upper=1e3),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nphys1944",
        implemented_from="D. Balcan and A. Vespignani, 'Phase transitions in contagion "
                         "processes mediated by recurrent mobility patterns', Nature Physics 7 "
                         "(2011) 581-586, the authors' arXiv copy 1103.4874v1, which carries "
                         "the Methods in full",
        url="https://arxiv.org/abs/1103.4874",
        read="full",
        locations="The main text for the commuting dynamics, the stationary populations of Eqs. "
                  "1-2, the SIR process and the branching ratio R* of Eq. 4; the Methods for "
                  "the rate equations 5-7, the branching process of Eq. 8, the commuting rates "
                  "of Eqs. 9-10, the seeds of Eq. 11 and the matrix G of Eqs. 13-15",
        notes="The commuting dynamics, the stationary populations, the stochastic SIR on the "
              "people actually present, the branching process and the closed form for R* with "
              "all four moments of the degree distribution are built, and the simulation shows "
              "the transition the source draws in its Fig. 4: below the critical commuting "
              "ratio the contagion stays in the town it started in, above it a large share of "
              "the network is invaded, and the measured crossing agrees with the ratio at which "
              "R* passes one. A heavy-tailed network invades more than a Poisson one of the "
              "same mean degree and size, as the source's Fig. 3 shows. Three things are not "
              "built: the US census commuting network of the data-driven section, which is a "
              "dataset the source does not print; the phase diagram in the sigma-tau plane of "
              "Fig. 3, which is the same threshold drawn in other coordinates and follows from "
              "the critical ratio reported here; and the degree-correlated case, which the "
              "source sets aside as well. The source's N = 10^4 residents a town is scaled down "
              "to 10^3 here; the threshold is predicted for whatever value is used, and that "
              "prediction is what the tests check.",
    ),
    analytic=("metapopulation_moments", "metapopulation_home_population",
              "metapopulation_commuting_rate", "metapopulation_at_home",
              "metapopulation_visitors", "metapopulation_attack_rate", "metapopulation_seeds",
              "metapopulation_structure", "metapopulation_matrix",
              "metapopulation_invasion_number", "metapopulation_critical_ratio"),
    verification=(
        _T + "test_the_stationary_populations_balance_the_commuting",
        _T + "test_the_invasion_number_is_the_largest_eigenvalue_of_the_matrix",
        _T + "test_the_contagion_stays_put_below_the_threshold_and_spreads_above_it",
        _T + "test_nobody_leaves_home_when_the_commuting_is_switched_off",
        _T + "test_a_heavy_tailed_network_spreads_the_contagion_further",
    ),
)

METAPOPULATION_SPECS = (METAPOPULATION,)
